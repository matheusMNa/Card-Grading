"""Proposta automatica da borda impressa (moldura) e medida da centralizacao.

Para cada carta do manifesto:
 1. retifica a carta com margem de 1,5 mm usando os 4 cantos anotados (homografia,
    PPM px/mm, interpolacao cubica);
 2. para cada lado, em cada linha de varredura perpendicular ao lado (20% a 80% do
    comprimento, longe dos cantos arredondados):
      - refina a borda externa: maximo do gradiente de cor (Lab) a +-1 mm da linha anotada;
      - cor da borda impressa = mediana entre 0,4 e 1,0 mm para dentro;
      - borda interna = primeiro ponto, a partir de 0,8 mm, em que a diferenca de cor
        (Delta E em Lab) passa do limiar e assim permanece por 0,3 mm;
      - largura = interna - externa (mm);
 3. ajusta uma reta robusta largura(t) por lado (t = posicao ao longo do lado), o que
    captura moldura inclinada, e avalia nas extremidades t = 0,2 e 0,8;
 4. rho por eixo = lado mais largo / soma, no centro (media) e no pior ponto
    (maximo nas duas extremidades); rho_F = maior dos dois eixos;
 5. incerteza: erro padrao robusto de cada largura somado a um piso de 0,5 px na
    escala original (1/kappa), propagado para rho.

Saidas: medidas.csv e uma figura de conferencia por imagem em qa/.
Uso: python3 medir_borda.py manifesto.csv <pasta_do_export> [PPM]
"""
import sys, os
import cv2
import numpy as np
import pandas as pd

CW, CH, M = 63.0, 88.0, 1.5     # mm; M = margem fora da carta
EXT_SO_B = False                 # v2 usa True (fotos de slab de alta resolucao)
JANELA_EXT = 1.0                 # mm; busca da borda externa em torno da linha dos cantos


def retificar_com_margem(img, k, ppm):
    W, H = int(round((CW + 2 * M) * ppm)), int(round((CH + 2 * M) * ppm))
    dst = np.float32([[M, M], [CW + M, M], [CW + M, CH + M], [M, CH + M]]) * ppm
    Hm = cv2.getPerspectiveTransform(k.astype(np.float32), dst)
    return cv2.warpPerspective(img, Hm, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def perfis(lab, lado, ppm, prof_mm=9.0):
    """Devolve array (linhas, profundidade, 3) com perfis de fora para dentro,
    comecando M mm fora da linha anotada, e as posicoes t ao longo do lado."""
    H, W = lab.shape[:2]
    m, d = int(round(M * ppm)), int(round((M + prof_mm) * ppm))
    if lado == "esq":
        P = lab[:, :d, :]; comp = H
    elif lado == "dir":
        P = lab[:, ::-1, :][:, :d, :]; comp = H
    elif lado == "sup":
        P = np.transpose(lab, (1, 0, 2))[:, :d, :]; comp = W
    else:
        P = np.transpose(lab, (1, 0, 2))[:, ::-1, :][:, :d, :]; comp = W
    i0, i1 = int(0.2 * comp), int(0.8 * comp)
    idx = np.arange(i0, i1, max(1, int(ppm // 4)))
    t = (idx - m) / ((comp - 2 * m))          # 0..1 ao longo do lado da carta
    return P[idx].astype(np.float32), t


def medir_lado(P, ppm):
    m = int(round(M * ppm))
    if EXT_SO_B:   # v2: so o canal b* (amarelo da carta x cinza/preto do slab), menos sensivel a sombras
        g = np.abs(np.diff(P[:, :, 2].astype(float), axis=1))
    else:
        g = np.linalg.norm(np.diff(P, axis=1), axis=2)             # gradiente ao longo da normal
    j0, j1 = int(round((M - JANELA_EXT) * ppm)), int(round((M + JANELA_EXT) * ppm))
    ext = j0 + np.argmax(g[:, j0:j1], axis=1) + 0.5                 # borda externa (px)
    larg, ok = [], []
    a, b, persist = int(round(0.4 * ppm)), int(round(1.0 * ppm)), int(round(0.3 * ppm))
    for r in range(P.shape[0]):
        e = int(round(ext[r]))
        cor = np.median(P[r, e + a:e + b], axis=0)
        dE = np.linalg.norm(P[r] - cor, axis=1)
        ruido = np.median(np.abs(dE[e + a:e + b] - np.median(dE[e + a:e + b]))) + 1e-6
        T = max(12.0, 5.0 * 1.4826 * ruido)
        acima = dE > T
        inicio = e + int(round(0.8 * ppm))
        achou = None
        for j in range(inicio, P.shape[1] - persist):
            if acima[j:j + persist].all():
                achou = j
                break
        if achou is None:
            larg.append(np.nan); ok.append(False)
        else:
            larg.append((achou - ext[r]) / ppm); ok.append(True)
    return np.array(larg), np.array(ok), ext


def ajuste_robusto(t, w):
    s = np.isfinite(w)
    if s.sum() < 6:
        return None
    t, w = t[s], w[s]
    p = np.polyfit(t, w, 1)
    for _ in range(5):                                             # IRLS com pesos de Huber
        r = w - np.polyval(p, t)
        mad = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-6
        u = np.abs(r) / (1.345 * mad)
        wt = np.where(u <= 1, 1, 1 / u)
        p = np.polyfit(t, w, 1, w=np.sqrt(wt))
    r = w - np.polyval(p, t)
    mad = 1.4826 * np.median(np.abs(r - np.median(r)))
    return dict(p=p, mad=mad, n=len(t), frac_outlier=float((np.abs(r) > 3 * mad + 1e-9).mean()))


def rho(a, b):
    return max(a, b) / (a + b)


def sigma_rho(a, b, sa, sb):
    # derivadas de rho = max/(a+b): d/da e d/db
    if a >= b:
        da, db = b / (a + b) ** 2, -a / (a + b) ** 2
    else:
        da, db = -b / (a + b) ** 2, a / (a + b) ** 2
    return float(np.sqrt((da * sa) ** 2 + (db * sb) ** 2))


def processar(img, k, kappa, ppm):
    R = retificar_com_margem(img, k, ppm)
    lab = cv2.cvtColor(cv2.GaussianBlur(R, (0, 0), 0.6 * ppm / max(kappa, 1)), cv2.COLOR_BGR2LAB)
    out, linhas = {}, {}
    for lado in ("esq", "dir", "sup", "inf"):
        P, t = perfis(lab, lado, ppm)
        w, ok, ext = medir_lado(P, ppm)
        aj = ajuste_robusto(t, w)
        out[f"achou_{lado}"] = float(ok.mean())
        if aj is None:
            return None, R, out
        p = aj["p"]
        se = np.sqrt((aj["mad"] / np.sqrt(aj["n"])) ** 2 + (0.5 / kappa) ** 2)
        out.update({f"w_{lado}": float(np.polyval(p, 0.5)), f"w_{lado}_t02": float(np.polyval(p, 0.2)),
                    f"w_{lado}_t08": float(np.polyval(p, 0.8)), f"se_{lado}": float(se),
                    f"mad_{lado}": float(aj["mad"]), f"inclin_{lado}": float(p[0])})
        linhas[lado] = (t, w, ext, p)
    L, Rr, S, I = (out[f"w_{x}"] for x in ("esq", "dir", "sup", "inf"))
    out["rho_LR"] = rho(L, Rr); out["rho_TB"] = rho(S, I)
    out["sig_LR"] = sigma_rho(L, Rr, out["se_esq"], out["se_dir"])
    out["sig_TB"] = sigma_rho(S, I, out["se_sup"], out["se_inf"])
    # pior ponto: compara os dois lados opostos na mesma altura (t = 0,2 e 0,8)
    out["rho_LR_pior"] = max(rho(out["w_esq_t02"], out["w_dir_t02"]), rho(out["w_esq_t08"], out["w_dir_t08"]))
    out["rho_TB_pior"] = max(rho(out["w_sup_t02"], out["w_inf_t02"]), rho(out["w_sup_t08"], out["w_inf_t08"]))
    out["rho_F"] = max(out["rho_LR"], out["rho_TB"])
    out["rho_F_pior"] = max(out["rho_LR_pior"], out["rho_TB_pior"])
    out["sig_F"] = out["sig_LR"] if out["rho_LR"] >= out["rho_TB"] else out["sig_TB"]
    return out, R, linhas


def desenhar(R, out, linhas, ppm, titulo):
    V = R.copy()
    H, W = V.shape[:2]
    m = M * ppm
    for lado, (t, w, ext, p) in linhas.items():
        comp = (H if lado in ("esq", "dir") else W) - 2 * m
        for tt in (0.2, 0.8):
            pos_ext = m
            pos_int = m + np.polyval(p, tt) * ppm
            s = m + tt * comp
            for pos, cor in ((pos_ext, (255, 0, 0)), (pos_int, (0, 0, 255))):
                if lado == "esq":
                    pt = (int(pos), int(s))
                elif lado == "dir":
                    pt = (int(W - 1 - pos), int(s))
                elif lado == "sup":
                    pt = (int(s), int(pos))
                else:
                    pt = (int(s), int(H - 1 - pos))
                cv2.circle(V, pt, max(2, int(ppm / 4)), cor, -1)
        # linha interna ajustada
        ts = np.array([0.2, 0.8])
        pos = m + np.polyval(p, ts) * ppm
        ss = m + ts * comp
        if lado == "esq":
            a, b = (pos[0], ss[0]), (pos[1], ss[1])
        elif lado == "dir":
            a, b = (W - 1 - pos[0], ss[0]), (W - 1 - pos[1], ss[1])
        elif lado == "sup":
            a, b = (ss[0], pos[0]), (ss[1], pos[1])
        else:
            a, b = (ss[0], H - 1 - pos[0]), (ss[1], H - 1 - pos[1])
        cv2.line(V, tuple(map(int, a)), tuple(map(int, b)), (0, 0, 255), max(1, int(ppm / 8)))
    cv2.rectangle(V, (int(m), int(m)), (int(W - m), int(H - m)), (255, 0, 0), max(1, int(ppm / 10)))
    cv2.putText(V, titulo, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    return V


if __name__ == "__main__":
    man, raiz = sys.argv[1], sys.argv[2]
    ppm = float(sys.argv[3]) if len(sys.argv) > 3 else 12.0
    df = pd.read_csv(man)
    os.makedirs("qa", exist_ok=True)
    res = []
    for i, r in df.iterrows():
        k = np.array([list(map(float, p.split(","))) for p in r.k.split(";")])
        img = cv2.imread(f"{raiz}/{r.arquivo}")
        out, R, linhas = processar(img, k, r.kappa, ppm)
        base = dict(arquivo=r.arquivo, nota=r.nota, kappa=r.kappa, split=r.split, grupo_dup=r.grupo_dup)
        if out is None or "rho_F" not in out:
            res.append({**base, **(out or {}), "falhou": True})
            continue
        res.append({**base, **out, "falhou": False})
        tit = f"{r.nota} k={r.kappa:.1f} rhoF={out['rho_F']:.3f}+-{out['sig_F']:.3f}"
        cv2.imwrite(f"qa/{i:03d}.jpg", desenhar(R, out, linhas, ppm, tit))
    R = pd.DataFrame(res)
    R.to_csv("medidas.csv", index=False)
    ok = R[~R.falhou]
    print(f"medidas: {len(ok)}/{len(R)} | rho_F mediana {ok.rho_F.median():.3f} | sig_F mediana {ok.sig_F.median():.3f}")
