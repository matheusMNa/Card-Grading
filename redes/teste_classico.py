"""Teste ponta a ponta pelo caminho CLASSICO (o mesmo do treino), sem Rede 1, em `fixed`.
Para cada foto: detectar_amarelo.cantos (segmentacao geometrica da borda amarela) -> medir_borda.processar (refino da
borda e rho_F, v2, 12 px/mm) -> recorte de 10 px/mm com 1,5 mm de margem -> Rede 2 final (anel, 3 sementes) ->
camada de nota. Tudo recalculado da imagem bruta; nada lido de medidas_fanatics.csv alem do caminho da foto.
Compara com os valores guardados (cantos e rho_F do manifesto, B2_final). Sem treino, nao escolhe nada.

Uso (de ~/pokemon):
  python3 card-grading/redes/teste_classico.py medidas_fanatics.csv dados_fanatics/manifesto.csv \
     --rede2 'resultados_rede2_final/modelo_final_s*.pt' --camada camada_nota.json --saida teste_classico
"""
import argparse, glob, json, os, sys
import cv2
import numpy as np, pandas as pd
import torch
from scipy.stats import rankdata

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI); sys.path.insert(0, os.path.join(AQUI, "..", "medida"))
import rede2_core as rc                      # noqa: E402
import medir_borda as mb                     # noqa: E402
from detectar_amarelo import cantos          # noqa: E402
mb.EXT_SO_B = True; mb.JANELA_EXT = 0.5      # v2, igual a medir_coleta.py
PPM_MEDIDA, PPM_REDE2, CL = 12.0, 10.0, np.array([8, 9, 10])


def auc(s, y):
    r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def boot(d, f, B=2000, seed=7):
    g = list(d.groupby("chave").indices.values()); r = np.random.default_rng(seed); bs = []
    for _ in range(B):
        ix = np.concatenate([g[i] for i in r.integers(0, len(g), len(g))])
        try:
            bs.append(f(d.iloc[ix]))
        except Exception:
            pass
    return [round(f(d), 3)] + list(np.round(np.percentile(bs, [2.5, 97.5]), 3))


ap = argparse.ArgumentParser()
ap.add_argument("medidas"); ap.add_argument("manifesto")
ap.add_argument("--rede2", required=True); ap.add_argument("--camada", required=True)
ap.add_argument("--final-pred", default="resultados_rede2_final/rede2_final_predicoes.csv")
ap.add_argument("--saida", default="teste_classico")
a = ap.parse_args(); os.makedirs(a.saida, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"

man = pd.read_csv(a.manifesto); man = man[man.tipo == "fixed"]
med = pd.read_csv(a.medidas)[["lote", "arquivo", "cantos"]]
d = man[["lote", "chave", "nota", "rho_F"]].merge(med, on="lote")
if os.path.exists(a.final_pred):
    d = d.merge(pd.read_csv(a.final_pred)[["lote", "B2_final"]], on="lote", how="left")
d = d.reset_index(drop=True)
print(f"{len(d)} lotes fixed; dispositivo {dev}", flush=True)

D = rc.Dados.__new__(rc.Dados); D.dev = dev; D.amp = dev == "cuda"
D.amp_dtype = torch.bfloat16 if dev == "cuda" and torch.cuda.get_device_capability()[0] >= 8 else torch.float16
D.H, D.W = int(round(91 * PPM_REDE2)), int(round(66 * PPM_REDE2)); D.keep = D._mascara("anel", 8.0)
p2 = sorted(glob.glob(a.rede2)); assert p2, "pesos da Rede 2 nao encontrados"
R2 = []
for p in p2:
    m = rc.novo_modelo(D, pretreino=False); m.load_state_dict(torch.load(p, map_location=dev)); R2.append(m)
CAM = json.load(open(a.camada))


def nota(s, negrho):
    z = np.array([(s - CAM["media"]["anel"]) / CAM["desvio"]["anel"], (negrho - CAM["media"]["negrho"]) / CAM["desvio"]["negrho"]])
    l = np.array(CAM["intercept"]) + np.array(CAM["coef"]) @ z; p = np.exp(l - l.max())
    return p / p.sum()


L = []
for i, r in d.iterrows():
    o = dict(lote=r.lote)
    img = cv2.imread(r.arquivo)
    k = cantos(img) if img is not None else None
    if k is None:
        o["falhou"] = "leitura" if img is None else "cantos"; L.append(o); continue
    k = np.asarray(k, float)
    kap = ((np.linalg.norm(k[1] - k[0]) + np.linalg.norm(k[2] - k[3])) / 2 / 63
           + (np.linalg.norm(k[3] - k[0]) + np.linalg.norm(k[2] - k[1])) / 2 / 88) / 2
    kg = np.array([[float(v) for v in q.split(",")] for q in r.cantos.split(";")])
    o["dif_canto_mm"] = float(np.linalg.norm(k - kg, axis=1).max() / kap)
    try:
        out, _, _ = mb.processar(img, k, kap, PPM_MEDIDA)
        o["rho_F_cl"] = out["rho_F"]
    except Exception as e:
        o["falhou"] = f"borda: {e}"; L.append(o); continue
    D.X = torch.from_numpy(mb.retificar_com_margem(img, k, PPM_REDE2)[None]).to(dev)
    o["s_cl"] = float(np.mean([rc.prever(D, m, np.array([0]))[0] for m in R2]))
    P = nota(o["s_cl"], -o["rho_F_cl"]); o.update(P8=P[0], P9=P[1], P10=P[2], nota_cl=int(CL[P.argmax()]))
    L.append(o)
    if i % 25 == 0:
        print(f"{i}/{len(d)}", flush=True)

T = d.merge(pd.DataFrame(L), on="lote"); T["y10"] = (T.nota == 10).astype(int)
T.to_csv(f"{a.saida}/teste_classico_lotes.csv", index=False)
ok = T.s_cl.notna(); X = T[ok]
rec = [((X.nota_cl == c) & (X.nota == c)).sum() / max((X.nota == c).sum(), 1) for c in CL]
res = {"n_lotes": len(T), "n_ok": int(ok.sum()), "falhas": T.falhou.value_counts().to_dict() if "falhou" in T else {},
       "dif_canto_vs_guardado_mm_max": round(float(X.dif_canto_mm.max()), 4),
       "dif_rhoF_vs_guardado_abs_max": round(float((X.rho_F_cl - X.rho_F).abs().max()), 5),
       "auc10_classico": boot(X, lambda x: auc(x.s_cl.values, x.y10.values))}
if "B2_final" in X:
    res["dif_escore_vs_B2_final_abs_max"] = round(float((X.s_cl - X.B2_final).abs().max()), 5)
res["nota3"] = dict(acuracia=round(float((X.nota_cl == X.nota).mean()), 3), acuracia_balanceada=round(float(np.mean(rec)), 3),
                    recall_8_9_10=[round(float(v), 3) for v in rec],
                    confusao_real_linhas_prevista_colunas=pd.crosstab(X.nota.astype(int), X.nota_cl).reindex(index=CL, columns=CL, fill_value=0).values.tolist())
res["esperado"] = "auc10 ~0,716, acuracia ~0,512; diferencas vs guardado ~0 (caminho deterministico)"
json.dump(res, open(f"{a.saida}/teste_classico_resultados.json", "w"), indent=1, default=str)
print(json.dumps(res, indent=1, default=str))
