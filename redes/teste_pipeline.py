"""Teste do pipeline completo em `fixed`: foto -> Rede 1 (cantos) -> refino classico e rho_F -> recorte -> Rede 2 final
(anel, 3 sementes) -> camada de nota (10/9/8). Sem treino. Compara cada etapa com o caminho de referencia (cantos da
deteccao classica, que geraram os dados de treino e o AUC de 0,716).

Atencao: a Rede 1 foi treinada em fotos de cartas soltas (Roboflow); aqui a entrada sao fotos de slab. E um teste de
transferencia, nao de foto de celular. `fixed` ja foi usado para o AUC do modelo final; este teste nao escolhe nada.

Uso (de ~/pokemon, onde os caminhos de `arquivo` em medidas_fanatics.csv sao relativos):
  python3 card-grading/redes/teste_pipeline.py medidas_fanatics.csv dados_fanatics/manifesto.csv \
     --rede1 'resultados_roboflow/rede1_fold*.pt' --rede2 'resultados_rede2_final/modelo_final_s*.pt' \
     --camada camada_nota.json --saida teste_pipeline
Saidas: teste_pipeline_lotes.csv (um lote por linha) e teste_pipeline_resultados.json.
"""
import argparse, glob, json, os, sys
import cv2
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F, torchvision

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI); sys.path.insert(0, os.path.join(AQUI, "..", "medida"))
import rede2_core as rc          # noqa: E402
import medir_borda as mb         # noqa: E402
mb.EXT_SO_B = True; mb.JANELA_EXT = 0.5      # mesma configuracao v2 de medir_coleta.py
PPM_MEDIDA, PPM_REDE2, S, R = 12.0, 10.0, 512, 128
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)


class UNetResNet18(nn.Module):          # copia de rede1_cantos.py (aquele script treina ao ser importado)
    def __init__(self):
        super().__init__()
        r = torchvision.models.resnet18(weights=None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu); self.pool = r.maxpool
        self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4
        def bloco(cin, cout):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True),
                                 nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True))
        self.d3 = bloco(512 + 256, 256); self.d2 = bloco(256 + 128, 128); self.d1 = bloco(128 + 64, 64)
        self.head = nn.Conv2d(64, 4, 1)

    def forward(self, x):
        s = self.stem(x); e1 = self.l1(self.pool(s)); e2 = self.l2(e1); e3 = self.l3(e2); e4 = self.l4(e3)
        u = lambda t, ref: F.interpolate(t, size=ref.shape[-2:], mode="bilinear", align_corners=False)
        d = self.d3(torch.cat([u(e4, e3), e3], 1)); d = self.d2(torch.cat([u(d, e2), e2], 1))
        return self.head(self.d1(torch.cat([u(d, e1), e1], 1)))


def letterbox(img):
    h, w = img.shape[:2]; s = S / max(h, w)
    r = cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
    out = np.zeros((S, S, 3), np.uint8); oy, ox = (S - r.shape[0]) // 2, (S - r.shape[1]) // 2
    out[oy:oy + r.shape[0], ox:ox + r.shape[1]] = r
    return out, s, ox, oy


def decodificar(h):
    out = []
    for c in h:
        i = np.unravel_index(np.argmax(c), c.shape)
        y0, y1, x0, x1 = max(0, i[0] - 3), min(R, i[0] + 4), max(0, i[1] - 3), min(R, i[1] + 4)
        w = np.clip(c[y0:y1, x0:x1], 0, None); yy, xx = np.mgrid[y0:y1, x0:x1]
        out.append([(w * xx).sum() / (w.sum() + 1e-9), (w * yy).sum() / (w.sum() + 1e-9)])
    return (np.array(out) + 0.5) * (S / R) - 0.5


def cantos_rede1(modelos, img, dev):
    lb, s, ox, oy = letterbox(img)
    x = torch.from_numpy(((lb[..., ::-1].astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1).copy())[None].to(dev)
    with torch.no_grad():
        h = torch.stack([m(x)[0] for m in modelos]).mean(0).cpu().numpy()     # media dos mapas dos 5 folds
    return (decodificar(h) - [ox, oy]) / s


def kappa_de(k):
    larg = (np.linalg.norm(k[1] - k[0]) + np.linalg.norm(k[2] - k[3])) / 2
    alt = (np.linalg.norm(k[3] - k[0]) + np.linalg.norm(k[2] - k[1])) / 2
    return (larg / 63 + alt / 88) / 2


def auc(s, y):
    from scipy.stats import rankdata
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
ap.add_argument("--rede1", required=True, help="glob dos pesos rede1_fold*.pt")
ap.add_argument("--rede2", required=True, help="glob dos pesos modelo_final_s*.pt")
ap.add_argument("--camada", required=True, help="camada_nota.json de analise/camada_nota.py")
ap.add_argument("--saida", default="teste_pipeline"); ap.add_argument("--limite", type=int, default=0)
a = ap.parse_args(); os.makedirs(a.saida, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"

man = pd.read_csv(a.manifesto); man = man[man.tipo == "fixed"]
med = pd.read_csv(a.medidas)[["lote", "arquivo", "cantos"]]
d = man[["lote", "chave", "nota", "rho_F"]].merge(med, on="lote").reset_index(drop=True)
if a.limite:
    d = d.head(a.limite)
print(f"{len(d)} lotes fixed; dispositivo {dev}", flush=True)

p1, p2 = sorted(glob.glob(a.rede1)), sorted(glob.glob(a.rede2))
assert p1 and p2, f"pesos nao encontrados: rede1={p1} rede2={p2}"
R1 = []
for p in p1:
    m = UNetResNet18(); m.load_state_dict(torch.load(p, map_location=dev)); R1.append(m.to(dev).eval())

# objeto minimo com a mesma normalizacao e mascara `anel` de rede2_core.Dados
D = rc.Dados.__new__(rc.Dados); D.dev = dev; D.amp = dev == "cuda"
D.amp_dtype = torch.bfloat16 if dev == "cuda" and torch.cuda.get_device_capability()[0] >= 8 else torch.float16
D.H, D.W = int(round((88 + 3) * PPM_REDE2)), int(round((63 + 3) * PPM_REDE2)); D.keep = D._mascara("anel", 8.0)
R2 = []
for p in p2:
    m = rc.novo_modelo(D, pretreino=False, congelar=0); m.load_state_dict(torch.load(p, map_location=dev)); R2.append(m)
CAM = json.load(open(a.camada))


def escore(img, k):
    D.X = torch.from_numpy(mb.retificar_com_margem(img, k, PPM_REDE2)[None]).to(dev)
    return float(np.mean([rc.prever(D, m, np.array([0]))[0] for m in R2]))


def nota(s, negrho):
    zx = np.array([(s - CAM["media"]["anel"]) / CAM["desvio"]["anel"],
                   (negrho - CAM["media"]["negrho"]) / CAM["desvio"]["negrho"]])
    l = np.array(CAM["intercept"]) + np.array(CAM["coef"]) @ zx; p = np.exp(l - l.max()); p /= p.sum()
    return p


linhas = []
for i, r in d.iterrows():
    img = cv2.imread(r.arquivo)
    if img is None:
        linhas.append(dict(lote=r.lote, falhou="leitura")); continue
    kc = np.array([[float(v) for v in q.split(",")] for q in r.cantos.split(";")])
    k1 = cantos_rede1(R1, img, dev)
    kap = kappa_de(kc)
    o = dict(lote=r.lote, erro_canto_mm=float(np.linalg.norm(k1 - kc, axis=1).mean() / kap),
             erro_canto_max_mm=float(np.linalg.norm(k1 - kc, axis=1).max() / kap))
    o["s_ref"] = escore(img, kc)                    # cantos classicos (deve reproduzir B2_final)
    o["s_r1"] = escore(img, k1)                     # cantos da Rede 1
    try:
        out, _, _ = mb.processar(img, k1, kappa_de(k1), PPM_MEDIDA)
        o["rho_F_r1"] = out["rho_F"] if out and "rho_F" in out else np.nan
    except Exception:
        o["rho_F_r1"] = np.nan
    linhas.append(o)
    if i % 20 == 0:
        print(f"{i}/{len(d)} erro canto {o['erro_canto_mm']:.2f} mm", flush=True)

L = d.merge(pd.DataFrame(linhas), on="lote")
L["y10"] = (L.nota == 10).astype(int)
for tag, s, rho in (("ref", "s_ref", "rho_F"), ("r1", "s_r1", "rho_F_r1")):
    ok = L[rho].notna()
    P = np.array([nota(a_, -b_) if c_ else [np.nan] * 3 for a_, b_, c_ in zip(L[s], L[rho], ok)])
    L[[f"P8_{tag}", f"P9_{tag}", f"P10_{tag}"]] = P
    L[f"nota_{tag}"] = np.where(ok, np.array([8, 9, 10])[np.nan_to_num(P).argmax(1)], np.nan)
L.to_csv(f"{a.saida}/teste_pipeline_lotes.csv", index=False)

e = L.erro_canto_mm
res = {"n_lotes": len(L), "rede1_pesos": p1, "rede2_pesos": p2,
       "erro_canto_rede1_mm": dict(mediana=round(e.median(), 3), p90=round(e.quantile(.9), 3),
                                   frac_acima_0_5mm=round((e > .5).mean(), 3)),
       "auc10_ref": boot(L, lambda x: auc(x.s_ref.values, x.y10.values)),
       "auc10_rede1": boot(L, lambda x: auc(x.s_r1.values, x.y10.values)),
       "dif_auc_rede1_menos_ref": boot(L, lambda x: auc(x.s_r1.values, x.y10.values) - auc(x.s_ref.values, x.y10.values)),
       "corr_escore_ref_r1": round(L[["s_ref", "s_r1"]].corr(method="spearman").iloc[0, 1], 3)}
v = L.rho_F_r1.notna()
res["rho_F_rede1"] = dict(medidos=int(v.sum()), mediana_abs_dif=round((L.rho_F_r1 - L.rho_F)[v].abs().median(), 4),
                          p90_abs_dif=round((L.rho_F_r1 - L.rho_F)[v].abs().quantile(.9), 4))
for tag in ("ref", "r1"):
    w = L[f"nota_{tag}"].notna(); x = L[w]
    rec = [((x[f"nota_{tag}"] == c) & (x.nota == c)).sum() / max((x.nota == c).sum(), 1) for c in (8, 9, 10)]
    res[f"nota3_{tag}"] = dict(n=int(w.sum()), acuracia=round((x[f"nota_{tag}"] == x.nota).mean(), 3),
                               acuracia_balanceada=round(np.mean(rec), 3),
                               confusao=pd.crosstab(x.nota, x[f"nota_{tag}"]).to_dict())
res["checagem"] = "auc10_ref deve ficar perto de 0,716 (B2_final); se nao, a reconstrucao do recorte diverge do treino"
json.dump(res, open(f"{a.saida}/teste_pipeline_resultados.json", "w"), indent=1, default=str)
print(json.dumps(res, indent=1, default=str))
