"""Rede 2: PSA 10 contra PSA 9 a partir da carta retificada (sem o rotulo do slab).

Escada de modelos, todos avaliados nos mesmos 5 folds agrupados por carta:
  B0  regra publicada da PSA aplicada a centralizacao medida (escore = -rho_F)
  B1  regressao logistica sobre as medidas geometricas (medidas.csv)
  B2  ResNet-18 pre-treinada ajustada na carta retificada (3 sementes)
  V7  mesma ResNet-18 treinada so na regiao do rotulo do slab (teste de atalho)
Metricas: AUC, Brier, acuracia, ECE (10 faixas), com IC de 95% por bootstrap
reamostrando grupos (cartas). Predicoes fora do fold vao para rede2_predicoes.csv.

Uso: python3 rede2_nota.py dados/cartas.npz dados/rotulos.npz medidas.csv [--epocas 20]
"""
import argparse, json, time
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ap = argparse.ArgumentParser()
ap.add_argument("cartas"); ap.add_argument("rotulos"); ap.add_argument("medidas")
ap.add_argument("--manifesto", default="manifesto.csv")
ap.add_argument("--epocas", type=int, default=20)
ap.add_argument("--lote", type=int, default=16)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--sementes", type=int, default=3)
ap.add_argument("--sem-pretreino", action="store_true")
ap.add_argument("--pular-cnn", action="store_true")
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"

C = np.load(a.cartas, allow_pickle=True); RT = np.load(a.rotulos)
y, grupo, fold = C["y"], C["grupo"], C["fold"]
med = pd.read_csv(a.medidas)
assert (med.arquivo.values == C["arquivo"]).all(), "medidas.csv fora de ordem"
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)
# fonte da imagem: confunde com a nota (capturas de tela quase so PSA 10, eBay quase so PSA 9)
man = pd.read_csv(a.manifesto)
fonte = np.where(man.nome.str.startswith("Screenshot"), "captura",
         np.where(man.nome.str.startswith("s-l"), "ebay", np.where(man.w >= 1179, "foto_grande", "outro")))
ESTRATO = fonte == "foto_grande"          # unico estrato com 9 e 10 equilibrados


# ------------------------------------------------------------------ metricas
def metricas(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    auc = roc_auc_score(y, p) if len(set(y)) > 1 else np.nan
    bins = np.minimum((p * 10).astype(int), 9)
    ece = sum(abs(p[bins == b].mean() - y[bins == b].mean()) * (bins == b).mean() for b in range(10) if (bins == b).any())
    return dict(auc=auc, brier=float(np.mean((p - y) ** 2)), acc=float(np.mean((p > 0.5) == y)), ece=float(ece))


def com_ic(p, y, g, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    base = metricas(p, y)
    ug = np.unique(g); idx = {u: np.flatnonzero(g == u) for u in ug}
    boots = []
    for _ in range(n):
        s = np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])
        boots.append(metricas(p[s], y[s]))
    out = {}
    for k in base:
        v = np.array([b[k] for b in boots], float)
        out[k] = [round(base[k], 4), round(float(np.nanpercentile(v, 2.5)), 4), round(float(np.nanpercentile(v, 97.5)), 4)]
    return out


# ------------------------------------------------------------------ B0 e B1
pred = pd.DataFrame(dict(arquivo=C["arquivo"], y=y, grupo=grupo, fold=fold, fonte=fonte))
# linha de base do confundimento: so a fonte da imagem, frequencia de 10 por fonte no treino
pred["B_fonte"] = np.nan
for f in range(5):
    tr, te = fold != f, fold == f
    freq = pd.Series(y[tr]).groupby(fonte[tr]).mean()
    pred.loc[te, "B_fonte"] = [freq.get(s, y[tr].mean()) for s in fonte[te]]
pred["B0"] = 1 / (1 + np.exp((med.rho_F.values - 0.55) / 0.02))     # escore monotono em -rho_F
cols = ["rho_LR", "rho_TB", "rho_LR_pior", "rho_TB_pior", "w_esq", "w_dir", "w_sup", "w_inf", "kappa"]
Xf = med[cols].fillna(med[cols].median()).values
pred["B1"] = np.nan
for f in range(5):
    tr, te = fold != f, fold == f
    lr = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=10, cv=4, max_iter=2000))
    lr.fit(Xf[tr], y[tr]); pred.loc[te, "B1"] = lr.predict_proba(Xf[te])[:, 1]


# ------------------------------------------------------------------ CNN
def tensor(img):
    x = (img[..., ::-1].astype(np.float32) / 255 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


def aumentar(img, rng):
    """Preserva a centralizacao: espelhos (trocam lados opostos, rho igual), rotacao
    de ate 3 graus, brilho/contraste. Sem translacao nem recorte."""
    if rng.random() < 0.5: img = img[:, ::-1]
    if rng.random() < 0.5: img = img[::-1]
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-3, 3), 1.0)
    img = cv2.warpAffine(np.ascontiguousarray(img), M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    return np.clip(img.astype(np.float32) * rng.uniform(0.8, 1.2) + rng.uniform(-20, 20), 0, 255).astype(np.uint8)


def cnn_oof(X, nome, so_estrato=False):
    oof = np.full((a.sementes, len(y)), np.nan)
    for s in range(a.sementes):
        for f in range(5):
            torch.manual_seed(100 * s + f); rng = np.random.default_rng(100 * s + f)
            tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
            if so_estrato:
                tr, te = tr[ESTRATO[tr]], te[ESTRATO[te]]
            m = torchvision.models.resnet18(weights=None if a.sem_pretreino else "IMAGENET1K_V1")
            m.fc = nn.Linear(m.fc.in_features, 1); m = m.to(dev)
            opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-4)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epocas)
            pos = y[tr].mean(); pw = torch.tensor([(1 - pos) / pos], device=dev)
            t0 = time.time()
            for ep in range(a.epocas):
                m.train(); perm = rng.permutation(tr)
                for b in range(0, len(perm), a.lote):
                    ids = perm[b:b + a.lote]
                    xb = torch.stack([tensor(aumentar(X[i], rng)) for i in ids]).to(dev)
                    yb = torch.tensor(y[ids], dtype=torch.float32, device=dev)
                    loss = F.binary_cross_entropy_with_logits(m(xb)[:, 0], yb, pos_weight=pw)
                    opt.zero_grad(); loss.backward(); opt.step()
                sch.step()
            m.eval()
            with torch.no_grad():
                for b in range(0, len(te), 32):
                    ids = te[b:b + 32]
                    xb = torch.stack([tensor(X[i]) for i in ids]).to(dev)
                    oof[s, ids] = torch.sigmoid(m(xb)[:, 0]).cpu().numpy()
            print(f"{nome} semente {s} fold {f} ok ({time.time() - t0:.0f}s)", flush=True)
    return oof.mean(0)


if not a.pular_cnn:
    pred["B2"] = cnn_oof(C["x"], "B2 carta")
    pred["B2_so_fotos_grandes"] = cnn_oof(C["x"], "B2 so fotos grandes", so_estrato=True)
    pred["V7_rotulo"] = cnn_oof(RT["x"], "V7 rotulo")

res = {"todas_as_imagens": {}, "so_fotos_grandes": {}}
for col in [c for c in ("B_fonte", "B0", "B1", "B2", "V7_rotulo") if c in pred]:
    res["todas_as_imagens"][col] = com_ic(pred[col].values, y, grupo)
for col in [c for c in ("B0", "B1", "B2", "B2_so_fotos_grandes", "V7_rotulo") if c in pred]:
    s = ESTRATO & pred[col].notna().values
    res["so_fotos_grandes"][col] = com_ic(pred[col].values[s], y[s], grupo[s])
res["n_fotos_grandes"] = int(ESTRATO.sum()); res["n_10_fotos_grandes"] = int(y[ESTRATO].sum())
res["prevalencia_10"] = float(y.mean())
res["brier_so_prevalencia"] = float(np.mean((y.mean() - y) ** 2))
pred.to_csv("rede2_predicoes.csv", index=False)
json.dump(res, open("rede2_resultados.json", "w"), indent=1)
for k, v in res.items():
    print(k, v)
