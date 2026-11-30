"""Rede 2 na Fanatics: PSA 10 contra {9, 8} a partir da carta retificada (D05, D07, D20, D22).

Dados: saida de preparar_fanatics.py. Conjunto `treino` = trios inteiramente /weekly/ (uma carta com um lote em
cada nota 10, 9 e 8). Conjunto `atalho` = lotes /fixed/, nunca usados no treino: se o modelo depende do estilo
da foto do tipo /fixed/ (concentrado na nota 10, e mais escura), ele se comporta de modo diferente nesse conjunto.

Escada, nos mesmos 5 folds por carta:
  B0   escore = -rho_F medido (regra da PSA sem limiar fixo)
  B1   regressao logistica sobre as medidas geometricas (sem kappa)
  B2   ResNet-18 pre-treinada na carta retificada (660 x 910 px com --ppm 10)
  B2c  igual a B2, com 2 canais extras de coordenadas (x e y), para a rede poder usar a posicao absoluta
       das bordas (a ResNet com pooling global e quase invariante a translacao e perderia a centralizacao)
Detalhes de treino: AdamW, lr 1e-4, cosseno, 20 epocas, lote 16, perda BCE com peso da classe positiva,
3 sementes. Aumento: so espelhos horizontal e vertical (preservam rho). Cada imagem e padronizada por canal
(media 0, desvio 1) para remover a diferenca de brilho entre tipos de URL (D20); desligue com --sem-norm-img.
Sem recorte, translacao nem rotacao, que alterariam a centralizacao aparente.

Metricas (sem calibracao, pois o peso da classe desloca as probabilidades): AUC de 10 contra {9, 8}, e AUC de
10 x 9, 10 x 8 e 9 x 8 (comparando os escores do modelo de 10), e `top1`: fracao dos trios em que o lote de nota 10
recebe o maior escore (acaso = 1/3). IC de 95% por bootstrap reamostrando cartas (2000 repeticoes).
Cada metrica sai em tres subconjuntos: todos os lotes de treino, so os "plausiveis" (as 4 bordas medidas entre
2,3 e 4,7 mm; ver D21, pos-hoc) e o conjunto `atalho`.

Uso: python3 rede2_fanatics.py dados_fanatics/cartas.npz dados_fanatics/manifesto.csv [--epocas 20] [--sementes 3]
Saidas: rede2_fanatics_predicoes.csv, rede2_fanatics_resultados.json
"""
import argparse
import json
import time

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
ap.add_argument("cartas")
ap.add_argument("manifesto")
ap.add_argument("--epocas", type=int, default=20)
ap.add_argument("--lote", type=int, default=16)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--sementes", type=int, default=3)
ap.add_argument("--variantes", default="b2,b2c")
ap.add_argument("--sem-norm-img", action="store_true")
ap.add_argument("--sem-pretreino", action="store_true")
ap.add_argument("--pular-cnn", action="store_true")
ap.add_argument("--reduzir", type=float, default=1.0, help="fator de reducao das imagens (so para testar o codigo)")
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--prefixo", default="rede2_fanatics")
ap.add_argument("--mascara", default="nenhuma", choices=["nenhuma", "margem", "anel", "interior"],
                help="ablacao (D24): margem = so a carta (tira a moldura do slab); anel = so a faixa de --anel-mm da borda "
                     "para dentro; interior = so o que fica dentro dessa faixa. Fora da regiao mantida o pixel vale 0 "
                     "(a media da imagem) e a padronizacao por imagem usa so os pixels mantidos.")
ap.add_argument("--anel-mm", type=float, default=8.0)
ap.add_argument("--wd", type=float, default=1e-4, help="decaimento de pesos do AdamW")
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
AMP = dev == "cuda" and torch.cuda.is_bf16_supported()      # T4 (Turing) nao tem bf16 nativo
if dev == "cuda":
    torch.backends.cudnn.benchmark = True
    print("GPU:", torch.cuda.get_device_name(0), "| bf16:", AMP, flush=True)
    if not AMP:
        print("AVISO: GPU sem bf16; treino em fp32, bem mais lento. Peca uma GPU Ampere ou mais nova.", flush=True)

C = np.load(a.cartas)
man = pd.read_csv(a.manifesto)
assert (np.array(man.lote.tolist()) == C["lote"]).all(), "manifesto fora de ordem"
X = C["x"]
if a.reduzir != 1.0:
    X = np.stack([cv2.resize(im, None, fx=a.reduzir, fy=a.reduzir, interpolation=cv2.INTER_AREA) for im in X])
N = len(man)
nota = man.nota.values
y = (nota == 10).astype(int)
fold = man.fold.values
conj = man.conjunto.values
ITR = np.flatnonzero(conj == "treino")
IAT = np.flatnonzero(conj == "atalho")
chave = man.chave.values
W4 = man[["w_esq", "w_dir", "w_sup", "w_inf"]].values
PLAUS = np.isfinite(W4).all(1) & (W4 >= 2.3).all(1) & (W4 <= 4.7).all(1)
print(f"{len(ITR)} lotes de treino ({len(np.unique(chave[ITR]))} cartas), {len(IAT)} de atalho; "
      f"plausiveis no treino: {PLAUS[ITR].sum()}; dispositivo {dev}", flush=True)


# ------------------------------------------------------------------ metricas
def auc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    return roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg])


def metricas(p, idx, trio):
    """p: escore por carta de X; idx: indices usados; trio: calcula top1 (so para o treino)."""
    s = {k: p[idx[nota[idx] == k]] for k in (10, 9, 8)}
    out = {"auc_10_vs_resto": auc(s[10], np.r_[s[9], s[8]]), "auc_10_vs_9": auc(s[10], s[9]),
           "auc_10_vs_8": auc(s[10], s[8]), "auc_9_vs_8": auc(s[9], s[8])}
    if trio:
        por = pd.DataFrame({"g": chave[idx], "n": nota[idx], "p": p[idx]}).pivot(index="g", columns="n", values="p").dropna()
        out["top1_trio"] = float((por[10] > por[[9, 8]].max(axis=1)).mean()) if len(por) else np.nan
        out["n_trios"] = int(len(por))
    return out


def com_ic(p, idx, trio, n_boot, seed=0):
    base = metricas(p, idx, trio)
    rng = np.random.default_rng(seed)
    grupos = pd.Series(idx).groupby(chave[idx]).apply(lambda s: s.values)
    gl = list(grupos.values)
    por = None
    if trio:    # pivot uma vez; no bootstrap, o top1 reamostra as cartas (linhas do pivot)
        por = pd.DataFrame({"g": chave[idx], "n": nota[idx], "p": p[idx]}).pivot(index="g", columns="n", values="p").dropna()
        top = (por[10] > por[[9, 8]].max(axis=1)).values.astype(float)
    boots = []
    for _ in range(n_boot):
        sel = np.concatenate([gl[i] for i in rng.integers(0, len(gl), len(gl))])
        b = metricas(p, sel, False)               # AUCs com lotes repetidos na amostra, sem o pivot
        if trio:
            b["top1_trio"] = float(top[rng.integers(0, len(top), len(top))].mean())
        boots.append(b)
    out = {}
    for k, v in base.items():
        if k == "n_trios":
            out[k] = v
            continue
        arr = np.array([b[k] for b in boots], float)
        out[k] = [round(float(v), 4), round(float(np.nanpercentile(arr, 2.5)), 4), round(float(np.nanpercentile(arr, 97.5)), 4)]
    return out


# ------------------------------------------------------------------ B0 e B1
pred = man[["lote", "chave", "nota", "tipo", "conjunto", "fold"]].copy()
pred["B0"] = -man.rho_F.values
COLS = ["rho_LR", "rho_TB", "w_esq", "w_dir", "w_sup", "w_inf", "mad_esq", "mad_dir", "mad_sup", "mad_inf",
        "inclin_esq", "inclin_dir", "inclin_sup", "inclin_inf"]
Xg_ = man[COLS].fillna(man[COLS].median()).values
pred["B1"] = np.nan
pat = np.zeros(len(IAT))
for f in range(5):
    tr, te = ITR[fold[ITR] != f], ITR[fold[ITR] == f]
    lr = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=10, cv=4, max_iter=2000))
    lr.fit(Xg_[tr], y[tr])
    pred.loc[te, "B1"] = lr.predict_proba(Xg_[te])[:, 1]
    pat += lr.predict_proba(Xg_[IAT])[:, 1] / 5
pred.loc[IAT, "B1"] = pat


# ------------------------------------------------------------------ CNN
Xg = torch.from_numpy(X).to(dev)                         # uint8 (N, H, W, 3) BGR, tudo na GPU
H, W = X.shape[1:3]
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
YY = torch.linspace(-1, 1, H, device=dev).view(1, 1, H, 1).expand(1, 1, H, W)
XX = torch.linspace(-1, 1, W, device=dev).view(1, 1, 1, W).expand(1, 1, H, W)


def construir_mascara(modo, H, W, anel_mm, margem_mm=1.5, alt_mm=88.0):
    """Mascara 0/1 (1, 1, H, W). A imagem tem a carta (63 x 88 mm) mais margem_mm de cada lado, entao px/mm = H / (88 + 2 margem)."""
    if modo == "nenhuma":
        return None
    ppm = H / (alt_mm + 2 * margem_mm)
    m = int(round(margem_mm * ppm))
    r = int(round(anel_mm * ppm))
    k = torch.zeros(H, W)
    if modo == "margem":
        k[m:H - m, m:W - m] = 1
    elif modo == "anel":
        k[m:H - m, m:W - m] = 1
        k[m + r:H - m - r, m + r:W - m - r] = 0
    elif modo == "interior":
        k[m + r:H - m - r, m + r:W - m - r] = 1
    return k.view(1, 1, H, W).to(dev)


KEEP = construir_mascara(a.mascara, H, W, a.anel_mm)
if KEEP is not None:
    print(f"mascara {a.mascara}: mantem {100 * KEEP.mean().item():.1f}% dos pixels", flush=True)


def batch(ids, aug, rng, coord):
    xb = Xg[torch.as_tensor(ids, device=dev)].permute(0, 3, 1, 2).flip(1).float() / 255   # BGR -> RGB
    if aug:
        for i in range(len(ids)):
            if rng.random() < 0.5:
                xb[i] = xb[i].flip(2)
            if rng.random() < 0.5:
                xb[i] = xb[i].flip(1)
    if a.sem_norm_img:
        if aug:
            xb = xb * float(rng.uniform(0.85, 1.15)) + float(rng.uniform(-0.06, 0.06))
        xb = (xb - MEAN) / STD
        if KEEP is not None:
            xb = xb * KEEP
    elif KEEP is None:
        xb = (xb - xb.mean((2, 3), keepdim=True)) / (xb.std((2, 3), keepdim=True) + 1e-3)
    else:                                    # estatisticas so nos pixels mantidos, para a regiao mascarada nao vazar brilho
        n = KEEP.sum()
        mu = (xb * KEEP).sum((2, 3), keepdim=True) / n
        sd = ((((xb - mu) * KEEP) ** 2).sum((2, 3), keepdim=True) / n).sqrt()
        xb = (xb - mu) / (sd + 1e-3) * KEEP
    if coord:
        xb = torch.cat([xb, YY.expand(len(ids), -1, -1, -1), XX.expand(len(ids), -1, -1, -1)], 1)
    return xb.contiguous(memory_format=torch.channels_last)


def modelo(coord):
    m = torchvision.models.resnet18(weights=None if a.sem_pretreino else "IMAGENET1K_V1")
    if coord:
        w = m.conv1.weight.data
        c = nn.Conv2d(5, 64, 7, 2, 3, bias=False)
        c.weight.data[:, :3] = w
        c.weight.data[:, 3:] = 0
        m.conv1 = c
    m.fc = nn.Linear(m.fc.in_features, 1)
    return m.to(dev).to(memory_format=torch.channels_last)


def prever(m, ids, coord):
    m.eval()
    out = []
    with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16, enabled=AMP):
        for b in range(0, len(ids), 16):
            out.append(torch.sigmoid(m(batch(ids[b:b + 16], False, None, coord))[:, 0].float()).cpu().numpy())
    return np.concatenate(out) if out else np.array([])


def rodar(var):
    coord = var == "b2c"
    oof = np.full((a.sementes, N), np.nan)
    ata = np.zeros((a.sementes, len(IAT)))
    for s in range(a.sementes):
        for f in range(5):
            torch.manual_seed(100 * s + f)
            rng = np.random.default_rng(100 * s + f)
            tr, te = ITR[fold[ITR] != f], ITR[fold[ITR] == f]
            m = modelo(coord)
            opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=a.wd)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epocas)
            pos = y[tr].mean()
            pw = torch.tensor([(1 - pos) / pos], device=dev, dtype=torch.float32)
            t0 = time.time()
            for ep in range(a.epocas):
                m.train()
                perm = rng.permutation(tr)
                perda = 0.0
                for b in range(0, len(perm), a.lote):
                    ids = perm[b:b + a.lote]
                    if len(ids) < 2:
                        continue
                    yb = torch.tensor(y[ids], dtype=torch.float32, device=dev)
                    with torch.autocast(dev, dtype=torch.bfloat16, enabled=AMP):
                        z = m(batch(ids, True, rng, coord))[:, 0].float()
                    loss = F.binary_cross_entropy_with_logits(z, yb, pos_weight=pw)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    perda += float(loss) * len(ids)
                sch.step()
                if ep in (0, a.epocas - 1) or ep % 5 == 0:
                    print(f"  {var} semente {s} fold {f} epoca {ep} perda {perda / len(tr):.3f}", flush=True)
            oof[s, te] = prever(m, te, coord)
            if len(IAT):
                ata[s] += prever(m, IAT, coord) / 5
            print(f"{var} semente {s} fold {f} ok ({time.time() - t0:.0f}s)", flush=True)
    p = oof.mean(0)
    if len(IAT):
        p[IAT] = ata.mean(0)
    return p


if not a.pular_cnn:
    for v in a.variantes.split(","):
        pred[v.upper() if v != "b2c" else "B2c"] = rodar(v)

# ------------------------------------------------------------------ resultados
res = {"n_treino": int(len(ITR)), "n_cartas": int(len(np.unique(chave[ITR]))), "n_atalho": int(len(IAT)),
       "n_plausiveis_treino": int(PLAUS[ITR].sum()), "config": vars(a)}
for col in [c for c in ("B0", "B1", "B2", "B2c") if c in pred]:
    p = pred[col].values
    res[col] = {"treino_todos": com_ic(p, ITR, True, a.boot),
                "treino_plausiveis": com_ic(p, ITR[PLAUS[ITR]], False, a.boot),
                "atalho_fixed": com_ic(p, IAT, False, a.boot) if len(IAT) else None}
pred.to_csv(f"{a.prefixo}_predicoes.csv", index=False)
json.dump(res, open(f"{a.prefixo}_resultados.json", "w"), indent=1)
for col in [c for c in ("B0", "B1", "B2", "B2c") if c in res]:
    print(col, json.dumps(res[col]))
print("FIM")
