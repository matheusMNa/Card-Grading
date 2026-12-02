"""Modelo final da Rede 2 (D25, D27): treina em TODOS os lotes `weekly` (762 lotes, 254 cartas), com a configuracao
escolhida (Optuna ou padrao de D22), em varias sementes, salva os pesos e avalia UMA VEZ no conjunto `fixed`.

Regras (para o numero de `fixed` continuar valendo):
  - `fixed` nao entra no treino nem no Optuna. Nao altere a configuracao depois de ver o AUC de `fixed`.
  - O AUC de `fixed` e um unico numero com IC largo (114 cartas); nao e comparavel ao AUC de validacao cruzada.

Uso (Colab ou cluster):
  python3 rede2_final.py cartas.npz manifesto.csv --mascara anel --config optuna_melhores.json --sementes 3 --saida final
  python3 rede2_final.py cartas.npz manifesto.csv --mascara anel --lr 1e-4 --wd 1e-4 --epocas 20 --congelar 0   # padrao de D22
Saidas em --saida: modelo_final_s<k>.pt, rede2_final_predicoes.csv, rede2_final_resultados.json.
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

import rede2_core as rc


def auc(s, y):
    y = np.asarray(y)
    r = rankdata(s)
    n1 = y.sum()
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def boot(d, col, B, seed, y=None):
    """AUC de 10 contra o resto e IC95 por bootstrap sobre cartas (chave)."""
    g = list(d.reset_index(drop=True).groupby("chave").indices.values())
    d = d.reset_index(drop=True)
    y = (d.nota == 10).astype(int).values
    pt = auc(d[col].values, y)
    r = np.random.default_rng(seed)
    bs = []
    for _ in range(B):
        ix = np.concatenate([g[i] for i in r.integers(0, len(g), len(g))])
        if 0 < y[ix].sum() < len(ix):
            bs.append(auc(d[col].values[ix], y[ix]))
    return pt, *np.percentile(bs, [2.5, 97.5])


def dif(d, ca, cb, B, seed):
    g = list(d.reset_index(drop=True).groupby("chave").indices.values())
    d = d.reset_index(drop=True)
    y = (d.nota == 10).astype(int).values
    f = lambda ix: auc(d[ca].values[ix], y[ix]) - auc(d[cb].values[ix], y[ix])
    pt = f(np.arange(len(d)))
    r = np.random.default_rng(seed)
    bs = []
    for _ in range(B):
        ix = np.concatenate([g[i] for i in r.integers(0, len(g), len(g))])
        if 0 < y[ix].sum() < len(ix):
            bs.append(f(ix))
    return pt, *np.percentile(bs, [2.5, 97.5])


ap = argparse.ArgumentParser()
ap.add_argument("cartas")
ap.add_argument("manifesto")
ap.add_argument("--mascara", default="anel", choices=["nenhuma", "margem", "anel", "interior"])
ap.add_argument("--anel-mm", type=float, default=8.0)
ap.add_argument("--config", default=None, help="optuna_melhores.json (usa o campo params)")
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--wd", type=float, default=1e-4)
ap.add_argument("--epocas", type=int, default=20)
ap.add_argument("--congelar", type=int, default=0)
ap.add_argument("--sementes", type=int, default=3)
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--reduzir", type=float, default=1.0, help="so para testar o codigo")
ap.add_argument("--sem-pretreino", action="store_true", help="so para testar o codigo")
ap.add_argument("--saida", default="final")
a = ap.parse_args()
os.makedirs(a.saida, exist_ok=True)

cfg = dict(lr=a.lr, wd=a.wd, epocas=a.epocas, congelar=a.congelar, lote=16)
origem = "argumentos (padrao de D22 se nao alterados)"
if a.config:
    p = json.load(open(a.config))["params"]
    cfg.update({k: p[k] for k in ("lr", "wd", "epocas", "congelar") if k in p})
    origem = f"{a.config}"
print("configuracao:", cfg, "| origem:", origem, "| mascara:", a.mascara, flush=True)

D = rc.Dados(a.cartas, a.manifesto, a.mascara, a.anel_mm, a.reduzir)
ITR, IAT = D.ITR, D.IAT
print(f"treino: {len(ITR)} lotes, {len(np.unique(D.chave[ITR]))} cartas | atalho (fixed): {len(IAT)} lotes, "
      f"{len(np.unique(D.chave[IAT]))} cartas | dispositivo {D.dev} amp={D.amp} {D.amp_dtype}", flush=True)
assert not set(D.chave[ITR]) & set(D.chave[IAT]), "carta em comum entre treino e fixed"

pred = D.man.iloc[IAT][["lote", "chave", "nota", "tipo"]].copy().reset_index(drop=True)
t0 = time.time()
for s in range(a.sementes):
    m = rc.treinar(D, ITR, cfg, 1000 + s, pretreino=not a.sem_pretreino, log=lambda x: print(x, flush=True))
    pred[f"s{s}"] = rc.prever(D, m, IAT)
    torch.save(m.state_dict(), f"{a.saida}/modelo_final_s{s}.pt")
    print(f"semente {s} pronta ({time.time() - t0:.0f} s); pesos salvos", flush=True)
    del m
    if D.dev == "cuda":
        torch.cuda.empty_cache()

cols = [f"s{s}" for s in range(a.sementes)]
pred["B2_final"] = pred[cols].mean(axis=1)
if "rho_F" in D.man.columns:
    pred["B0"] = -D.man.iloc[IAT].rho_F.values            # geometria nos mesmos lotes, para comparar
pred.to_csv(f"{a.saida}/rede2_final_predicoes.csv", index=False)

res = {"config": cfg, "origem_config": origem, "mascara": a.mascara, "sementes": a.sementes,
       "n_treino_lotes": int(len(ITR)), "n_fixed_lotes": int(len(IAT)), "n_fixed_cartas": int(len(np.unique(D.chave[IAT]))),
       "dispositivo": D.dev, "tempo_s": round(time.time() - t0),
       "aviso": "Avaliacao UNICA em fixed. Nao alterar a configuracao depois deste numero."}
res["auc_fixed_B2_final"] = dict(zip(("auc", "ic_lo", "ic_hi"), [round(x, 4) for x in boot(pred, "B2_final", a.boot, 7)]))
for s in range(a.sementes):
    res[f"auc_fixed_semente{s}"] = round(auc(pred[f"s{s}"].values, (pred.nota == 10).astype(int).values), 4)
if "B0" in pred:
    res["auc_fixed_B0"] = dict(zip(("auc", "ic_lo", "ic_hi"), [round(x, 4) for x in boot(pred, "B0", a.boot, 7)]))
    res["dif_pareada_B2_menos_B0"] = dict(zip(("dif", "ic_lo", "ic_hi"), [round(x, 4) for x in dif(pred, "B2_final", "B0", a.boot, 7)]))
json.dump(res, open(f"{a.saida}/rede2_final_resultados.json", "w"), indent=1)
print(json.dumps(res, indent=1))
