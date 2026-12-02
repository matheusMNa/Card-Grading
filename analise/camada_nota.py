"""Camada de nota (10, 9, 8) sobre escores ja existentes, sem retreino de rede (D30, D31; alternativa A).

Ajuste: regressao logistica multinomial (C=10) em [escore anel padronizado, -rho_F padronizado], so com os escores
FORA DO FOLD de `weekly` (ablacao anel, D24). Padronizacao com media e desvio de `weekly`.
Aplicacao: UMA vez em `fixed`, com o escore do modelo final (B2_final). Antes, diagnostico de escala sem rotulos:
B2_final em fixed contra o escore anel de D24 nos mesmos lotes. Se a escala divergir (|d| de Cohen > 0,5 ou razao de
desvios fora de [0,67; 1,5]), a camada e aplicada ao escore de D24 e isso e declarado.

Uso: python3 camada_nota.py ablacao_abl_anel_predicoes.csv rede2_final_predicoes.csv manifesto.csv --saida out
Saidas: camada_nota.json (coeficientes e padronizacao, lido por redes/teste_pipeline.py), camada_nota_fixed.csv,
camada_nota_resultados.json, fig10_confusao, fig11_calibracao, fig12_cobertura (PNG e SVG).
"""
import argparse, json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score

CL = np.array([8, 9, 10])
AZ, LA, VM, CZ = "#0072B2", "#E69F00", "#D55E00", "#555555"

ap = argparse.ArgumentParser()
ap.add_argument("anel"); ap.add_argument("final"); ap.add_argument("manifesto")
ap.add_argument("--saida", default="camada"); ap.add_argument("--boot", type=int, default=2000)
a = ap.parse_args(); os.makedirs(a.saida, exist_ok=True)

N = pd.read_csv(a.anel)[["lote", "chave", "nota", "tipo", "fold", "B2"]].rename(columns={"B2": "anel"})
M = pd.read_csv(a.manifesto)[["lote", "rho_F"]]
F = pd.read_csv(a.final)[["lote", "B2_final"]]
d = N.merge(M, on="lote"); d["negrho"] = -d.rho_F; d["nota"] = d.nota.astype(int)
W = d[d.tipo == "weekly"].reset_index(drop=True)
X = d[d.tipo == "fixed"].merge(F, on="lote").reset_index(drop=True)
assert len(W) == 762 and len(X) == 125, (len(W), len(X))

mu = W[["anel", "negrho"]].mean(); sd = W[["anel", "negrho"]].std()
z = lambda df, s: np.c_[(df[s] - mu.anel) / sd.anel, (df.negrho - mu.negrho) / sd.negrho]


def met(y, P):
    pr = CL[P.argmax(1)]
    rec = [(pr[y == c] == c).mean() for c in CL]
    return dict(acc=(pr == y).mean(), acc_bal=np.mean(rec), qwk=cohen_kappa_score(y, pr, weights="quadratic"),
                erro_10_8=(np.abs(pr - y) == 2).mean(), rec8=rec[0], rec9=rec[1], rec10=rec[2],
                brier10=np.mean((P[:, 2] - (y == 10)) ** 2))


def boot(df, P, B, seed=7):
    y = df.nota.values; g = list(df.groupby("chave").indices.values()); r = np.random.default_rng(seed)
    pt = met(y, P); bs = []
    for _ in range(B):
        ix = np.concatenate([g[i] for i in r.integers(0, len(g), len(g))])
        if len(np.unique(y[ix])) == 3:
            bs.append(met(y[ix], P[ix]))
    return {k: [round(pt[k], 3)] + list(np.round(np.percentile([b[k] for b in bs], [2.5, 97.5]), 3)) for k in pt}


# 1) validacao cruzada aninhada em weekly (folds por carta ja no manifesto)
Pw = np.zeros((len(W), 3))
for f in sorted(W.fold.unique()):
    tr, te = W.fold != f, W.fold == f
    Pw[te] = LogisticRegression(C=10, max_iter=2000).fit(z(W[tr], "anel"), W.nota[tr]).predict_proba(z(W[te], "anel"))
res = {"weekly_cv": boot(W, Pw, a.boot)}

# 2) camada final, ajustada em todo o weekly
lr = LogisticRegression(C=10, max_iter=2000).fit(z(W, "anel"), W.nota)
json.dump({"classes": CL.tolist(), "coef": lr.coef_.tolist(), "intercept": lr.intercept_.tolist(),
           "media": {"anel": mu.anel, "negrho": mu.negrho}, "desvio": {"anel": sd.anel, "negrho": sd.negrho},
           "entradas": ["escore Rede 2 anel", "-rho_F"]}, open(f"{a.saida}/camada_nota.json", "w"), indent=1)

# 3) diagnostico de escala sem rotulos (fixed: B2_final contra escore anel de D24)
dC = (X.B2_final.mean() - X.anel.mean()) / np.sqrt((X.B2_final.var() + X.anel.var()) / 2)
rs = X.B2_final.std() / X.anel.std()
diag = dict(media_final=round(X.B2_final.mean(), 3), media_d24=round(X.anel.mean(), 3),
            dp_final=round(X.B2_final.std(), 3), dp_d24=round(X.anel.std(), 3), d_cohen=round(dC, 3),
            razao_dp=round(rs, 3), spearman=round(spearmanr(X.B2_final, X.anel)[0], 3))
ok = abs(dC) <= 0.5 and 0.67 <= rs <= 1.5
diag["escore_usado"] = "B2_final" if ok else "anel_D24 (escala divergente; fixed ja visto em D24)"
res["diagnostico_escala"] = diag
s = "B2_final" if ok else "anel"

# 4) aplicacao unica em fixed + linhas de base
Px = lr.predict_proba(z(X, s))
res["fixed_camada"] = boot(X, Px, a.boot)
lr_r = LogisticRegression(C=10, max_iter=2000).fit(z(W, "anel")[:, 1:], W.nota)
res["fixed_so_rhoF"] = boot(X, lr_r.predict_proba(z(X, s)[:, 1:]), a.boot)
regra = np.select([X.rho_F <= .55, X.rho_F <= .60], [10, 9], 8)        # limiares PSA [a verificar]
res["fixed_regra_PSA"] = boot(X, np.eye(3)[np.searchsorted(CL, regra)], a.boot)
res["constante"] = "acuracia balanceada 0,333"
out = X[["lote", "chave", "nota", "rho_F", s]].copy()
out[["P8", "P9", "P10"]] = Px; out["prev"] = CL[Px.argmax(1)]; out["conf"] = Px.max(1)
out.to_csv(f"{a.saida}/camada_nota_fixed.csv", index=False)

# figuras
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.formatter.use_locale": False})
v = lambda x: f"{x:.2f}".replace(".", ",")
def salvar(fig, nome):
    fig.tight_layout()
    for e in ("png", "svg"):
        fig.savefig(f"{a.saida}/{nome}.{e}", dpi=200)
    plt.close(fig)

cm = pd.crosstab(pd.Categorical(out.nota, CL), pd.Categorical(out.prev, CL), dropna=False).values
fig, ax = plt.subplots(figsize=(4.2, 3.8))
ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
for i in range(3):
    for j in range(3):
        ax.text(j, i, f"{cm[i, j]}\n({v(cm[i, j] / cm[i].sum())})", ha="center", va="center",
                color="white" if cm[i, j] / cm[i].sum() > .6 else "black", fontsize=10)
ax.set_xticks(range(3), CL); ax.set_yticks(range(3), CL)
ax.set_xlabel("nota prevista"); ax.set_ylabel("nota PSA"); salvar(fig, "fig10_confusao")

q = pd.qcut(out.P10, 5, labels=False, duplicates="drop")
cal = out.assign(q=q, y10=(out.nota == 10)).groupby("q").agg(p=("P10", "mean"), o=("y10", "mean"), n=("y10", "size"))
fig, ax = plt.subplots(figsize=(4.2, 3.8))
ax.plot([0, 1], [0, 1], "--", color=CZ, lw=1, label="calibração perfeita")
ax.plot(cal.p, cal.o, "o-", color=AZ, ms=7, lw=2, label="quintis de P(10)")
ax.set_xlabel("P(10) prevista"); ax.set_ylabel("fração observada de nota 10")
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.legend(frameon=False, fontsize=9); salvar(fig, "fig11_calibracao")

o = out.sort_values("conf", ascending=False).reset_index(drop=True)
cov = np.arange(1, len(o) + 1) / len(o); acc = np.cumsum(o.prev == o.nota) / np.arange(1, len(o) + 1)
fig, ax = plt.subplots(figsize=(4.6, 3.6))
ax.plot(cov, acc, color=AZ, lw=2, label="camada (anel + $\\rho_F$)")
ax.axhline(res["fixed_regra_PSA"]["acc"][0], color=LA, ls="--", lw=1.5, label="regra PSA sobre $\\rho_F$")
ax.axhline((o.nota == 10).mean(), color=CZ, ls=":", lw=1.5, label="sempre 10")
ax.set_xlabel("cobertura (fração mais confiante respondida)"); ax.set_ylabel("acurácia")
ax.set_ylim(0, 1); ax.legend(frameon=False, fontsize=9); salvar(fig, "fig12_cobertura")

res["cobertura"] = {f"{int(c * 100)}%": round(float(acc[int(np.ceil(c * len(o))) - 1]), 3) for c in (1, .75, .5, .25)}
res["calibracao_quintis"] = cal.round(3).to_dict(orient="list")
res["matriz_confusao_fixed"] = cm.tolist()
json.dump(res, open(f"{a.saida}/camada_nota_resultados.json", "w"), indent=1, default=float)
print(json.dumps(res, indent=1, default=float))
