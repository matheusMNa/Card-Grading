"""Painel unico das figuras 1 a 6 (conjunto `weekly`), em 3840 x 1500 px (12,8 x 5 pol a 300 dpi). So CPU.
Mesmos dados, funcoes e semente de figuras.py (bootstrap por carta, B = 2000, semente 7), reorganizados em 2 x 3:
  a) rho_F por nota   b) ajuste de tau          c) escada de AUC
  d) AUC por par      e) diferencas pareadas    f) teste de atalho (weekly x fixed)
Uso: python3 painel_weekly.py --manifesto manifesto.csv --pred rede2_fanatics_predicoes.csv \
       --abl margem=ablacao_abl_margem_predicoes.csv anel=ablacao_abl_anel_predicoes.csv interior=ablacao_abl_interior_predicoes.csv \
       --saida painel_weekly [--boot 2000]
"""
import argparse, os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator
from scipy.stats import norm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figuras as fg
from figuras import AZ, VM, RX, CZ, COR, MK, boot_auc, dif_pareada, wilson, fmt
from tau_fanatics import ajustar, LIM9

ap = argparse.ArgumentParser()
ap.add_argument("--manifesto", required=True); ap.add_argument("--pred", required=True)
ap.add_argument("--abl", nargs="+", required=True); ap.add_argument("--saida", default="painel_weekly")
ap.add_argument("--boot", type=int, default=2000)
a = ap.parse_args(); os.makedirs(a.saida, exist_ok=True)
B, S = a.boot, 7

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "xtick.labelsize": 8.5,
                     "ytick.labelsize": 8.5, "legend.fontsize": 8.5, "axes.linewidth": 0.8, "savefig.dpi": 300})
V = FuncFormatter(fg.virgula)

m = pd.read_csv(a.manifesto); P = pd.read_csv(a.pred)
Pw = P[P.tipo == "weekly"].reset_index(drop=True); Pf = P[P.tipo == "fixed"].reset_index(drop=True)
abl = {kv.split("=")[0]: pd.read_csv(kv.split("=", 1)[1]) for kv in a.abl}
aw = {k: v[v.tipo == "weekly"].reset_index(drop=True) for k, v in abl.items()}

fig = plt.figure(figsize=(12.8, 5.0), layout="constrained")
fig.get_layout_engine().set(w_pad=0.06, h_pad=0.06, wspace=0.06, hspace=0.08)
gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.12])
ax = {k: fig.add_subplot(gs[i, j]) for k, (i, j) in zip("abcdef", [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)])}


def letra(x, t, titulo):
    x.set_title(titulo, loc="left", fontsize=10, pad=4)
    x.text(-0.02, 1.0, t, transform=x.transAxes, fontsize=12, fontweight="bold", va="bottom", ha="right")


def forest(x, linhas, ref, xlim, xlabel):
    n = len(linhas)
    for i, (rot, (pt, lo, hi), cor, mk) in enumerate(linhas):
        y = n - 1 - i
        x.plot([lo, hi], [y, y], color=cor, lw=1.8, solid_capstyle="round"); x.plot(pt, y, mk, color=cor, ms=5.5)
        x.text(hi + 0.008 * (xlim[1] - xlim[0]) / 0.34, y, fmt(pt), va="center", fontsize=8, color="#222")
    x.set_yticks(range(n)); x.set_yticklabels([l[0] for l in linhas][::-1])
    x.axvline(ref, color=CZ, ls="--", lw=0.9); x.set_xlim(*xlim); x.set_ylim(-0.6, n - 0.4)
    x.set_xlabel(xlabel); x.grid(axis="y", visible=False); x.xaxis.set_major_formatter(V)
    x.tick_params(axis="y", length=0)


# a) rho_F por nota
w = m[m.tipo == "weekly"]
x = ax["a"]
for g in (10, 9, 8):
    r = np.sort(w[w.nota == g].rho_F.values); y = np.arange(1, len(r) + 1) / len(r)
    x.step(r, y, where="post", color=COR[g], lw=1.6, label=f"nota {g}")
    q = np.linspace(0, len(r) - 1, 8).astype(int); x.plot(r[q], y[q], MK[g], color=COR[g], ms=4)
x.axvline(0.55, color=CZ, ls=":", lw=1); x.text(0.552, 0.04, "0,55*", fontsize=8, color=CZ)
x.set_xlim(0.5, 0.68); x.set_ylim(0, 1.01); x.xaxis.set_major_locator(MultipleLocator(0.04))
x.set_xlabel(r"$\rho_F$ (maior = pior centralização)"); x.set_ylabel("fração acumulada de lotes")
x.legend(frameon=False, loc="lower right", handlelength=1.8)
x.xaxis.set_major_formatter(V); x.yaxis.set_major_formatter(V)
letra(x, "a", r"Centralização por nota")

# b) ajuste de tau
d = m[(m.tipo == "weekly") & m.nota.isin([10, 9])].copy()
tau, eps, rr = ajustar(d, 0.005)
d["bin"] = pd.qcut(d.rho_F, 8, duplicates="drop")
gq = d.groupby("bin", observed=True).agg(rho=("rho_F", "median"), k=("nota", lambda s: (s == 10).sum()), n=("nota", "size"))
lo, hi = map(np.array, zip(*[wilson(k, n) for k, n in zip(gq.k, gq.n)]))
s = max(float(d.sig_F.median()), 0.005); xs = np.linspace(0.50, 0.66, 400)
qm = (1 - eps) * rr * np.clip(norm.cdf((tau - xs) / s) / np.clip(norm.cdf((LIM9 - xs) / s), 1e-12, None), 0, 1) + eps * rr
x = ax["b"]; p = gq.k / gq.n
x.plot(xs, qm, color=AZ, lw=1.8, label=rf"modelo, $\hat\tau$ = {fmt(tau)}")
x.errorbar(gq.rho, p, yerr=[p - lo, hi - p], fmt="s", color=VM, ms=4, capsize=2, lw=1, label="observado (8 quantis)")
x.axvline(0.55, color=CZ, ls=":", lw=1)
x.set_xlim(0.50, 0.66); x.set_ylim(0, 1); x.xaxis.set_major_locator(MultipleLocator(0.04))
x.set_xlabel(r"$\rho_F$"); x.set_ylabel(r"$P(10 \mid \rho_F,\ \mathrm{nota} \geq 9)$")
x.legend(frameon=False, loc="upper right"); x.xaxis.set_major_formatter(V); x.yaxis.set_major_formatter(V)
letra(x, "b", "Limiar de centralização da nota 10")

# c) escada de AUC
lin = [("B0 geometria ($-\\rho_F$)", boot_auc(Pw, "B0", B, S)[None], CZ, "D"),
       ("B1 logística geométrica", boot_auc(Pw, "B1", B, S)[None], CZ, "D"),
       ("CNN carta inteira", boot_auc(Pw, "B2", B, S)[None], AZ, "o"),
       ("CNN margem", boot_auc(aw["margem"], "B2", B, S)[None], VM, "s"),
       ("CNN anel 8 mm", boot_auc(aw["anel"], "B2", B, S)[None], VM, "s"),
       ("CNN interior", boot_auc(aw["interior"], "B2", B, S)[None], RX, "^")]
XL = (0.48, 0.82)
forest(ax["c"], lin, 0.5, XL, "AUC de 10 contra {9, 8}")
letra(ax["c"], "c", "Discriminação por entrada (validação cruzada)")

# d) AUC por par
pares = [(10, 9), (10, 8), (9, 8)]
tp = [("B0", boot_auc(Pw, "B0", B, S, pares), CZ, "D"), ("CNN inteira", boot_auc(Pw, "B2", B, S, pares), AZ, "o"),
      ("CNN anel", boot_auc(aw["anel"], "B2", B, S, pares), VM, "s"), ("CNN interior", boot_auc(aw["interior"], "B2", B, S, pares), RX, "^")]
x = ax["d"]; off = np.linspace(-0.24, 0.24, len(tp))
for j, (nome, dd, cor, mk) in enumerate(tp):
    for i, pr in enumerate(pares):
        pt, l, h = dd[pr]; xx = i + off[j]
        x.plot([xx, xx], [l, h], color=cor, lw=1.6); x.plot(xx, pt, mk, color=cor, ms=5, label=nome if i == 0 else None)
x.axhline(0.5, color=CZ, ls="--", lw=0.9)
x.set_xticks(range(3)); x.set_xticklabels([f"{p} contra {q}" for p, q in pares])
x.set_ylabel("AUC (IC 95%)"); x.set_ylim(0.45, 0.92); x.set_xlim(-0.5, 2.5); x.grid(axis="x", visible=False)
x.yaxis.set_major_formatter(V); x.tick_params(axis="x", length=0)
x.legend(frameon=False, ncol=4, loc="upper center", columnspacing=0.8, handletextpad=0.2, handlelength=1.0,
         bbox_to_anchor=(0.5, 1.0))
letra(x, "d", "Discriminação por par de notas")

# e) diferencas pareadas
J = Pw[["lote", "chave", "nota", "B0", "B2"]].rename(columns={"B2": "inteira"})
for k in ("margem", "anel", "interior"):
    J = J.merge(aw[k][["lote", "B2"]].rename(columns={"B2": k}), on="lote")
dl = [("inteira − B0", dif_pareada(J, "inteira", "B0", B, S), AZ, "o"),
      ("anel − B0", dif_pareada(J, "anel", "B0", B, S), VM, "o"),
      ("margem − B0", dif_pareada(J, "margem", "B0", B, S), VM, "o"),
      ("anel − inteira", dif_pareada(J, "anel", "inteira", B, S), VM, "s"),
      ("anel − margem", dif_pareada(J, "anel", "margem", B, S), VM, "s"),
      ("interior − anel", dif_pareada(J, "interior", "anel", B, S), RX, "s")]
forest(ax["e"], dl, 0.0, (-0.17, 0.17), "diferença pareada de AUC")
letra(ax["e"], "e", "Diferenças pareadas entre entradas")

# f) teste de atalho
fl = [("B0, weekly", boot_auc(Pw, "B0", B, S)[None], CZ, "D"), ("B0, fixed", boot_auc(Pf, "B0", B, S)[None], CZ, "d"),
      ("CNN inteira, weekly", boot_auc(Pw, "B2", B, S)[None], AZ, "o"),
      ("CNN inteira, fixed", boot_auc(Pf, "B2", B, S)[None], AZ, "s")]
forest(ax["f"], fl, 0.5, XL, "AUC de 10 contra {9, 8}")
letra(ax["f"], "f", "Teste de atalho: weekly × fixed")

for e in ("png", "svg", "pdf"):
    fig.savefig(os.path.join(a.saida, f"painel_weekly.{e}"))
plt.close(fig)
lin_out = [(n, *v) for n, v, _, _ in lin] + [(n, *v) for n, v, _, _ in dl] + [(n, *v) for n, v, _, _ in fl]
pd.DataFrame(lin_out, columns=["entrada", "pt", "ic_lo", "ic_hi"]).round(3).to_csv(os.path.join(a.saida, "numeros_painel.csv"), index=False)
print(f"tau={tau:.3f}; salvo em {a.saida}/painel_weekly.png (3840 x 1500 px)")
