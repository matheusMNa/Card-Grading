"""Figuras e tabelas do relatorio (so CPU). Paleta Okabe-Ito validada para daltonismo
(azul #0072B2, vermelhao #D55E00, roxo #CC79A7; validate_palette.js, pares adjacentes e todos os pares),
com marcadores e rotulos diretos como codificacao redundante.

Uso: python figuras.py --manifesto manifesto.csv --pred rede2_fanatics_predicoes.csv \
       --abl margem=ablacao_abl_margem_predicoes.csv anel=... interior=... --saida ../docs/figuras [--boot 1000]
Unidade de reamostragem: a 'chave' da carta (nao a coluna 'carta', que e so o nome do Pokemon).
"""
import argparse, os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import rankdata, norm
from matplotlib.ticker import FuncFormatter, ScalarFormatter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tau_fanatics import ajustar, LIM9

AZ, VM, RX, CZ = "#0072B2", "#D55E00", "#CC79A7", "#555555"
COR = {10: AZ, 9: VM, 8: RX}
MK = {10: "o", 9: "s", 8: "^"}
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#444", "axes.labelcolor": "#222", "xtick.color": "#333",
                     "ytick.color": "#333", "figure.dpi": 120, "savefig.dpi": 300,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True})


def auc(s, y):
    y = np.asarray(y); r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def auc_par(d, col, hi, lo):
    x = d[d.nota.isin([hi, lo])]
    return auc(x[col].values, (x.nota == hi).astype(int).values)


def idx_por_chave(d):
    g = d.reset_index(drop=True).groupby("chave").indices
    return list(g.values())


def reamostrar(grupos, rng):
    sel = rng.integers(0, len(grupos), len(grupos))
    return np.concatenate([grupos[i] for i in sel])


def boot_auc(d, col, B, rng, pares=(None,)):
    """AUC pontual e IC por bootstrap por carta; reutiliza as mesmas reamostragens (pareamento) via semente."""
    d = d.reset_index(drop=True); grupos = idx_por_chave(d)
    out = {}
    for par in pares:
        f = (lambda x: auc(x[col].values, (x.nota == 10).astype(int).values)) if par is None else \
            (lambda x, p=par: auc_par(x, col, *p))
        pt = f(d)
        r = np.random.default_rng(rng)
        bs = [f(d.iloc[reamostrar(grupos, r)]) for _ in range(B)]
        out[par] = (pt, *np.percentile(bs, [2.5, 97.5]))
    return out


def dif_pareada(d, col_a, col_b, B, seed):
    """AUC(10 contra o resto) de a menos o de b, bootstrap por carta, mesmas reamostragens."""
    d = d.reset_index(drop=True); grupos = idx_por_chave(d); y = (d.nota == 10).astype(int).values
    f = lambda ix: auc(d[col_a].values[ix], y[ix]) - auc(d[col_b].values[ix], y[ix])
    pt = f(np.arange(len(d))); r = np.random.default_rng(seed)
    bs = [f(reamostrar(grupos, r)) for _ in range(B)]
    return (pt, *np.percentile(bs, [2.5, 97.5]))


def wilson(k, n, z=1.96):
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def virgula(x, pos=None):
    return f"{x:g}".replace(".", ",").replace("-", "\u2212")


def fmt(v):
    return f"{v:.3f}".replace(".", ",").replace("-", "\u2212")


LETRA = {"fig1_rho_por_nota": "a", "fig2_ajuste_tau": "b", "fig3_escada_auc": "c", "fig4_auc_por_par": "d", "fig5_diferencas_pareadas": "e", "fig6_teste_de_atalho": "f"}


def salvar(fig, saida, nome):
    # virgula decimal so nos eixos numericos (ScalarFormatter); rotulos de categoria (FixedFormatter) ficam como estao
    for ax in fig.axes:
        for eixo in (ax.xaxis, ax.yaxis):
            if isinstance(eixo.get_major_formatter(), ScalarFormatter):
                eixo.set_major_formatter(FuncFormatter(virgula))
    for ext in ("png", "svg"):
        fig.tight_layout(pad=0.6, rect=(0.035, 0, 1, 0.95))
        if ext == "png": fig.text(0.008, 0.985, LETRA.get(nome, ""), fontsize=20, fontweight="bold", va="top")
        fig.savefig(os.path.join(saida, f"{nome}.{ext}"), dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- figuras
def fig_rho_por_nota(m, saida):
    w = m[m.tipo == "weekly"]
    fig, ax = plt.subplots(figsize=(6.4, 3.75))
    for g in (10, 9, 8):
        x = np.sort(w[w.nota == g].rho_F.values); y = np.arange(1, len(x) + 1) / len(x)
        ax.step(x, y, where="post", color=COR[g], lw=1.8, label=f"nota {g}")
        q = np.linspace(0, len(x) - 1, 8).astype(int)
        ax.plot(x[q], y[q], MK[g], color=COR[g], ms=5, ls="none")
    ax.axvline(0.55, color=CZ, ls=":", lw=1.2)
    ax.text(0.5515, 0.06, "0,55 (PSA 10,\nconferir na fonte)", fontsize=10, color=CZ, va="bottom")
    ax.set_xlim(0.5, 0.68); ax.set_ylim(0, 1.01)
    ax.set_xlabel(r"centralização na frente, $\rho_F$ (maior = pior)"); ax.set_ylabel("fração acumulada de lotes")
    ax.legend(frameon=False, loc="lower right", handlelength=2.4)
    salvar(fig, saida, "fig1_rho_por_nota")


def fig_ajuste_tau(m, saida):
    d = m[(m.tipo == "weekly") & m.nota.isin([10, 9])].copy()
    tau, eps, r = ajustar(d, 0.005)
    d["bin"] = pd.qcut(d.rho_F, 8, duplicates="drop")
    g = d.groupby("bin", observed=True).agg(rho=("rho_F", "median"), k=("nota", lambda s: (s == 10).sum()), n=("nota", "size"))
    lo, hi = zip(*[wilson(k, n) for k, n in zip(g.k, g.n)])
    s = max(float(d.sig_F.median()), 0.005)
    xs = np.linspace(0.50, 0.66, 400)
    q = (1 - eps) * r * np.clip(norm.cdf((tau - xs) / s) / np.clip(norm.cdf((LIM9 - xs) / s), 1e-12, None), 0, 1) + eps * r
    fig, ax = plt.subplots(figsize=(6.4, 3.75))
    ax.plot(xs, q, color=AZ, lw=2, label=fr"modelo ($\hat\tau$ = {fmt(tau)})")
    ax.errorbar(g.rho, g.k / g.n, yerr=[g.k / g.n - np.array(lo), np.array(hi) - g.k / g.n], fmt="s", color=VM,
                ms=5, capsize=2, lw=1, label="proporção observada de 10 (8 quantis)")
    ax.axvline(0.55, color=CZ, ls=":", lw=1.2); ax.axhline(0.5, color="#bbb", lw=0.8)
    ax.set_xlim(0.50, 0.66); ax.set_ylim(0, 1)
    ax.set_xlabel(r"$\rho_F$"); ax.set_ylabel(r"$P(\mathrm{nota}=10\mid \rho_F,\ \mathrm{nota}\in\{10,9\})$")
    ax.legend(frameon=False, loc="upper right", fontsize=10)
    salvar(fig, saida, "fig2_ajuste_tau")
    return tau, eps, r


def forest(ax, linhas, ref=None, xlabel=""):
    """linhas: lista de (rotulo, pt, lo, hi, cor, marcador) de cima para baixo."""
    for i, (rot, pt, lo, hi, cor, mk) in enumerate(linhas):
        y = len(linhas) - 1 - i
        ax.plot([lo, hi], [y, y], color=cor, lw=2); ax.plot(pt, y, mk, color=cor, ms=7)
        ax.text(hi + 0.006, y, fmt(pt), va="center", fontsize=10, color="#222", bbox=dict(fc="white", ec="none", pad=0.8))
    ax.set_yticks(range(len(linhas))); ax.set_yticklabels([l[0] for l in linhas][::-1])
    if ref is not None:
        ax.axvline(ref, color=CZ, ls="--", lw=1)
    ax.set_xlabel(xlabel); ax.grid(axis="y", visible=False)


def fig_escada_auc(tab, saida):
    linhas = []
    estilo = {"B0 (geometria, $-\\rho_F$)": (CZ, "D"), "B1 (logística)": (CZ, "D"),
              "B2 carta inteira": (AZ, "o"), "B2c carta inteira": (AZ, "o"),
              "B2 `margem`": (VM, "s"), "B2 `anel`": (VM, "s"), "B2 `interior`": (RX, "^")}
    for rot, (pt, lo, hi) in tab.items():
        c, mk = estilo[rot]; linhas.append((rot.replace("`", ""), pt, lo, hi, c, mk))
    fig, ax = plt.subplots(figsize=(6.4, 3.75))
    forest(ax, linhas, ref=0.5, xlabel="AUC de 10 contra {9, 8} (IC 95%)")
    ax.set_xlim(0.48, 0.82)
    salvar(fig, saida, "fig3_escada_auc")


def fig_pares(tab_pares, saida):
    entradas = list(tab_pares.keys()); pares = [(10, 9), (10, 8), (9, 8)]
    fig, ax = plt.subplots(figsize=(6.4, 3.75))
    off = np.linspace(-0.22, 0.22, len(entradas)); cores = [CZ, AZ, VM, RX]; mks = ["D", "o", "s", "^"]
    for j, e in enumerate(entradas):
        for i, p in enumerate(pares):
            pt, lo, hi = tab_pares[e][p]; x = i + off[j]
            ax.plot([x, x], [lo, hi], color=cores[j], lw=2)
            ax.plot(x, pt, mks[j], color=cores[j], ms=6.5, label=e if i == 0 else None)
    ax.axhline(0.5, color=CZ, ls="--", lw=1)
    ax.set_xticks(range(3)); ax.set_xticklabels([f"{a} contra {b}" for a, b in pares])
    ax.set_ylabel("AUC (IC 95%)"); ax.set_ylim(0.45, 0.85); ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, ncol=4, fontsize=10, loc="lower center", bbox_to_anchor=(0.5, 1.0), columnspacing=1.0, handletextpad=0.3)
    salvar(fig, saida, "fig4_auc_por_par")


def fig_dif_pareadas(difs, saida):
    cores = {"inteira": AZ, "anel": VM, "margem": VM, "interior": RX}
    linhas = []
    for rot, (pt, lo, hi) in difs.items():
        c = AZ if "inteira" in rot and "menos B0" in rot else (RX if "interior" in rot else VM)
        linhas.append((rot, pt, lo, hi, c, "o" if "B0" in rot else "s"))
    fig, ax = plt.subplots(figsize=(6.4, 3.75))
    forest(ax, linhas, ref=0.0, xlabel="diferença pareada de AUC (IC 95%)")
    ax.set_xlim(-0.24, 0.20)
    salvar(fig, saida, "fig5_diferencas_pareadas")


def fig_atalho(tab_fx, saida):
    fig, ax = plt.subplots(figsize=(6.4, 3.75))
    linhas = []
    for rot, (pt, lo, hi, cor, mk) in tab_fx.items():
        linhas.append((rot, pt, lo, hi, cor, mk))
    forest(ax, linhas, ref=0.5, xlabel="AUC de 10 contra {9, 8}")
    ax.set_xlim(0.48, 0.85)
    salvar(fig, saida, "fig6_teste_de_atalho")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifesto", required=True); ap.add_argument("--pred", required=True)
    ap.add_argument("--abl", nargs="+", required=True, help="nome=arquivo.csv (margem, anel, interior)")
    ap.add_argument("--saida", required=True); ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args(); os.makedirs(a.saida, exist_ok=True)
    m = pd.read_csv(a.manifesto); P = pd.read_csv(a.pred)
    Pw = P[P.tipo == "weekly"].reset_index(drop=True); Pf = P[P.tipo == "fixed"].reset_index(drop=True)
    abl = {kv.split("=")[0]: pd.read_csv(kv.split("=", 1)[1]) for kv in a.abl}
    abl_w = {k: v[v.tipo == "weekly"].reset_index(drop=True) for k, v in abl.items()}
    B, S = a.boot, 7

    fig_rho_por_nota(m, a.saida); tau, eps, r = fig_ajuste_tau(m, a.saida)

    tab = {}
    tab["B0 (geometria, $-\\rho_F$)"] = boot_auc(Pw, "B0", B, S)[None]
    tab["B1 (logística)"] = boot_auc(Pw, "B1", B, S)[None]
    tab["B2 carta inteira"] = boot_auc(Pw, "B2", B, S)[None]
    tab["B2c carta inteira"] = boot_auc(Pw, "B2c", B, S)[None]
    for k in ("margem", "anel", "interior"):
        tab[f"B2 `{k}`"] = boot_auc(abl_w[k], "B2", B, S)[None]
    fig_escada_auc(tab, a.saida)

    pares = [(10, 9), (10, 8), (9, 8)]
    tp = {"B0 (geometria)": boot_auc(Pw, "B0", B, S, pares), "B2 inteira": boot_auc(Pw, "B2", B, S, pares),
          "B2 anel": boot_auc(abl_w["anel"], "B2", B, S, pares), "B2 interior": boot_auc(abl_w["interior"], "B2", B, S, pares)}
    fig_pares(tp, a.saida)

    # diferencas pareadas: junta as colunas pelo id do lote
    J = Pw[["lote", "chave", "nota", "B0", "B2"]].rename(columns={"B2": "inteira"})
    for k in ("margem", "anel", "interior"):
        J = J.merge(abl_w[k][["lote", "B2"]].rename(columns={"B2": k}), on="lote")
    difs = {
        "inteira menos B0": dif_pareada(J, "inteira", "B0", B, S),
        "anel menos B0": dif_pareada(J, "anel", "B0", B, S),
        "margem menos B0": dif_pareada(J, "margem", "B0", B, S),
        "margem menos inteira": dif_pareada(J, "margem", "inteira", B, S),
        "anel menos inteira": dif_pareada(J, "anel", "inteira", B, S),
        "anel menos margem": dif_pareada(J, "anel", "margem", B, S),
        "interior menos anel": dif_pareada(J, "interior", "anel", B, S),
    }
    fig_dif_pareadas(difs, a.saida)

    fx = {}
    for nome, col, dw, df, cor, mk in (("B0", "B0", Pw, Pf, CZ, "D"), ("B2 inteira", "B2", Pw, Pf, AZ, "o")):
        fx[f"{nome}, weekly (254 cartas)"] = (*boot_auc(dw, col, B, S)[None], cor, mk)
        fx[f"{nome}, fixed (114 cartas)"] = (*boot_auc(df, col, B, S)[None], cor, "s" if mk == "o" else "D")
    fig_atalho(fx, a.saida)

    # tabela numerica de tudo o que entra nas figuras
    lin = []
    for k, (pt, lo, hi) in tab.items(): lin.append(("AUC 10 contra {9,8}", k, pt, lo, hi))
    for e, dd in tp.items():
        for p, (pt, lo, hi) in dd.items(): lin.append((f"AUC {p[0]} contra {p[1]}", e, pt, lo, hi))
    for k, (pt, lo, hi) in difs.items(): lin.append(("dif. pareada AUC 10 contra {9,8}", k, pt, lo, hi))
    for k, (pt, lo, hi, _, _) in fx.items(): lin.append(("teste de atalho", k, pt, lo, hi))
    pd.DataFrame(lin, columns=["medida", "entrada", "pt", "ic_lo", "ic_hi"]).round(3).to_csv(
        os.path.join(a.saida, "numeros_figuras.csv"), index=False)
    print(f"tau={tau:.3f} lapso={eps:.2f} r={r:.2f}")
    print(pd.read_csv(os.path.join(a.saida, "numeros_figuras.csv")).to_string())
