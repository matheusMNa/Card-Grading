"""Comparacoes pareadas entre todos os bracos, com IC por bootstrap sobre cartas (chave), um unico B e as MESMAS
reamostragens para todos os bracos (por isso a diferenca entre dois bracos e pareada de verdade).

Uso (LOCAL, ambiente pokemon_tcg; so CPU):
  python3 comparacoes_pareadas.py --pred rede2_fanatics_predicoes.csv \
      --abl margem=ablacao_abl_margem_predicoes.csv anel=ablacao_abl_anel_predicoes.csv interior=ablacao_abl_interior_predicoes.csv \
      --saida ../docs/figuras --boot 2000

Metricas: AUC de 10 contra {9, 8}, AUC de 9 contra 8 (a nota 9 deve pontuar acima da 8) e top1 por trio (acaso 1/3),
em weekly (conjunto == treino, 254 trios). Em fixed (conjunto == atalho) so a AUC de 10 contra o resto, sem trios.
Contrastes pre-especificados: a lista CONTRASTES abaixo, fixada antes de olhar os resultados; o IC de 95% NAO tem
correcao para multiplicidade, e a coluna ic_bonf traz o IC com nivel 1 - 0,05/K para quem quiser ser conservador.
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

# (A, B): diferenca A menos B. Fixados antes dos numeros (K = len).
CONTRASTES = [
    ("B1", "B0"), ("B2", "B0"), ("B2", "B1"), ("B2c", "B2"),
    ("B2_margem", "B2"), ("B2_anel", "B2"), ("B2_interior", "B2"),
    ("B2_anel", "B2_margem"), ("B2_interior", "B2_anel"),
    ("B2_anel", "B0"), ("B2_margem", "B0"),
]


def auc(s, y):
    r = rankdata(s)
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def auc_par(s_alto, s_baixo):
    """P(s_alto > s_baixo) + 0,5 P(=): a nota maior deve pontuar acima."""
    x = np.concatenate([s_alto, s_baixo])
    r = rankdata(x)
    n1, n0 = len(s_alto), len(s_baixo)
    return (r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def carregar(pred, abl):
    d = pd.read_csv(pred)
    for nome, caminho in abl.items():
        a = pd.read_csv(caminho)[["lote", "B2"]].rename(columns={"B2": f"B2_{nome}"})
        d = d.merge(a, on="lote", how="left")
        assert d[f"B2_{nome}"].notna().all(), f"predicoes de {nome} nao cobrem todos os lotes"
    d["nota"] = d["nota"].astype(int)
    return d


def indices_trios(w):
    """Matriz (n_cartas, 3) com a posicao dos lotes de nota 10, 9 e 8 de cada carta em w (weekly)."""
    w = w.reset_index(drop=True)
    cartas = sorted(w.chave.unique())
    idx = np.empty((len(cartas), 3), dtype=int)
    for i, c in enumerate(cartas):
        g = w[w.chave == c]
        assert len(g) == 3 and set(g.nota) == {10, 9, 8}, f"trio incompleto: {c}"
        for j, n in enumerate((10, 9, 8)):
            idx[i, j] = g.index[g.nota == n][0]
    return w, idx


def metricas_weekly(w, idx3, cartas_sel, arms):
    ix = idx3[cartas_sel]                     # (n, 3)
    lotes = ix.ravel()
    y = (w.nota.values[lotes] == 10).astype(int)
    out = {}
    for a in arms:
        s = w[a].values
        s10, s9, s8 = s[ix[:, 0]], s[ix[:, 1]], s[ix[:, 2]]
        out[a] = dict(auc10=auc(s[lotes], y), auc98=auc_par(s9, s8), top1=float(np.mean((s10 > s9) & (s10 > s8))))
    return out


def metricas_fixed(f, grupos, cartas_sel, arms):
    ix = np.concatenate([grupos[c] for c in cartas_sel])
    y = (f.nota.values[ix] == 10).astype(int)
    if y.sum() == 0 or y.sum() == len(y):
        return None
    return {a: dict(auc10=auc(f[a].values[ix], y)) for a in arms}


def ic(x, nivel=0.95):
    a = (1 - nivel) / 2
    return np.percentile(x, [100 * a, 100 * (1 - a)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--abl", nargs="*", default=[], help="nome=arquivo.csv (B2 com mascara)")
    ap.add_argument("--saida", default=".")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--semente", type=int, default=20261130)
    a = ap.parse_args()
    abl = dict(x.split("=", 1) for x in a.abl)
    d = carregar(a.pred, abl)
    arms = [c for c in ["B0", "B1", "B2", "B2c"] + [f"B2_{n}" for n in abl] if c in d.columns]
    contr = [(x, y) for x, y in CONTRASTES if x in arms and y in arms]
    K = len(contr)

    w = d[d.conjunto == "treino"]
    f = d[d.conjunto == "atalho"].reset_index(drop=True)
    w, idx3 = indices_trios(w)
    gf = {c: np.where(f.chave.values == c)[0] for c in f.chave.unique()}
    cart_f = np.array(sorted(gf))
    print(f"weekly: {len(w)} lotes, {len(idx3)} cartas | fixed: {len(f)} lotes, {len(cart_f)} cartas | bracos: {arms} | K = {K} contrastes")

    pt_w = metricas_weekly(w, idx3, np.arange(len(idx3)), arms)
    pt_f = metricas_fixed(f, gf, cart_f, arms)

    rng = np.random.default_rng(a.semente)
    boot_w = {m: {x: [] for x in arms} for m in ("auc10", "auc98", "top1")}
    boot_f = {x: [] for x in arms}
    for _ in range(a.boot):
        sel = rng.integers(0, len(idx3), len(idx3))
        m = metricas_weekly(w, idx3, sel, arms)
        for x in arms:
            for k in boot_w:
                boot_w[k][x].append(m[x][k])
        sel_f = cart_f[rng.integers(0, len(cart_f), len(cart_f))]
        mf = metricas_fixed(f, gf, sel_f, arms)
        if mf:
            for x in arms:
                boot_f[x].append(mf[x]["auc10"])

    linhas = []
    for x in arms:
        for k, rot in (("auc10", "AUC 10 contra {9,8}"), ("auc98", "AUC 9 contra 8"), ("top1", "top1 por trio")):
            lo, hi = ic(boot_w[k][x])
            linhas.append(dict(tipo="braco", conjunto="weekly", metrica=rot, a=x, b="", pt=pt_w[x][k], lo=lo, hi=hi))
        lo, hi = ic(boot_f[x])
        linhas.append(dict(tipo="braco", conjunto="fixed", metrica="AUC 10 contra {9,8}", a=x, b="", pt=pt_f[x]["auc10"], lo=lo, hi=hi))
    for (x, y) in contr:
        for k, rot in (("auc10", "AUC 10 contra {9,8}"), ("auc98", "AUC 9 contra 8"), ("top1", "top1 por trio")):
            dif = np.array(boot_w[k][x]) - np.array(boot_w[k][y])
            lo, hi = ic(dif)
            lb, hb = ic(dif, 1 - 0.05 / K)
            linhas.append(dict(tipo="dif", conjunto="weekly", metrica=rot, a=x, b=y, pt=pt_w[x][k] - pt_w[y][k], lo=lo, hi=hi, lo_bonf=lb, hi_bonf=hb))
        n = min(len(boot_f[x]), len(boot_f[y]))
        dif = np.array(boot_f[x][:n]) - np.array(boot_f[y][:n])
        lo, hi = ic(dif)
        linhas.append(dict(tipo="dif", conjunto="fixed", metrica="AUC 10 contra {9,8}", a=x, b=y, pt=pt_f[x]["auc10"] - pt_f[y]["auc10"], lo=lo, hi=hi))
    T = pd.DataFrame(linhas)
    dif_ = T.tipo == "dif"
    T["exclui_0"] = np.where(dif_, (T.lo > 0) | (T.hi < 0), np.nan)
    T["exclui_0_bonf"] = np.where(dif_ & T.lo_bonf.notna(), (T.lo_bonf > 0) | (T.hi_bonf < 0), np.nan)
    acaso = np.where(T.metrica == "top1 por trio", 1 / 3, 0.5)
    T["acima_do_acaso"] = np.where(~dif_, T.lo > acaso, np.nan)       # IC dos bracos contra 0,5 (AUC) ou 1/3 (top1)
    T.insert(0, "B", a.boot)
    os.makedirs(a.saida, exist_ok=True)
    T.round(4).to_csv(os.path.join(a.saida, "comparacoes_pareadas.csv"), index=False)

    # tabela LaTeX: diferencas pareadas de AUC (10 contra {9,8}) em weekly e fixed
    nome = {"B0": "B0", "B1": "B1", "B2": "B2 (inteira)", "B2c": "B2c", "B2_margem": "B2 \\texttt{margem}",
            "B2_anel": "B2 \\texttt{anel}", "B2_interior": "B2 \\texttt{interior}"}
    linhas_tex = []
    for (x, y) in contr:
        w10 = T[(T.tipo == "dif") & (T.a == x) & (T.b == y) & (T.conjunto == "weekly") & (T.metrica == "AUC 10 contra {9,8}")].iloc[0]
        w98 = T[(T.tipo == "dif") & (T.a == x) & (T.b == y) & (T.conjunto == "weekly") & (T.metrica == "AUC 9 contra 8")].iloc[0]
        fx = T[(T.tipo == "dif") & (T.a == x) & (T.b == y) & (T.conjunto == "fixed")].iloc[0]
        def cel(r):
            s = f"${r.pt:+.3f}$ [${r.lo:+.3f}$; ${r.hi:+.3f}$]".replace(".", "{,}")
            return s + ("*" if r.exclui_0 == 1 else "")
        linhas_tex.append(f"{nome[x]} $-$ {nome[y]} & {cel(w10)} & {cel(w98)} & {cel(fx)} \\\\")
    tex = ("\\begin{table}[ht]\n\\centering\n\\footnotesize\n"
           f"\\caption{{Diferenças pareadas de AUC entre arranjos (IC de $95\\%$, \\textit{{bootstrap}} por carta, ${a.boot}$ reamostragens, as mesmas para todos). "
           f"Um asterisco marca IC que exclui $0$. Os {K} contrastes foram fixados antes dos resultados e o IC não tem correção para multiplicidade.}}\n"
           "\\label{tab:pareadas}\n\\resizebox{\\linewidth}{!}{%\n\\begin{tabular}{lccc}\n\\hline\n"
           "Contraste & 10 contra \\{9, 8\\} & 9 contra 8 & \\textit{fixed}, 10 contra \\{9, 8\\} \\\\\n\\hline\n"
           + "\n".join(linhas_tex) + "\n\\hline\n\\end{tabular}}\n\\end{table}\n")
    open(os.path.join(a.saida, "tabela_comparacoes.tex"), "w", encoding="utf-8").write(tex)

    pd.set_option("display.width", 200)
    print(T[(T.tipo == "braco")].round(3).to_string(index=False))
    print()
    print(T[(T.tipo == "dif")].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
