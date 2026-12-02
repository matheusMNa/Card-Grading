"""Analise de erros: casos concretos e testes das explicacoes propostas (so CPU).

Uso: python3 analise_erros.py --manifesto manifesto.csv --pred rede2_fanatics_predicoes.csv \
        --anel ablacao_abl_anel_predicoes.csv --saida ../docs [--boot 2000]

O que testa (explicacoes que o diario so levantou como hipotese):
  T1  A CNN usa informacao alem de rho_F? Em trios em que a geometria (B0) NAO coloca o lote 10 em primeiro, a CNN
      ainda acerta mais que o acaso (1/3)? Se so usasse centralizacao, esperaria-se acaso ali.
  T2  A AUC da CNN dentro de faixas de rho_F (tercis fixos). Se a CNN so reproduzisse rho_F, a AUC condicional seria 0,5.
  T3  Os erros da geometria vem de bordas duvidosas (D21)? Fracao de trios com algum lote de borda fora de [2,3; 4,7] mm
      entre os trios em que B0 falha e entre os que acerta (Fisher, exploratorio).
  Casos: selecao fixada ANTES de olhar (nao ha escolha a dedo): os 5 trios em que o anel erra por maior margem, os 5 em que
  acerta por maior margem e 5 trios sorteados (semente fixa). Margem do trio = escore do lote 10 menos o maior dos outros dois.
Unidade de reamostragem: o trio (carta, chave) em T1 e T2; sem correcao para multiplicidade (3 testes, exploratorios).
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, rankdata

LIM = (2.3, 4.7)   # mm, D21 (faixa escolhida a posteriori)


def auc(s, y):
    r = rankdata(s)
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def virg(x, n=3):
    return f"{x:.{n}f}".replace(".", ",")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifesto", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--anel", required=True, help="predicoes da ablacao com mascara anel (coluna B2)")
    ap.add_argument("--saida", default=".")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--semente", type=int, default=20261130)
    a = ap.parse_args()

    m = pd.read_csv(a.manifesto)
    p = pd.read_csv(a.pred)
    an = pd.read_csv(a.anel)[["lote", "B2"]].rename(columns={"B2": "ANEL"})
    d = p.merge(an, on="lote").merge(m[["lote", "rho_F", "w_esq", "w_dir", "w_sup", "w_inf", "url"]], on="lote")
    d["nota"] = d.nota.astype(int)
    w = d[d.conjunto == "treino"].reset_index(drop=True)
    w["fora"] = ((w[["w_esq", "w_dir", "w_sup", "w_inf"]] < LIM[0]) | (w[["w_esq", "w_dir", "w_sup", "w_inf"]] > LIM[1])).any(axis=1)

    cartas = sorted(w.chave.unique())
    T = []
    for c in cartas:
        g = w[w.chave == c].set_index("nota")
        row = dict(chave=c, fora_trio=bool(g.fora.any()))
        for col in ("B0", "B2", "ANEL"):
            s = g[col]
            row[f"{col}_top1"] = bool(s[10] > s[9] and s[10] > s[8])
            row[f"{col}_margem"] = float(s[10] - max(s[9], s[8]))
        for n in (10, 9, 8):
            row[f"lote{n}"] = g.loc[n, "lote"]
            row[f"rho{n}"] = float(g.loc[n, "rho_F"])
        T.append(row)
    T = pd.DataFrame(T)
    n = len(T)
    rng = np.random.default_rng(a.semente)
    out = []
    P = lambda s="": out.append(s)

    # ---------------- T1 ----------------
    P("# Análise de erros (D29)\n")
    P(f"Dados: {n} trios `weekly` (762 lotes). Reamostragem por trio, {a.boot} repetições; sem correção para multiplicidade, três testes exploratórios.\n")
    P("## T1. A CNN acerta onde a geometria falha?\n")
    P("Se a CNN só reproduzisse a centralização, nos trios em que a geometria (B0) não põe o lote 10 em primeiro a CNN deveria ficar perto do acaso (1/3).\n")
    P("| Subconjunto | trios | B2 inteira: top1 | B2 `anel`: top1 |")
    P("|---|---|---|---|")
    res_t1 = {}
    for nome, mask in (("B0 acerta", T.B0_top1), ("B0 falha", ~T.B0_top1)):
        sub = T[mask]
        cel = []
        for col in ("B2", "ANEL"):
            x = sub[f"{col}_top1"].values.astype(float)
            bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(a.boot)]
            lo, hi = np.percentile(bs, [2.5, 97.5])
            cel.append(f"{virg(x.mean())} [{virg(lo)}; {virg(hi)}]")
            res_t1[(nome, col)] = (x.mean(), lo, hi, len(x))
        P(f"| {nome} | {len(sub)} | {cel[0]} | {cel[1]} |")
    P("\nAcaso = 0,333. `[E]` nos números; a leitura está abaixo.\n")

    # ---------------- T2 ----------------
    P("## T2. AUC da CNN dentro de faixas de $\\rho_F$\n")
    q = np.quantile(w.rho_F, [1 / 3, 2 / 3])
    w["faixa"] = np.digitize(w.rho_F.values, q)
    P(f"Tercis fixos de $\\rho_F$ em `weekly`: cortes em {virg(q[0])} e {virg(q[1])}. AUC de 10 contra {{9, 8}} dentro de cada faixa (IC por bootstrap de cartas, cortes fixos).\n")
    P("| Faixa de $\\rho_F$ | lotes (nota 10) | B0 | B2 inteira | B2 `anel` |")
    P("|---|---|---|---|---|")
    grupos = [np.where(w.chave.values == c)[0] for c in cartas]
    nomes_f = [f"até {virg(q[0])}", f"{virg(q[0])} a {virg(q[1])}", f"acima de {virg(q[1])}"]
    pts, bss = {}, {}
    for k in range(3):
        for col in ("B0", "B2", "ANEL"):
            ix = np.where(w.faixa.values == k)[0]
            y = (w.nota.values[ix] == 10).astype(int)
            pts[(k, col)] = auc(w[col].values[ix], y) if 0 < y.sum() < len(y) else np.nan
            bss[(k, col)] = []
    for _ in range(a.boot):
        sel = rng.integers(0, len(grupos), len(grupos))
        ix_all = np.concatenate([grupos[i] for i in sel])
        for k in range(3):
            ix = ix_all[w.faixa.values[ix_all] == k]
            y = (w.nota.values[ix] == 10).astype(int)
            if 0 < y.sum() < len(y):
                for col in ("B0", "B2", "ANEL"):
                    bss[(k, col)].append(auc(w[col].values[ix], y))
    for k in range(3):
        ix = np.where(w.faixa.values == k)[0]
        n10 = int((w.nota.values[ix] == 10).sum())
        cel = []
        for col in ("B0", "B2", "ANEL"):
            lo, hi = np.percentile(bss[(k, col)], [2.5, 97.5])
            cel.append(f"{virg(pts[(k, col)])} [{virg(lo)}; {virg(hi)}]")
        P(f"| {nomes_f[k]} | {len(ix)} ({n10}) | {cel[0]} | {cel[1]} | {cel[2]} |")
    P("\nDentro de uma faixa estreita de $\\rho_F$ a geometria já não separa (B0 tende a 0,5, por construção parcial). Se a CNN ficar acima de 0,5 ali, ela usa algo além de $\\rho_F$.\n")

    # ---------------- T3 ----------------
    P("## T3. Os erros da geometria vêm de bordas duvidosas?\n")
    tab = [[int(((~T.B0_top1) & T.fora_trio).sum()), int(((~T.B0_top1) & ~T.fora_trio).sum())],
           [int((T.B0_top1 & T.fora_trio).sum()), int((T.B0_top1 & ~T.fora_trio).sum())]]
    orr, pv = fisher_exact(tab)
    P("Trio com algum lote de borda fora de [2,3; 4,7] mm (D21, faixa escolhida a posteriori):\n")
    P("| | com borda duvidosa | sem |")
    P("|---|---|---|")
    P(f"| B0 falha | {tab[0][0]} | {tab[0][1]} |")
    P(f"| B0 acerta | {tab[1][0]} | {tab[1][1]} |")
    P(f"\nFisher exato, $p$ = {virg(pv, 3)} (razão de chances {virg(orr, 2)}); exploratório.\n")

    # ---------------- Casos ----------------
    P("## Casos concretos (seleção fixada antes de olhar)\n")
    P("Para cada trio: margem = escore do lote 10 menos o maior dos outros dois (positiva: o modelo acerta). `fora` = alguma borda fora de [2,3; 4,7] mm. $\\rho$ de cada lote em ordem 10, 9, 8.\n")
    sel_pior = T.sort_values("ANEL_margem").head(5).assign(grupo="anel erra por maior margem")
    sel_melhor = T.sort_values("ANEL_margem", ascending=False).head(5).assign(grupo="anel acerta por maior margem")
    sel_sort = T.sample(5, random_state=a.semente).assign(grupo="sorteio (semente fixa)")
    casos = pd.concat([sel_pior, sel_melhor, sel_sort])
    P("| Grupo | carta (chave) | $\\rho_F$ (10, 9, 8) | margem B0 | margem `anel` | margem B2 | fora | lotes (10, 9, 8) |")
    P("|---|---|---|---|---|---|---|---|")
    for _, r in casos.iterrows():
        P(f"| {r.grupo} | {r.chave.replace('|', ' / ')} | {virg(r.rho10)}; {virg(r.rho9)}; {virg(r.rho8)} | {virg(r.B0_margem)} | "
          f"{virg(r.ANEL_margem)} | {virg(r.B2_margem)} | {'sim' if r.fora_trio else 'não'} | {r.lote10}, {r.lote9}, {r.lote8} |")
    P("\nPara olhar as imagens: figuras de controle em `qa_fanatics/` (cluster) com o nome do lote, ou a página do lote pela coluna `url` do manifesto. As imagens de leilão são de terceiros; se entrarem no relatório, citar a fonte `[a verificar]`.\n")

    # ---------------- Leitura (regras, a revisar) ----------------
    P("## Leitura (rascunho por regra; revisar antes de usar)\n")
    f_ = res_t1[("B0 falha", "ANEL")]
    P(f"- T1: nos {f_[3]} trios em que a geometria falha, o `anel` acerta em {virg(f_[0])} [{virg(f_[1])}; {virg(f_[2])}]. "
      + ("O IC fica acima de 1/3: a CNN usa informação além da ordem de $\\rho_F$ `[P]`." if f_[1] > 1 / 3 else "O IC contém 1/3: não há evidência de que a CNN acerte onde a geometria falha; o ganho pode vir dos mesmos trios `[P]`."))
    lo_f = [np.percentile(bss[(k, 'ANEL')], 2.5) for k in range(3)]
    P("- T2: " + ("em todas as faixas de $\\rho_F$ a AUC do `anel` tem IC acima de 0,5, então a CNN separa dentro de faixas em que $\\rho_F$ é parecido `[P]`." if all(x > 0.5 for x in lo_f)
                else "em pelo menos uma faixa de $\\rho_F$ o IC da AUC do `anel` contém 0,5; a CNN não se mostra melhor que o acaso ali, o que é compatível com ela se apoiar em $\\rho_F$ nessa faixa `[P]`."))
    P("- T3: " + (f"entre os trios em que a geometria falha há mais bordas duvidosas do que entre os que acerta ($p$ = {virg(pv, 3)}, exploratório); parte do erro da geometria seria erro de medida (D21) `[P]`." if pv < 0.05 and tab[0][0] / max(1, sum(tab[0])) > tab[1][0] / max(1, sum(tab[1]))
                else f"não há diferença distinguível na fração de bordas duvidosas entre os trios em que a geometria falha e os que acerta ($p$ = {virg(pv, 3)}); a hipótese de que o erro de B0 seja só erro de medida da borda não se sustenta por este teste `[P]`."))
    P("- Limites: os casos mostram o que os modelos erram, não por quê; os outros defeitos do slab (quinas, superfície) não estão medidos, então o teste direto da hipótese do elo mais fraco para o 9 contra 8 continua fora do alcance dos dados.\n")

    os.makedirs(a.saida, exist_ok=True)
    open(os.path.join(a.saida, "analise_erros.md"), "w", encoding="utf-8").write("\n".join(out))
    casos.drop(columns=[]).to_csv(os.path.join(a.saida, "analise_erros_casos.csv"), index=False)
    print("\n".join(out))


if __name__ == "__main__":
    main()
