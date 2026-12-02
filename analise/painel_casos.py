"""Painel de exemplos reais do conjunto de treino: os trios de `analise_erros_casos.csv`, vistos como a rede os ve
(carta retificada a 10 px/mm, margem de 1,5 mm), em ordem de nota 10, 9, 8.

Rodar onde estiver o cartas.npz (CLUSTER, ou LOCAL se o arquivo estiver baixado). Usa so imagens REAIS do treino
(nada gerado por outro modelo). As imagens de leilao sao de terceiros: se entrarem no relatorio, citar a fonte.

Uso: python3 painel_casos.py cartas.npz analise_erros_casos.csv --saida paineis [--reduzir 4]
Saida: um PNG por grupo (anel erra / anel acerta / sorteio), 5 trios por figura, 3 colunas (notas 10, 9, 8).
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("cartas")
ap.add_argument("casos")
ap.add_argument("--saida", default="paineis")
ap.add_argument("--reduzir", type=int, default=4, help="fator de reducao inteiro das miniaturas")
ap.add_argument("--por-trio", action="store_true", help="tambem salva cada trio (10, 9, 8 da mesma carta) numa figura propria, sem texto lateral")
a = ap.parse_args()
os.makedirs(a.saida, exist_ok=True)

z = np.load(a.cartas, allow_pickle=True)
lotes = list(z["lote"])
pos = {l: i for i, l in enumerate(lotes)}
X = z["x"]
c = pd.read_csv(a.casos)
virg = lambda v, n=3: f"{v:.{n}f}".replace(".", ",")

for g, sub in c.groupby("grupo", sort=False):
    sub = sub.reset_index(drop=True)
    fig, axs = plt.subplots(len(sub), 3, figsize=(7.2, 2.6 * len(sub)))
    axs = np.atleast_2d(axs)
    for i, r in sub.iterrows():
        for j, n in enumerate((10, 9, 8)):
            ax = axs[i, j]
            im = X[pos[r[f"lote{n}"]]][:: a.reduzir, :: a.reduzir]
            ax.imshow(im[..., ::-1])          # BGR -> RGB
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_title(f"nota {n}, $\\rho_F$ = {virg(r[f'rho{n}'])}", fontsize=9)
        axs[i, 0].set_ylabel(r.chave.split("|")[0] + "\n" + r["lote10"], fontsize=9)
        axs[i, 2].text(1.04, 0.5, f"margem anel {virg(r.ANEL_margem, 2)}\nmargem B0 {virg(r.B0_margem, 2)}", transform=axs[i, 2].transAxes,
                       fontsize=8, va="center")
    fig.tight_layout()
    nome = g.split(" ")[0] + "_" + g.split(" ")[1] if " " in g else g
    nome = "".join(ch if ch.isalnum() or ch == "_" else "" for ch in nome)
    fig.savefig(os.path.join(a.saida, f"casos_{nome}.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("gerado:", g)


# Uma figura por trio: as tres notas da mesma carta lado a lado, so com nota e rho_F no titulo (para o relatorio).
if a.por_trio:
    d = os.path.join(a.saida, "trios"); os.makedirs(d, exist_ok=True)
    for _, r in c.iterrows():
        fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.6))
        for ax, n in zip(axs, (10, 9, 8)):
            ax.imshow(X[pos[r[f"lote{n}"]]][:: a.reduzir, :: a.reduzir][..., ::-1])   # BGR -> RGB
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for s_ in ax.spines.values():
                s_.set_visible(False)
            ax.set_title(f"nota {n}, $\\rho_F$ = {virg(r[f'rho{n}'])}", fontsize=11)
        fig.tight_layout()
        g = "acerta" if "acerta" in r.grupo else ("erra" if "erra" in r.grupo else "sorteio")
        carta = "".join(ch for ch in r.chave.split("|")[0] if ch.isalnum())
        fig.savefig(os.path.join(d, f"trio_{g}_{carta}_{r.lote10}.png"), dpi=200, bbox_inches="tight")
        plt.close(fig)
    print(f"{len(c)} trios gerados em {d}/")
