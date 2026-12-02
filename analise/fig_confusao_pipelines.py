"""Figura 3 do relatorio: matrizes de confusao da camada de nota em `fixed`
(a) caminho classico, (b) Rede 1 + refino. So CPU.

Reconstrucao a partir dos dois JSON de resultado, escrita em 02/12/2026. A figura entregue em 30/11
foi gerada por codigo avulso que nao foi salvo (D35 do diario mestre); este script a refaz com a mesma
geometria (3,4 x 1,95 pol., 600 dpi, 2040 x 1170 px), os mesmos dados e o mesmo esquema de cores.

Uso (a partir de qualquer pasta):
    python fig_confusao_pipelines.py --pipeline teste_pipeline_resultados.json \
        --classico teste_classico_resultados.json --saida figuras/

Entradas:
  teste_classico_resultados.json  chave nota3.confusao_real_linhas_prevista_colunas (linhas = nota PSA real).
  teste_pipeline_resultados.json  chave nota3_r1.confusao, em que a chave EXTERNA e a nota PREVISTA e a
                                  interna a nota real (D33). Aqui e transposta para real nas linhas.
Saidas: fig_confusao_pipelines.{png,pdf,svg}.
"""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NOTAS = [8, 9, 10]
LIMIAR_TEXTO_BRANCO = 0.55   # proporcao da linha acima da qual o texto da celula fica branco


def matriz_classico(d):
    return np.array(d["nota3"]["confusao_real_linhas_prevista_colunas"], dtype=int)


def matriz_pipeline(d):
    """chave externa = nota prevista, interna = nota real  ->  [real][prevista]."""
    c = d["nota3_r1"]["confusao"]
    m = np.zeros((3, 3), dtype=int)
    for j, p in enumerate(NOTAS):
        for i, r in enumerate(NOTAS):
            m[i, j] = c[f"{float(p)}"][f"{float(r)}"]
    return m


def virgula(x, casas=2):
    return f"{x:.{casas}f}".replace(".", ",")


def painel(ax, cm, letra, titulo, ylabel):
    prop = cm / cm.sum(1, keepdims=True)
    ax.imshow(prop, cmap="Blues", vmin=0, vmax=1, aspect="equal")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]}\n({virgula(prop[i, j])})", ha="center", va="center",
                    linespacing=1.15, fontsize=6.6,
                    color="white" if prop[i, j] > LIMIAR_TEXTO_BRANCO else "#222222")
    ax.set_xticks(range(3), [str(n) for n in NOTAS])
    ax.set_yticks(range(3), [str(n) for n in NOTAS])
    ax.tick_params(length=0, labelsize=7.8, pad=2)
    ax.tick_params(axis="y", pad=4)
    ax.tick_params(axis="x", pad=4.5)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("nota prevista", fontsize=8, labelpad=6)
    if ylabel:
        ax.set_ylabel("nota PSA", fontsize=8, labelpad=2.5)
    ax.text(0, 1.045, letra, transform=ax.transAxes, fontsize=8.4, fontweight="bold", ha="left", va="bottom")
    ax.text(0.115, 1.045, titulo, transform=ax.transAxes, fontsize=8.4, ha="left", va="bottom")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", required=True, help="teste_pipeline_resultados.json (Rede 1)")
    ap.add_argument("--classico", required=True, help="teste_classico_resultados.json")
    ap.add_argument("--saida", default=".")
    a = ap.parse_args()

    dp, dc = json.load(open(a.pipeline)), json.load(open(a.classico))
    m_cl, m_r1 = matriz_classico(dc), matriz_pipeline(dp)
    for nome, m, d in (("classico", m_cl, dc), ("rede1", m_r1, dp)):
        if m.sum() != d["n_lotes"]:
            raise SystemExit(f"matriz {nome}: soma {m.sum()} != n_lotes {d['n_lotes']}")
        print(f"{nome} (linhas = nota PSA 8, 9, 10; colunas = prevista 8, 9, 10):\n{m}")

    plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "svg.fonttype": "none", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(3.4, 1.95))
    ax1 = fig.add_axes([0.116, 0.197, 0.400, 0.697])
    ax2 = fig.add_axes([0.588, 0.197, 0.400, 0.697])
    painel(ax1, m_cl, "a", "Caminho clássico", True)
    painel(ax2, m_r1, "b", "Rede 1 + refino", False)

    os.makedirs(a.saida, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(os.path.join(a.saida, f"fig_confusao_pipelines.{ext}"), dpi=600)
    plt.close(fig)
    print("gravado em", a.saida)


if __name__ == "__main__":
    main()
