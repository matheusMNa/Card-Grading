"""Figuras 7 a 9, tabela de numeros e texto de D28 a partir das saidas do Optuna e do modelo final (so CPU).

Roda DEPOIS de: optuna (workers), escolher_config.py e rede2_final.py. Reaproveita o estilo e as funcoes de figuras.py
(paleta Okabe-Ito validada para daltonismo, marcadores redundantes, virgula decimal, bootstrap por carta = `chave`).

Uso:
  python pos_resultados.py --optuna-csv optuna_tentativas.csv --config configuracao_escolhida.json \
     --final-json rede2_final_resultados.json --final-pred rede2_final_predicoes.csv \
     --base-pred rede2_fanatics_predicoes.csv --abl-pred ablacao_abl_anel_predicoes.csv \
     --saida ../docs/figuras --d28 ../docs/D28_gerado.md [--boot 2000]
Saidas: fig7_optuna_historico, fig8_hiperparametros, fig9_modelo_final_fixed (PNG e SVG), numeros_figuras_final.csv e o
texto de D28 (REVISAR a leitura antes de colar em DECISOES.md: ela e gerada por regra, nao por julgamento).
"""
import argparse, json, os, sys
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figuras as fg
from figuras import AZ, VM, RX, CZ, fmt, salvar, forest, boot_auc, dif_pareada


def fig_historico(T, saida):
    T = T[T.state == "COMPLETE"].sort_values("number")
    fig, ax = plt.subplots(figsize=(5.8, 3.4))
    ax.plot(T.number, T.value, "o", color=AZ, ms=6, ls="none", label="tentativa concluída")
    melhor = T.value.cummax()
    ax.step(T.number, melhor, where="post", color=CZ, lw=1.2, label="melhor até o momento")
    b = T.loc[T.value.idxmax()]
    ax.plot(b.number, b.value, "s", color=VM, ms=9, ls="none", label="escolhida")
    ax.set_xlabel("número da tentativa (ordem de início)"); ax.set_ylabel("AUC médio dos 5 folds (1 semente)")
    ax.legend(frameon=False, fontsize=10, loc="lower right")
    salvar(fig, saida, "fig7_optuna_historico")


def fig_hiper(T, saida):
    T = T[T.state == "COMPLETE"]
    b = T.loc[T.value.idxmax()]
    fig, axs = plt.subplots(2, 2, figsize=(6.4, 5), sharey=True)
    T = T.assign(lr_log10=np.log10(T.params_lr), wd_log10=np.log10(T.params_wd))
    b = T.loc[T.value.idxmax()]
    for ax, (col, rot, log) in zip(axs.ravel(), [("lr_log10", "log10 da taxa de aprendizado", False), ("wd_log10", "log10 do decaimento de pesos", False),
                                                 ("params_epocas", "épocas", False), ("params_congelar", "blocos congelados", False)]):
        ax.plot(T[col], T.value, "o", color=AZ, ms=5, ls="none")
        ax.plot(b[col], b.value, "s", color=VM, ms=8, ls="none")
        if log:
            ax.set_xscale("log")
        if col == "params_congelar":
            ax.set_xticks(sorted(T[col].unique()))
        ax.set_xlabel(rot)
    axs[0, 0].set_ylabel("AUC médio de CV"); axs[1, 0].set_ylabel("AUC médio de CV")
    fig.tight_layout()
    salvar(fig, saida, "fig8_hiperparametros")


def fig_final(tab, saida):
    estilo = {"geo": (CZ, "D"), "inteira": (AZ, "o"), "ant": (VM, "s"), "fin": (VM, "P")}
    linhas = [(r, pt, lo, hi, *estilo[k]) for r, k, (pt, lo, hi) in tab]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    forest(ax, linhas, ref=0.5, xlabel="AUC de 10 contra {9, 8} em `fixed` (IC 95%, bootstrap por carta)".replace("`", ""))
    ax.set_xlim(min(0.45, min(l[2] for l in linhas) - 0.02), max(0.9, max(l[3] for l in linhas) + 0.08))
    salvar(fig, saida, "fig9_modelo_final_fixed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("optuna-csv", "config", "final-json", "final-pred", "base-pred", "abl-pred", "saida", "d28"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args(); os.makedirs(a.saida, exist_ok=True)
    T = pd.read_csv(a.optuna_csv); cfg = json.load(open(a.config)); fj = json.load(open(a.final_json))
    fim = T[T.state == "COMPLETE"]
    if len(fim):
        fig_historico(T, a.saida); fig_hiper(T, a.saida)

    base = pd.read_csv(a.base_pred); base = base[base.tipo == "fixed"].reset_index(drop=True)
    abl = pd.read_csv(a.abl_pred); abl = abl[abl.tipo == "fixed"].reset_index(drop=True)
    fin = pd.read_csv(a.final_pred)
    J = fin[["lote", "chave", "nota", "B2_final"]].merge(base[["lote", "B0", "B2"]].rename(columns={"B2": "inteira"}), on="lote") \
                                                  .merge(abl[["lote", "B2"]].rename(columns={"B2": "anterior"}), on="lote")
    assert len(J) == len(fin), "lotes de fixed nao batem entre as tabelas"
    B, S = a.boot, 7
    m = fj.get("mascara", "anel")
    tab = [("B0 (geometria)", "geo", boot_auc(J, "B0", B, S)[None]),
           ("B2 carta inteira (D22, média de 15 modelos)", "inteira", boot_auc(J, "inteira", B, S)[None]),
           (f"B2 `{m}` sem ajuste (D24, média de 15 modelos)".replace("`", ""), "ant", boot_auc(J, "anterior", B, S)[None]),
           (f"B2 `{m}` ajustado, modelo final".replace("`", ""), "fin", boot_auc(J, "B2_final", B, S)[None])]
    fig_final(tab, a.saida)
    difs = {"final menos B0": dif_pareada(J, "B2_final", "B0", B, S),
            f"final menos {m} sem ajuste": dif_pareada(J, "B2_final", "anterior", B, S),
            "final menos carta inteira (D22)": dif_pareada(J, "B2_final", "inteira", B, S)}
    lin = [("AUC fixed", r, *v) for r, _, v in tab] + [("dif. pareada AUC fixed", k, *v) for k, v in difs.items()]
    pd.DataFrame(lin, columns=["medida", "entrada", "pt", "ic_lo", "ic_hi"]).round(3).to_csv(
        os.path.join(a.saida, "numeros_figuras_final.csv"), index=False)

    # ------------------------------------------------ texto de D28 (gerado por regra; revisar)
    def ic(v): return f"{fmt(v[0])} [{fmt(v[1])}; {fmt(v[2])}]"
    def veredito(v):
        if v[1] > 0: return "o IC exclui 0, a favor do modelo final"
        if v[2] < 0: return "o IC exclui 0, a favor do comparador"
        return "o IC contém 0 e **não distingue**"
    def num(x): return f"{x:.2g}".replace(".", ",")
    p = cfg["params"]
    L = ["### D28. Modelo final da Rede 2 e avaliação única em `fixed`  (30/11)  status: vigente (texto gerado por `analise/pos_resultados.py`; REVISAR a leitura)"]
    if cfg.get("fallback_d22"):
        L.append("- **Os hiperparâmetros NÃO foram ajustados**: nenhuma tentativa do Optuna concluiu, e o modelo final usa o padrão de D22 "
                 f"(lr {p['lr']:g}, wd {p['wd']:g}, {p['epocas']} épocas, congelar {p['congelar']}). Dizer isso no relatório.")
    else:
        L.append(f"- **Optuna** (entrada `{m}`): {cfg['n_concluidas']} tentativas concluídas, {cfg['n_podadas']} podadas, {cfg['n_total']} no total. "
                 f"Configuração escolhida (maior AUC médio de CV, regra fixada em D27): lr {num(p['lr'])}, wd {num(p['wd'])}, {p['epocas']} épocas, "
                 f"{p['congelar']} blocos congelados; AUC médio de CV {fmt(cfg['melhor_auc_medio_cv'])} (otimista: os folds escolheram a configuração).")
        if len(fim) > 1:
            L.append(f"- Dispersão entre tentativas concluídas (AUC médio de CV): mínimo {fmt(fim.value.min())}, mediana {fmt(fim.value.median())}, "
                     f"máximo {fmt(fim.value.max())}. Com 254 cartas o IC de um AUC é de cerca de ±0,04 (D22): diferenças menores que cerca de 0,03 entre "
                     f"tentativas não se distinguem de ruído, então a configuração escolhida pode não ser melhor que várias outras.")
        if cfg["n_concluidas"] < 20:
            L.append(f"- **Limite do que foi feito:** {cfg['n_concluidas']} tentativas concluídas é pouco para o TPE (8 iniciais aleatórias, `n_startup_trials`); "
                     f"descrever como busca limitada, não como otimização exaustiva.")
    a_fin = tab[3][2]; a_b0 = tab[0][2]; a_ant = tab[2][2]
    L.append(f"- **Modelo final** (treino em todos os 762 lotes `weekly`, {fj['sementes']} sementes, pesos salvos; configuração acima), avaliado **uma vez** em `fixed` "
             f"({fj['n_fixed_lotes']} lotes, {fj['n_fixed_cartas']} cartas): AUC de 10 contra {{9, 8}} = {ic(a_fin)}; por semente: "
             + ", ".join(fmt(fj[f'auc_fixed_semente{s}']) for s in range(fj["sementes"])) + ".")
    L.append(f"- Nos mesmos lotes de `fixed`: B0 {ic(a_b0)}; B2 carta inteira (D22) {ic(tab[1][2])}; B2 `{m}` sem ajuste (D24) {ic(a_ant)}.")
    for k, v in difs.items():
        L.append(f"- Diferença pareada AUC, {k}: {ic(v)} ({veredito(v)}).")
    L += [f"- **Leitura permitida** (revisar): comparações em `fixed` têm {fj['n_fixed_cartas']} cartas e IC largo; as predições dos modelos de D22 e D24 são médias de 15 modelos de CV, "
          "e o modelo final é uma média de poucas sementes treinadas em todos os lotes: as quantidades não são idênticas. Um IC que contém 0 não mostra que o ajuste "
          "não ajuda; mostra que `fixed` não tem poder para distingui-lo. Não ajustar nada depois deste número.",
          "- **Não afirmar:** que a CNN aprendeu centralização (o anel inclui desgaste de borda, D24); desempenho em foto de celular; que o ajuste melhorou o modelo sem "
          "um IC pareado que exclua 0."]
    open(a.d28, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L)); print(pd.read_csv(os.path.join(a.saida, "numeros_figuras_final.csv")).to_string())
