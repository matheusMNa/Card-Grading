"""Roda as analises de CPU em ordem, com UM comando e UMA lista de argumentos (so CPU, dados reais).

Ordem: comparacoes_pareadas -> figuras (1 a 6) -> analise_erros -> painel_casos (so se --cartas) -> pos_resultados
(so se os quatro argumentos do Optuna e do modelo final forem dados). Cada etapa e o script original, chamado com os
mesmos argumentos que ja tinha; este arquivo so evita digitar cinco comandos e garante que todos leem as mesmas predicoes.

Uso (a partir da pasta com as predicoes; ajuste os caminhos):
  python3 ~/projects/card-grading/analise/rodar_analises.py \
      --manifesto manifesto.csv --pred rede2_fanatics_predicoes.csv \
      --abl margem=ablacao_abl_margem_predicoes.csv anel=ablacao_abl_anel_predicoes.csv interior=ablacao_abl_interior_predicoes.csv \
      [--boot 2000] [--cartas cartas.npz] \
      [--optuna-csv optuna_tentativas.csv --config configuracao_escolhida.json --final-json rede2_final_resultados.json --final-pred rede2_final_predicoes.csv]

Saidas: docs/figuras/ (fig1 a fig6, comparacoes_pareadas.csv, tabela_comparacoes.tex, numeros_figuras.csv),
docs/analise_erros.md e docs/analise_erros_casos.csv, docs/paineis/ (com --cartas) e fig7 a fig9 + docs/D28_gerado.md
(com os argumentos do Optuna). Muda o destino com --docs.
"""
import argparse
import os
import subprocess
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))


def roda(nome, args):
    cmd = [sys.executable, os.path.join(AQUI, nome)] + args
    print(f"\n=== {nome} ===\n$ {' '.join(cmd)}", flush=True)
    r = subprocess.run(cmd)
    if r.returncode != 0:
        sys.exit(f"falhou: {nome} (codigo {r.returncode}); as etapas seguintes nao rodaram")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifesto", required=True)
    ap.add_argument("--pred", required=True, help="rede2_fanatics_predicoes.csv")
    ap.add_argument("--abl", nargs="+", required=True, help="nome=arquivo.csv para margem, anel e interior")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--semente", type=int, default=20261130)
    ap.add_argument("--docs", default=os.path.join(AQUI, "..", "docs"), help="pasta de saida (padrao: docs/ do repositorio)")
    ap.add_argument("--cartas", help="cartas.npz; se dado, roda o painel de casos")
    ap.add_argument("--optuna-csv"); ap.add_argument("--config"); ap.add_argument("--final-json"); ap.add_argument("--final-pred")
    a = ap.parse_args()

    abl = dict(x.split("=", 1) for x in a.abl)
    if "anel" not in abl:
        sys.exit("--abl precisa ter anel=arquivo.csv (usado na analise de erros)")
    docs = os.path.abspath(a.docs)
    figs = os.path.join(docs, "figuras")
    os.makedirs(figs, exist_ok=True)

    roda("comparacoes_pareadas.py", ["--pred", a.pred, "--abl", *a.abl, "--saida", figs, "--boot", str(a.boot), "--semente", str(a.semente)])
    roda("figuras.py", ["--manifesto", a.manifesto, "--pred", a.pred, "--abl", *a.abl, "--saida", figs, "--boot", str(a.boot)])
    roda("analise_erros.py", ["--manifesto", a.manifesto, "--pred", a.pred, "--anel", abl["anel"], "--saida", docs,
                              "--boot", str(a.boot), "--semente", str(a.semente)])
    if a.cartas:
        roda("painel_casos.py", [a.cartas, os.path.join(docs, "analise_erros_casos.csv"), "--saida", os.path.join(docs, "paineis")])
    pos = [a.optuna_csv, a.config, a.final_json, a.final_pred]
    if all(pos):
        roda("pos_resultados.py", ["--optuna-csv", a.optuna_csv, "--config", a.config, "--final-json", a.final_json,
                                   "--final-pred", a.final_pred, "--base-pred", a.pred, "--abl-pred", abl["anel"],
                                   "--saida", figs, "--d28", os.path.join(docs, "D28_gerado.md"), "--boot", str(a.boot)])
    elif any(pos):
        sys.exit("pos_resultados precisa dos quatro: --optuna-csv --config --final-json --final-pred")
    print("\nTudo certo. Saidas em", docs)


if __name__ == "__main__":
    main()
