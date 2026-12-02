"""Escolhe a configuracao do modelo final a partir do estudo do Optuna (D25, D27, D28).

Regra fixada ANTES de ver os numeros: maior AUC medio de validacao cruzada entre as tentativas CONCLUIDAS do estudo
compartilhado; em empate, a tentativa de menor numero. O AUC de validacao cruzada usado na escolha e otimista (os folds
escolheram a configuracao); `fixed` nao e tocado aqui.
Se nenhuma tentativa concluiu, grava o padrao de D22 (lr 1e-4, wd 1e-4, 20 epocas, congelar 0) com `fallback_d22: true`,
e o relatorio deve dizer que os hiperparametros nao foram ajustados.

Uso: python3 escolher_config.py optuna/rede2_anel.journal --nome rede2_anel --saida resultados_rede2_final/configuracao_escolhida.json
"""
import argparse
import json
import os
import sys

import optuna

ap = argparse.ArgumentParser()
ap.add_argument("journal")
ap.add_argument("--nome", required=True, help="nome do estudo, ex.: rede2_anel")
ap.add_argument("--saida", required=True)
a = ap.parse_args()
if not os.path.exists(a.journal):                            # mascara errada ou estudo nunca iniciado: NAO cair no padrao
    print(f"ERRO: journal {a.journal} nao existe. Confira a MASCARA (ls optuna/) e se o Optuna chegou a rodar.", flush=True)
    sys.exit(2)
os.makedirs(os.path.dirname(os.path.abspath(a.saida)), exist_ok=True)

PADRAO = {"lr": 1e-4, "wd": 1e-4, "epocas": 20, "congelar": 0}
res = {"estudo": a.nome, "regra": "maior AUC medio de CV entre tentativas concluidas; empate: menor numero; AUC otimista"}
try:
    try:                                                     # Optuna >= 4
        from optuna.storages import JournalStorage
        from optuna.storages.journal import JournalFileBackend
        storage = JournalStorage(JournalFileBackend(a.journal))
    except Exception:                                        # Optuna 3.x
        from optuna.storages import JournalFileStorage, JournalStorage
        storage = JournalStorage(JournalFileStorage(a.journal))
    estudo = optuna.load_study(study_name=a.nome, storage=storage)
    T = estudo.trials
    fim = sorted([t for t in T if t.state == optuna.trial.TrialState.COMPLETE], key=lambda t: (-t.value, t.number))
    res.update(n_total=len(T), n_concluidas=len(fim),
               n_podadas=sum(t.state == optuna.trial.TrialState.PRUNED for t in T))
except Exception as e:                                       # journal ausente, estudo ausente ou ilegivel
    print(f"AVISO: nao consegui ler o estudo ({type(e).__name__}: {e})", flush=True)
    fim = []
    res.update(n_total=0, n_concluidas=0, n_podadas=0, erro=f"{type(e).__name__}: {e}")

if fim:
    b = fim[0]
    res.update(params={k: (float(v) if k in ("lr", "wd") else int(v)) for k, v in b.params.items()},
               melhor_auc_medio_cv=float(b.value), melhor_tentativa=b.number, fallback_d22=False,
               auc_folds=b.user_attrs.get("auc_folds"))
    print(f"{len(fim)} tentativas concluidas de {res['n_total']} ({res['n_podadas']} podadas). Melhores:")
    for t in fim[:5]:
        print(f"  #{t.number:3d}  AUC medio CV {t.value:.4f}  {t.params}")
    print("escolhida:", res["params"], flush=True)
else:
    res.update(params=PADRAO, fallback_d22=True)
    print("NENHUMA tentativa concluida: usando o PADRAO de D22. Declarar no relatorio: hiperparametros nao ajustados.",
          flush=True)
json.dump(res, open(a.saida, "w"), indent=1)
