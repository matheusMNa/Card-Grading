"""Optuna para a Rede 2 (D25). Cada tentativa treina B2 nos 5 folds por carta dos 254 trios `weekly` (1 semente) e devolve a
media do AUC de 10 contra {9, 8} por fold. O conjunto `fixed` NUNCA e tocado aqui: ele fica para a avaliacao unica do
modelo final (o AUC por validacao cruzada depois do ajuste e otimista, pois os folds escolheram a configuracao).

Varios workers (um por GPU) compartilham o estudo por um arquivo de journal do Optuna:
  python3 rede2_optuna.py dados_fanatics/cartas.npz dados_fanatics/manifesto.csv --estudo optuna/rede2.journal --timeout 2700
Espaco: lr (log 3e-5 a 5e-4), wd (log 1e-5 a 1e-1), epocas (6 a --epocas-max, padrao 30), congelar (0 a 3 blocos iniciais da ResNet-18).
Poda: MedianPruner depois de 2 folds. Cada worker para quando passa de --timeout segundos (termina a tentativa em curso).
Saidas (cada worker, ao fim): optuna_tentativas.csv e optuna_melhores.json.
"""
import argparse
import json
import os
import shutil
import time

import numpy as np
import optuna
import torch

import rede2_core as rc

ap = argparse.ArgumentParser()
ap.add_argument("cartas")
ap.add_argument("manifesto")
ap.add_argument("--estudo", default="optuna/rede2.journal", help="arquivo de journal compartilhado entre os workers")
ap.add_argument("--nome", default="rede2")
ap.add_argument("--mascara", default="margem", choices=["nenhuma", "margem", "anel", "interior"])
ap.add_argument("--anel-mm", type=float, default=8.0)
ap.add_argument("--timeout", type=float, default=2700, help="segundos; o worker nao inicia tentativa depois disso")
ap.add_argument("--n-tentativas", type=int, default=1000)
ap.add_argument("--semente", type=int, default=0)
ap.add_argument("--epocas-max", type=int, default=30, help="limite superior de epocas no espaco de busca (D25: 30)")
ap.add_argument("--reduzir", type=float, default=1.0, help="so para testar o codigo")
ap.add_argument("--sem-pretreino", action="store_true")
ap.add_argument("--saida", default=".")
ap.add_argument("--copiar-para", default=None, help="pasta (ex.: Google Drive) para onde o journal e copiado a cada tentativa")
a = ap.parse_args()

D = rc.Dados(a.cartas, a.manifesto, a.mascara, a.anel_mm, a.reduzir)
ITR, fold = D.ITR, D.fold
print(f"{len(ITR)} lotes de treino, {len(np.unique(D.chave[ITR]))} cartas; dispositivo {D.dev}; mascara {a.mascara}", flush=True)
t_fim = time.time() + a.timeout


def objetivo(trial):
    cfg = dict(lr=trial.suggest_float("lr", 3e-5, 5e-4, log=True),
               wd=trial.suggest_float("wd", 1e-5, 1e-1, log=True),
               epocas=trial.suggest_int("epocas", 6, a.epocas_max),
               congelar=trial.suggest_int("congelar", 0, 3), lote=16)
    aucs = []
    for f in range(5):
        tr, te = ITR[fold[ITR] != f], ITR[fold[ITR] == f]
        m = rc.treinar(D, tr, cfg, 100 * a.semente + f, pretreino=not a.sem_pretreino)
        aucs.append(rc.auc10(D, rc.prever(D, m, te), te))
        trial.report(float(np.mean(aucs)), f)
        print(f"  tentativa {trial.number} fold {f} AUC {aucs[-1]:.4f}", flush=True)
        del m
        if D.dev == "cuda":
            torch.cuda.empty_cache()
        if trial.should_prune():
            print(f"tentativa {trial.number} podada: {cfg}", flush=True)
            raise optuna.TrialPruned()
    trial.set_user_attr("auc_folds", [round(float(x), 4) for x in aucs])
    print(f"tentativa {trial.number} {cfg} -> AUC medio {np.mean(aucs):.4f}", flush=True)
    return float(np.mean(aucs))


try:                                                         # Optuna >= 4
    from optuna.storages.journal import JournalFileBackend
    from optuna.storages import JournalStorage
    storage = JournalStorage(JournalFileBackend(a.estudo))
except Exception:                                            # Optuna 3.x
    from optuna.storages import JournalFileStorage, JournalStorage
    storage = JournalStorage(JournalFileStorage(a.estudo))
try:
    sampler = optuna.samplers.TPESampler(seed=a.semente, n_startup_trials=8, multivariate=True, constant_liar=True)
except TypeError:
    sampler = optuna.samplers.TPESampler(seed=a.semente, n_startup_trials=8)
pruner = optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=1)
estudo = optuna.create_study(study_name=a.nome, storage=storage, direction="maximize", sampler=sampler,
                             pruner=pruner, load_if_exists=True)
def copiar(estudo_, trial_):
    if a.copiar_para:
        os.makedirs(a.copiar_para, exist_ok=True)
        shutil.copy(a.estudo, a.copiar_para)


estudo.optimize(objetivo, n_trials=a.n_tentativas, timeout=max(1.0, t_fim - time.time()), gc_after_trial=True,
                callbacks=[copiar])

fim = [t for t in estudo.trials if t.state == optuna.trial.TrialState.COMPLETE]
print(f"\nconcluidas {len(fim)}, podadas {sum(t.state == optuna.trial.TrialState.PRUNED for t in estudo.trials)}", flush=True)
if fim:
    estudo.trials_dataframe().to_csv(f"{a.saida}/optuna_tentativas.csv", index=False)
    b = estudo.best_trial
    json.dump({"melhor_auc_medio_cv": b.value, "params": b.params, "auc_folds": b.user_attrs.get("auc_folds"),
               "n_concluidas": len(fim), "mascara": a.mascara,
               "aviso": "AUC da validacao cruzada usada no ajuste: otimista. Avaliar uma vez em `fixed`."},
              open(f"{a.saida}/optuna_melhores.json", "w"), indent=1)
    print("melhor:", b.params, "AUC medio", round(b.value, 4))
