#!/bin/bash
# Modelo final da Rede 2 (D27, D28): escolhe a configuracao no estudo do Optuna (escolher_config.py) e treina em todos os
# 762 lotes `weekly`, 3 sementes, avaliando UMA vez em `fixed`. Uma GPU 4090.
#
# 1) Descubra os IDs dos dois workers do Optuna e a mascara que eles usaram (o nome do journal mostra a mascara):
#      squeue -u $USER -h -o "%i %j %T"        # IDs de opt_a e opt_b
#      ls ~/pokemon/optuna/                      # rede2_<mascara>.journal
# 2) Submeta o final para esperar os dois workers (afterany: roda mesmo se um deles estourar o tempo):
#      cd ~/pokemon
#      sbatch -J final_anel --dependency=afterany:ID_A:ID_B --export=ALL,MASCARA=anel \
#          --mail-user=SEU_EMAIL ~/pokemon/card-grading/redes/rede2_final.sbatch
# A MASCARA tem de ser a mesma do Optuna (o estudo e a configuracao valem para aquela entrada).
# Variaveis: MASCARA (padrao anel), DADOS (padrao dados_fanatics), SEMENTES (3), SAIDA (padrao resultados_rede2_final).
# O endereco de e-mail NAO fica no arquivo.
#SBATCH --job-name=final
#SBATCH --partition=gpu
#SBATCH --gres=gpu:4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --mail-type=END,FAIL,TIME_LIMIT
#SBATCH --output=%x_%j.log
eval "$(conda shell.bash hook)"
conda activate ilumpy
cd "$SLURM_SUBMIT_DIR"
REPO=${REPO:-$HOME/pokemon/card-grading}
MASCARA=${MASCARA:-anel}
DADOS=${DADOS:-dados_fanatics}
SEMENTES=${SEMENTES:-3}
SAIDA=${SAIDA:-resultados_rede2_final}
mkdir -p "$SAIDA"
nvidia-smi --query-gpu=name,memory.total --format=csv
cd "$REPO/redes"
python3 -u -W ignore escolher_config.py "$SLURM_SUBMIT_DIR/optuna/rede2_${MASCARA}.journal" --nome "rede2_${MASCARA}" \
    --saida "$SLURM_SUBMIT_DIR/$SAIDA/configuracao_escolhida.json" || { echo "escolher_config falhou"; exit 1; }
python3 -u -W ignore rede2_final.py "$SLURM_SUBMIT_DIR/$DADOS/cartas.npz" "$SLURM_SUBMIT_DIR/$DADOS/manifesto.csv" \
    --mascara "$MASCARA" --config "$SLURM_SUBMIT_DIR/$SAIDA/configuracao_escolhida.json" --sementes "$SEMENTES" \
    --saida "$SLURM_SUBMIT_DIR/$SAIDA"
