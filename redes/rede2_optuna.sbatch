#!/bin/bash
# Worker do Optuna da Rede 2 (D25): um job por GPU, todos no mesmo estudo (arquivo de journal em ~/pokemon/optuna/).
# Rodar a partir de ~/pokemon, DEPOIS da ablacao (limite de 2 GPUs por usuario):
#   mkdir -p optuna
#   sbatch -J opt_a --export=ALL,SEMENTE=0 --mail-user=SEU_EMAIL ~/pokemon/card-grading/redes/rede2_optuna.sbatch
#   sbatch -J opt_b --export=ALL,SEMENTE=1 --mail-user=SEU_EMAIL ~/pokemon/card-grading/redes/rede2_optuna.sbatch
# Variaveis: MASCARA (padrao margem), DADOS (padrao dados_fanatics), TIMEOUT em segundos (padrao 2700 = 45 min).
# O endereco de e-mail NAO fica no arquivo.
#SBATCH --job-name=optuna
#SBATCH --partition=gpu
#SBATCH --gres=gpu:4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:15:00
#SBATCH --mail-type=END,FAIL,TIME_LIMIT
#SBATCH --output=%x_%j.log
eval "$(conda shell.bash hook)"
conda activate ilumpy
cd "$SLURM_SUBMIT_DIR"
REPO=${REPO:-$HOME/pokemon/card-grading}
MASCARA=${MASCARA:-margem}
DADOS=${DADOS:-dados_fanatics}
TIMEOUT=${TIMEOUT:-2700}
SEMENTE=${SEMENTE:-0}
mkdir -p optuna
nvidia-smi --query-gpu=name,memory.total --format=csv
python3 -c "import optuna, torch; print('optuna', optuna.__version__, 'torch', torch.__version__)" || { echo "optuna ausente no env ilumpy"; exit 1; }
cd "$REPO/redes"
python3 -u -W ignore rede2_optuna.py "$SLURM_SUBMIT_DIR/$DADOS/cartas.npz" "$SLURM_SUBMIT_DIR/$DADOS/manifesto.csv" \
    --estudo "$SLURM_SUBMIT_DIR/optuna/rede2_${MASCARA}.journal" --nome "rede2_${MASCARA}" --mascara "$MASCARA" \
    --timeout "$TIMEOUT" --semente "$SEMENTE" --saida "$SLURM_SUBMIT_DIR/optuna"
