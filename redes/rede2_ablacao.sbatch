#!/bin/bash
# Ablacao do recorte da Rede 2 (D24): so a variante B2, 3 sementes x 5 folds, com uma mascara e uma pasta de dados.
# Rodar a partir de ~/pokemon, um job por mascara (duas GPUs 4090 livres rodam dois ao mesmo tempo):
#   sbatch -J abl_margem   --export=ALL,MASCARA=margem   --mail-user=SEU_EMAIL ~/pokemon/card-grading/redes/rede2_ablacao.sbatch
#   sbatch -J abl_anel     --export=ALL,MASCARA=anel     --mail-user=SEU_EMAIL ~/pokemon/card-grading/redes/rede2_ablacao.sbatch
#   sbatch -J abl_interior --export=ALL,MASCARA=interior --mail-user=SEU_EMAIL ~/pokemon/card-grading/redes/rede2_ablacao.sbatch
# Resolucao maior (depois de preparar com PPM=15, ver preparar_fanatics.sbatch):
#   sbatch -J abl_margem_p15 --export=ALL,MASCARA=margem,DADOS=dados_fanatics_p15 --mail-user=SEU_EMAIL ~/pokemon/card-grading/redes/rede2_ablacao.sbatch
# O prefixo das saidas e o nome do job (ablacao_<job>_predicoes.csv e _resultados.json). O endereco NAO fica no arquivo.
#SBATCH --job-name=ablacao
#SBATCH --partition=gpu
#SBATCH --gres=gpu:4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --mail-type=END,FAIL,TIME_LIMIT
#SBATCH --output=%x_%j.log
eval "$(conda shell.bash hook)"
conda activate ilumpy
cd "$SLURM_SUBMIT_DIR"
REPO=${REPO:-$HOME/pokemon/card-grading}
MASCARA=${MASCARA:-margem}
DADOS=${DADOS:-dados_fanatics}
nvidia-smi --query-gpu=name,memory.total --format=csv
python3 -u -W ignore "$REPO/redes/rede2_fanatics.py" "$DADOS/cartas.npz" "$DADOS/manifesto.csv" \
    --variantes b2 --epocas 20 --sementes 3 --mascara "$MASCARA" --prefixo "ablacao_${SLURM_JOB_NAME}"
