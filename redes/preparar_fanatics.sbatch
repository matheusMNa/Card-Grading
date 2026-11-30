#!/bin/bash
# Prepara cartas.npz da Rede 2 (trios weekly + atalho fixed). Rodar a partir da pasta de dados (~/pokemon):
#   sbatch --mail-user=SEU_EMAIL ~/pokemon/card-grading/redes/preparar_fanatics.sbatch
# Outra resolucao (D24): sbatch --export=ALL,PPM=15,SAIDA=dados_fanatics_p15 --mail-user=SEU_EMAIL .../preparar_fanatics.sbatch
# (o endereco NAO fica no arquivo, que vai para o repositorio publico; --mail-type esta abaixo)
#SBATCH --job-name=prep_fanatics
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --mail-type=END,FAIL,TIME_LIMIT
#SBATCH --output=prep_fanatics_%j.log
eval "$(conda shell.bash hook)"
conda activate ilumpy
cd "$SLURM_SUBMIT_DIR"
REPO=${REPO:-$HOME/pokemon/card-grading}
PPM=${PPM:-10}
SAIDA=${SAIDA:-dados_fanatics}
python3 -u "$REPO/redes/preparar_fanatics.py" medidas_fanatics.csv coleta_local coleta_cluster \
    --saida "$SAIDA" --ppm "$PPM" --proc "$SLURM_CPUS_PER_TASK"
