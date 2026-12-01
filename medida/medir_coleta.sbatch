#!/bin/bash
#SBATCH --job-name=medir_fanatics
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=medir_%j.log
# Mede todos os lotes aceitos das pastas de coleta, no cluster, num unico CSV.
# Uso (na pasta de dados, ex.: ~/pokemon, que deve conter coleta_local/ e coleta_cluster/):
#   sbatch ~/pokemon/card-grading/medida/medir_coleta.sbatch
# Variaveis opcionais: PASTAS (padrao "coleta_local coleta_cluster"), SAIDA, QA, REPO
# Os caminhos das imagens em registros.jsonl sao relativos a pasta de dados, entao a estrutura
# ~/pokemon/coleta_local/imagens/... precisa ser a mesma da maquina onde a coleta rodou.
eval "$(conda shell.bash hook)"
conda activate ilumpy
cd "$SLURM_SUBMIT_DIR"
REPO=${REPO:-$HOME/pokemon/card-grading}
PASTAS=${PASTAS:-"coleta_local coleta_cluster"}
SAIDA=${SAIDA:-medidas_fanatics.csv}
QA=${QA:-qa_fanatics}
python3 -u "$REPO/medida/medir_coleta.py" $PASTAS --saida "$SAIDA" --proc "$SLURM_CPUS_PER_TASK" --qa "$QA"
