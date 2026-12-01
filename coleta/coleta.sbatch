#!/bin/bash
#SBATCH --job-name=coleta_fc
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=04:00:00
#SBATCH --output=coleta_cluster_%j.log
# Coleta da parte 2 da lista (a parte 1 roda na maquina local).
# So espera e baixa: nao precisa de GPU. Retoma de onde parou se for reenviado.
# Uso, na pasta de dados (onde estao a lista e a saida):
#   CONTATO=seu@email REPO=~/card-grading sbatch ~/card-grading/coleta/coleta.sbatch

eval "$(conda shell.bash hook)"          # conda activate dentro de job nao interativo
conda activate ilumpy
cd "$SLURM_SUBMIT_DIR"
REPO=${REPO:-$HOME/pokemon/card-grading}        # clone do repositorio no cluster
hostname
python3 -u "$REPO/coleta/coleta_leiloes.py" --urls selecionadas_parte2de2.txt ${CONTATO:+--contato "$CONTATO"} \
    --notas 10,9,8 --max 800 --cota 300 --atraso 2 4 --atraso-img 0.5 1 --prefixo cl \
    --saida coleta_cluster
echo "fim: $(grep -c '"aceito": true' coleta_cluster/registros.jsonl) lotes aceitos"
