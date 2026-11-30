#!/bin/bash
# Treina a Rede 2 (B0, B1, B2, B2c) nos trios weekly e testa nos lotes fixed. Depois de preparar_fanatics.sbatch:
#   sbatch --mail-user=SEU_EMAIL --dependency=afterok:<id_do_prep> ~/pokemon/card-grading/redes/rede2_fanatics.sbatch
# (o endereco NAO fica no arquivo, que vai para o repositorio publico; --mail-type esta abaixo)
# Antes, UMA VEZ no no de login (tem internet), confirme que os pesos da ResNet-18 estao no cache:
#   python3 -c "import torchvision; torchvision.models.resnet18(weights='IMAGENET1K_V1')"
#SBATCH --job-name=rede2_fanatics
#SBATCH --partition=gpu
#SBATCH --gres=gpu:4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --mail-type=END,FAIL,TIME_LIMIT
#SBATCH --output=rede2_fanatics_%j.log
eval "$(conda shell.bash hook)"
conda activate ilumpy
cd "$SLURM_SUBMIT_DIR"
REPO=${REPO:-$HOME/pokemon/card-grading}
nvidia-smi --query-gpu=name,memory.total --format=csv
python3 -c "import torch, torchvision, sklearn; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
python3 -u -W ignore "$REPO/redes/rede2_fanatics.py" dados_fanatics/cartas.npz dados_fanatics/manifesto.csv \
    --epocas 20 --sementes 3
