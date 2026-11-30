#!/bin/bash
# Roda o projeto inteiro numa GPU: preparo dos dados, Rede 1 (cantos) e Rede 2 (nota).
# Antes de enviar, UMA VEZ no no de login (que tem internet), baixe os pesos da ResNet-18:
#   python3 -c "import torchvision; torchvision.models.resnet18(weights='IMAGENET1K_V1')"
# Envio:  sbatch rodar_tudo.sbatch      (ajuste o caminho do export abaixo)
#SBATCH --job-name=pokemon-psa
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=log_%j.txt

EXPORT=${EXPORT:-$HOME/Pokemon_Grading.v1i.coco}   # pasta descompactada do export do Roboflow

source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate ilumpy
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv
python3 -c "import torch, torchvision, sklearn, cv2, pandas; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

set -e
python3 preparar.py manifesto.csv "$EXPORT" dados
python3 -W ignore rede1_cantos.py dados/cantos.npz --epocas 60
python3 -W ignore rede2_nota.py dados/cartas.npz dados/rotulos.npz medidas.csv --epocas 20 --sementes 3
echo FIM
