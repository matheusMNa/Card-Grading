"""Nucleo de treino da Rede 2 para o Optuna e o modelo final (D25). Mesmo treino de rede2_fanatics.py (D22):
ResNet-18 pre-treinada, BCE com peso da classe positiva, AdamW + cosseno, aumento so com espelhos, padronizacao por
imagem, bf16 se houver. Acrescenta: mascara do recorte (D24), camadas congeladas e hiperparametros por dicionario.
Nao e executado sozinho; e importado por rede2_optuna.py e rede2_final.py. rede2_fanatics.py continua como estava,
para os resultados do job 27135 e da ablacao seguirem reproduziveis."""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from sklearn.metrics import roc_auc_score


class Dados:
    def __init__(self, cartas, manifesto, mascara="margem", anel_mm=8.0, reduzir=1.0, dev=None):
        import cv2
        self.dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
        # bf16 so em GPU Ampere ou mais nova (capacidade >= 8); em T4 (Colab gratis) usa fp16 com GradScaler.
        # Nao usar torch.cuda.is_bf16_supported() sozinho: em T4 ele pode devolver True por emulacao, que e lenta.
        self.amp, self.amp_dtype = False, torch.bfloat16
        if self.dev == "cuda":
            self.amp = True
            if torch.cuda.get_device_capability()[0] < 8:
                self.amp_dtype = torch.float16
        C = np.load(cartas)
        self.man = pd.read_csv(manifesto)
        assert (np.array(self.man.lote.tolist()) == C["lote"]).all(), "manifesto fora de ordem"
        X = C["x"]
        if reduzir != 1.0:
            X = np.stack([cv2.resize(im, None, fx=reduzir, fy=reduzir, interpolation=cv2.INTER_AREA) for im in X])
        self.nota = self.man.nota.values
        self.y = (self.nota == 10).astype(int)
        self.fold = self.man.fold.values
        self.chave = self.man.chave.values
        self.ITR = np.flatnonzero(self.man.conjunto.values == "treino")
        self.IAT = np.flatnonzero(self.man.conjunto.values == "atalho")
        self.X = torch.from_numpy(X).to(self.dev)                 # uint8 (N, H, W, 3) BGR
        self.H, self.W = X.shape[1:3]
        self.keep = self._mascara(mascara, anel_mm)

    def _mascara(self, modo, anel_mm, margem_mm=1.5, alt_mm=88.0):
        if modo == "nenhuma":
            return None
        ppm = self.H / (alt_mm + 2 * margem_mm)
        m, r = int(round(margem_mm * ppm)), int(round(anel_mm * ppm))
        k = torch.zeros(self.H, self.W)
        if modo == "margem":
            k[m:self.H - m, m:self.W - m] = 1
        elif modo == "anel":
            k[m:self.H - m, m:self.W - m] = 1
            k[m + r:self.H - m - r, m + r:self.W - m - r] = 0
        elif modo == "interior":
            k[m + r:self.H - m - r, m + r:self.W - m - r] = 1
        else:
            raise ValueError(modo)
        return k.view(1, 1, self.H, self.W).to(self.dev)

    def batch(self, ids, aug, rng):
        xb = self.X[torch.as_tensor(ids, device=self.dev)].permute(0, 3, 1, 2).flip(1).float() / 255   # BGR -> RGB
        if aug:
            for i in range(len(ids)):
                if rng.random() < 0.5:
                    xb[i] = xb[i].flip(2)
                if rng.random() < 0.5:
                    xb[i] = xb[i].flip(1)
        K = self.keep
        if K is None:
            xb = (xb - xb.mean((2, 3), keepdim=True)) / (xb.std((2, 3), keepdim=True) + 1e-3)
        else:
            n = K.sum()
            mu = (xb * K).sum((2, 3), keepdim=True) / n
            sd = ((((xb - mu) * K) ** 2).sum((2, 3), keepdim=True) / n).sqrt()
            xb = (xb - mu) / (sd + 1e-3) * K
        return xb.contiguous(memory_format=torch.channels_last)


def novo_modelo(D, pretreino=True, congelar=0):
    """congelar: 0 nada; 1 conv1+bn1; 2 tambem layer1; 3 tambem layer2."""
    m = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretreino else None)
    m.fc = nn.Linear(m.fc.in_features, 1)
    m.frozen = [m.conv1, m.bn1, m.layer1, m.layer2][:congelar] if congelar else []
    for mod in m.frozen:
        for p in mod.parameters():
            p.requires_grad = False
    return m.to(D.dev).to(memory_format=torch.channels_last)


def _treino(m):
    m.train()
    for mod in m.frozen:          # camadas congeladas tambem nao atualizam as estatisticas do BatchNorm
        mod.eval()


def prever(D, m, ids):
    m.eval()
    out = []
    with torch.no_grad(), torch.autocast(D.dev, dtype=D.amp_dtype, enabled=D.amp):
        for b in range(0, len(ids), 16):
            out.append(torch.sigmoid(m(D.batch(ids[b:b + 16], False, None))[:, 0].float()).cpu().numpy())
    return np.concatenate(out) if out else np.array([])


def treinar(D, tr, cfg, seed, pretreino=True, log=None):
    """cfg: lr, wd, epocas, lote, congelar. Devolve o modelo treinado nos indices tr."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = novo_modelo(D, pretreino, int(cfg.get("congelar", 0)))
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=cfg["lr"], weight_decay=cfg["wd"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, int(cfg["epocas"]))
    pos = D.y[tr].mean()
    pw = torch.tensor([(1 - pos) / pos], device=D.dev, dtype=torch.float32)
    lote = int(cfg.get("lote", 16))
    usar_escala = D.amp and D.amp_dtype == torch.float16
    try:
        escala = torch.amp.GradScaler("cuda", enabled=usar_escala)
    except AttributeError:                                   # torch antigo
        escala = torch.cuda.amp.GradScaler(enabled=usar_escala)
    for ep in range(int(cfg["epocas"])):
        _treino(m)
        perm = rng.permutation(tr)
        perda = 0.0
        for b in range(0, len(perm), lote):
            ids = perm[b:b + lote]
            if len(ids) < 2:
                continue
            yb = torch.tensor(D.y[ids], dtype=torch.float32, device=D.dev)
            with torch.autocast(D.dev, dtype=D.amp_dtype, enabled=D.amp):
                z = m(D.batch(ids, True, rng))[:, 0].float()
            loss = F.binary_cross_entropy_with_logits(z, yb, pos_weight=pw)
            opt.zero_grad()
            escala.scale(loss).backward()
            escala.step(opt)
            escala.update()
            perda += float(loss) * len(ids)
        sch.step()
        if log and (ep in (0, int(cfg["epocas"]) - 1) or ep % 5 == 0):
            log(f"    epoca {ep} perda {perda / len(tr):.3f}")
    return m


def auc10(D, p, idx):
    return roc_auc_score(D.y[idx], p)
