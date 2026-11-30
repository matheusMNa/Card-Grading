"""Rede 1: U-Net com codificador ResNet-18 pre-treinado (ImageNet) que localiza os
4 cantos externos da carta como mapas de calor.

Entrada: imagem inteira em letterbox 512x512. Saida: 4 mapas 128x128 (1/4 da
entrada), alvo gaussiano com sigma = 2 px nessa escala. Decodificacao: argmax e
media ponderada numa janela 7x7 (subpixel).

Avaliacao (V4 adaptada aos cantos): validacao cruzada agrupada em 5 folds; erro de
cada canto na imagem original em px e em mm (px / kappa); comparacao com a linha
de base "canto medio do treino" (posicao normalizada media dos cantos).

Uso: python3 rede1_cantos.py dados/cantos.npz [--epocas 60] [--sem-pretreino]
"""
import argparse, json, time
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

ap = argparse.ArgumentParser()
ap.add_argument("npz")
ap.add_argument("--epocas", type=int, default=60)
ap.add_argument("--lote", type=int, default=16)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--sem-pretreino", action="store_true")
ap.add_argument("--folds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
ap.add_argument("--saida", default="rede1_resultados.json")
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0); np.random.seed(0)

D = np.load(a.npz)
X, KP, ESC, KAP, FOLD = D["x"], D["kp"], D["esc"], D["kappa"], D["fold"]
S, R, SIG = 512, 128, 2.0
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)


class UNetResNet18(nn.Module):
    def __init__(self, pre=True):
        super().__init__()
        r = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pre else None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)      # 1/2, 64
        self.pool = r.maxpool
        self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4  # 1/4,1/8,1/16,1/32

        def bloco(cin, cout):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True),
                                 nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True))
        self.d3 = bloco(512 + 256, 256)
        self.d2 = bloco(256 + 128, 128)
        self.d1 = bloco(128 + 64, 64)
        self.head = nn.Conv2d(64, 4, 1)

    def forward(self, x):
        s = self.stem(x); e1 = self.l1(self.pool(s)); e2 = self.l2(e1); e3 = self.l3(e2); e4 = self.l4(e3)
        u = lambda t, ref: F.interpolate(t, size=ref.shape[-2:], mode="bilinear", align_corners=False)
        d = self.d3(torch.cat([u(e4, e3), e3], 1))
        d = self.d2(torch.cat([u(d, e2), e2], 1))
        d = self.d1(torch.cat([u(d, e1), e1], 1))
        return self.head(d)                                   # 4 x 128 x 128


def aumentar(img, kp, rng):
    """Afim aleatoria (rotacao +-10 graus, escala 0,85-1,15, translacao +-8%),
    brilho/contraste e espelhamento horizontal com troca da ordem dos cantos."""
    ang = rng.uniform(-10, 10); esc = rng.uniform(0.85, 1.15)
    M = cv2.getRotationMatrix2D((S / 2, S / 2), ang, esc)
    M[:, 2] += rng.uniform(-0.08, 0.08, 2) * S
    img = cv2.warpAffine(img, M, (S, S), borderValue=(0, 0, 0))
    kp = kp @ M[:, :2].T + M[:, 2]
    if rng.random() < 0.5:
        img = img[:, ::-1].copy()
        kp = kp.copy(); kp[:, 0] = S - 1 - kp[:, 0]
        kp = kp[[1, 0, 3, 2]]                                 # TL<->TR, BR<->BL
    img = np.clip(img.astype(np.float32) * rng.uniform(0.75, 1.25) + rng.uniform(-25, 25), 0, 255).astype(np.uint8)
    return img, kp


def alvo(kp):
    yy, xx = np.mgrid[0:R, 0:R].astype(np.float32)
    k = kp * (R / S)
    return np.stack([np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * SIG ** 2)) for x, y in k]).astype(np.float32)


def tensor(img):
    x = (img[..., ::-1].astype(np.float32) / 255 - MEAN) / STD          # BGR -> RGB
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


def decodificar(h):
    """h: (4, R, R) numpy -> (4, 2) em pixels da entrada 512."""
    out = []
    for c in h:
        i = np.unravel_index(np.argmax(c), c.shape)
        y0, y1, x0, x1 = max(0, i[0] - 3), min(R, i[0] + 4), max(0, i[1] - 3), min(R, i[1] + 4)
        w = np.clip(c[y0:y1, x0:x1], 0, None); yy, xx = np.mgrid[y0:y1, x0:x1]
        out.append([(w * xx).sum() / (w.sum() + 1e-9), (w * yy).sum() / (w.sum() + 1e-9)])
    return (np.array(out) + 0.5) * (S / R) - 0.5


def erro_original(pred512, idx):
    s, ox, oy = ESC[idx]
    p = (pred512 - [ox, oy]) / s
    t = (KP[idx] - [ox, oy]) / s
    e_px = np.linalg.norm(p - t, axis=1)
    return e_px, e_px / KAP[idx]


res = dict(config=vars(a), folds={}, por_imagem=[])
for f in a.folds:
    tr, te = np.flatnonzero(FOLD != f), np.flatnonzero(FOLD == f)
    rng = np.random.default_rng(f)
    m = UNetResNet18(not a.sem_pretreino).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epocas)
    t0 = time.time()
    for ep in range(a.epocas):
        m.train(); perm = rng.permutation(tr); tot = 0
        for b in range(0, len(perm), a.lote):
            ids = perm[b:b + a.lote]
            imgs, alvos = [], []
            for i in ids:
                im, kp = aumentar(X[i], KP[i], rng)
                imgs.append(tensor(im)); alvos.append(torch.from_numpy(alvo(kp)))
            x, yv = torch.stack(imgs).to(dev), torch.stack(alvos).to(dev)
            loss = F.mse_loss(m(x), yv) * 1000
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(ids)
        sch.step()
        if ep % 10 == 0 or ep == a.epocas - 1:
            print(f"fold {f} epoca {ep} perda {tot / len(tr):.3f} ({time.time() - t0:.0f}s)", flush=True)
    # avaliacao
    m.eval()
    base = ((KP[tr] - ESC[tr, None, 1:]) / ESC[tr, None, :1])          # cantos no original
    # linha de base: posicao media normalizada pelo tamanho da imagem original
    wh = np.stack([(S - 2 * ESC[:, 1]) / ESC[:, 0], (S - 2 * ESC[:, 2]) / ESC[:, 0]], 1)  # largura, altura originais
    norm_med = np.mean(base / wh[tr, None, :], axis=0)
    ef, eb = [], []
    with torch.no_grad():
        for i in te:
            h = m(tensor(X[i])[None].to(dev))[0].cpu().numpy()
            e_px, e_mm = erro_original(decodificar(h), i)
            pb = norm_med * wh[i] * ESC[i, 0] + ESC[i, 1:]
            eb_px, eb_mm = erro_original(pb, i)
            ef.append(e_mm); eb.append(eb_mm)
            res["por_imagem"].append(dict(idx=int(i), fold=f, erro_px=e_px.tolist(), erro_mm=e_mm.tolist(),
                                          base_mm=eb_mm.tolist(), kappa=float(KAP[i])))
    ef, eb = np.concatenate(ef), np.concatenate(eb)
    res["folds"][f] = dict(mediana_mm=float(np.median(ef)), p90_mm=float(np.percentile(ef, 90)),
                           base_mediana_mm=float(np.median(eb)))
    print(f"fold {f}: erro mediano {np.median(ef):.2f} mm (p90 {np.percentile(ef, 90):.2f}); "
          f"linha de base {np.median(eb):.2f} mm", flush=True)
    torch.save(m.state_dict(), f"rede1_fold{f}.pt")

todos = np.concatenate([r["erro_mm"] for r in res["por_imagem"]])
base = np.concatenate([r["base_mm"] for r in res["por_imagem"]])
res["geral"] = dict(mediana_mm=float(np.median(todos)), p90_mm=float(np.percentile(todos, 90)),
                    base_mediana_mm=float(np.median(base)))
print("GERAL:", res["geral"])
json.dump(res, open(a.saida, "w"), indent=1)
