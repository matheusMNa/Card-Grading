"""Prepara os tensores de treino a partir do export do Roboflow e do manifesto.

Gera:
  cartas.npz  : carta retificada pelos 4 cantos anotados (H=448, W=320, ~5,1 px/mm),
                sem o rotulo do slab; nota (y = 1 se PSA 10), grupo, fold.
  rotulos.npz : regiao acima da carta (onde fica o rotulo do slab), para o teste
                de atalho V7.
  cantos.npz  : imagem inteira em letterbox 512x512 + os 4 cantos em pixels dessa
                imagem, escala e deslocamento para voltar ao original, kappa.
Folds: 5, agrupados por grupo de duplicata (mesma carta) e estratificados pela nota.

Uso: python3 preparar.py manifesto.csv <pasta_do_export> [saida_dir]
"""
import sys, os
import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

CW, CH = 63.0, 88.0
HC, WC = 448, 320          # carta retificada
S = 512                    # letterbox da imagem inteira


def homografia_mm_para_img(k):
    src = np.float32([[0, 0], [CW, 0], [CW, CH], [0, CH]])
    return cv2.getPerspectiveTransform(src, k.astype(np.float32))


def recorte_mm(img, k, x0, x1, y0, y1, ppm):
    """Amostra a regiao [x0,x1] x [y0,y1] (mm, no plano da carta) com ppm px/mm."""
    Hmi = homografia_mm_para_img(k)
    W, H = int(round((x1 - x0) * ppm)), int(round((y1 - y0) * ppm))
    A = np.array([[1 / ppm, 0, x0], [0, 1 / ppm, y0], [0, 0, 1]])   # pixel de saida -> mm
    M = Hmi @ A                                                       # pixel de saida -> imagem
    return cv2.warpPerspective(img, M, (W, H), flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_REPLICATE)


def letterbox(img):
    h, w = img.shape[:2]
    s = S / max(h, w)
    r = cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
    out = np.zeros((S, S, 3), np.uint8)
    oy, ox = (S - r.shape[0]) // 2, (S - r.shape[1]) // 2
    out[oy:oy + r.shape[0], ox:ox + r.shape[1]] = r
    return out, s, ox, oy


if __name__ == "__main__":
    man, raiz = sys.argv[1], sys.argv[2]
    out = sys.argv[3] if len(sys.argv) > 3 else "."
    os.makedirs(out, exist_ok=True)
    df = pd.read_csv(man)
    y = (df.nota == 10).astype(int).values
    grupos = df.grupo_dup.values
    fold = np.zeros(len(df), int)
    for f, (_, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(df, y, grupos)):
        fold[te] = f
    cartas, rot, imgs, kps, esc = [], [], [], [], []
    for _, r in df.iterrows():
        k = np.array([list(map(float, p.split(","))) for p in r.k.split(";")])
        img = cv2.imread(f"{raiz}/{r.arquivo}")
        cartas.append(recorte_mm(img, k, 0, CW, 0, CH, HC / CH))
        rot.append(recorte_mm(img, k, -5, CW + 5, -32, -2, 4.0))
        lb, s, ox, oy = letterbox(img)
        imgs.append(lb); kps.append(k * s + [ox, oy]); esc.append((s, ox, oy))
    np.savez_compressed(f"{out}/cartas.npz", x=np.stack(cartas), y=y, grupo=grupos, fold=fold,
                        arquivo=df.arquivo.values, kappa=df.kappa.values)
    np.savez_compressed(f"{out}/rotulos.npz", x=np.stack(rot), y=y, grupo=grupos, fold=fold)
    np.savez_compressed(f"{out}/cantos.npz", x=np.stack(imgs), kp=np.stack(kps).astype(np.float32),
                        esc=np.array(esc, np.float32), kappa=df.kappa.values, grupo=grupos, fold=fold, y=y)
    print("folds:", pd.crosstab(fold, y).to_dict())
    print("salvo em", out)
