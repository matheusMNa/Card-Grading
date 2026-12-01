"""Prepara os tensores da Rede 2 a partir da medicao da Fanatics (D07, D16, D20).

Entrada: medidas_fanatics.csv (saida de medida/medir_coleta.py) e as pastas de coleta (para o campo
`holo` do registros.jsonl, que entra na identidade da carta).

Conjuntos:
  treino : trios completos (notas 10, 9 e 8, um lote cada) em que os TRES lotes sao /weekly/ e foram
           medidos. Identidade da carta = (carta, colecao, edicao, holo, numero) do campo `meta`, a mesma de
           `coleta/resumo_coleta.py --chave titulo`.
  atalho : lotes /fixed/ medidos (qualquer carta). Ficam FORA do treino e servem de teste de atalho:
           o tipo de URL esta concentrado na nota 10 e a foto e mais escura (D20).
  buy-now e premier sao descartados.

Cada carta e retificada pelos 4 cantos da medicao (homografia, mesma geometria de medir_borda.py), com
margem de 1,5 mm e PPM px/mm (padrao 10, o que da 660 x 910 px). O recorte vai de 1,5 mm fora da carta ate
1,5 mm fora do outro lado, entao o rotulo do slab (acima da carta) NAO entra. Confira em qa_recorte/.

Saidas em <saida>/: cartas.npz (x uint8 BGR, lote), manifesto.csv (uma linha por carta de x, na mesma ordem,
com nota, tipo, chave, conjunto, fold e as colunas geometricas da medicao), qa_recorte/*.jpg.
Folds: 5, por carta (chave), atribuidos por permutacao com semente 0; cada carta tem um lote de cada nota,
entao os folds ficam balanceados por construcao. Os lotes `atalho` tem fold = -1.

Uso (a partir da pasta de dados, ex. ~/pokemon):
  python3 preparar_fanatics.py medidas_fanatics.csv coleta_local coleta_cluster --saida dados_fanatics --ppm 10
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "medida"))
import medir_borda as mb  # noqa: E402  (so para retificar_com_margem: mesma geometria da medida)

COLS_GEO = ["kappa", "rho_LR", "rho_TB", "rho_F", "sig_F", "w_esq", "w_dir", "w_sup", "w_inf",
            "mad_esq", "mad_dir", "mad_sup", "mad_inf", "inclin_esq", "inclin_dir", "inclin_sup", "inclin_inf"]


def retificar(args):
    arq, cantos, ppm = args
    img = cv2.imread(arq)
    if img is None:
        return None
    k = np.array([[float(v) for v in p.split(",")] for p in cantos.split(";")])
    return mb.retificar_com_margem(img, k, ppm)


def meta_por_lote(pastas):
    meta = {}
    for p in pastas:
        for linha in open(f"{p}/registros.jsonl"):
            r = json.loads(linha)
            if r.get("aceito") and r["lote"] not in meta:
                meta[r["lote"]] = r["meta"]
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("medidas")
    ap.add_argument("pastas", nargs="+")
    ap.add_argument("--saida", default="dados_fanatics")
    ap.add_argument("--ppm", type=float, default=10.0)
    ap.add_argument("--proc", type=int, default=os.cpu_count())
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--semente", type=int, default=0)
    ap.add_argument("--qa-n", type=int, default=12)
    a = ap.parse_args()

    d = pd.read_csv(a.medidas)
    d = d[d.falhou.isna()].copy()
    meta = meta_por_lote(a.pastas)
    d["tipo"] = d.url.str.extract(r"fanaticscollect\.com/([^/]+)/")[0]
    d["chave"] = [
        "|".join(str(meta[l][c]) for c in ("carta", "colecao", "edicao", "holo", "numero")) for l in d.lote]
    print(f"{len(d)} lotes medidos; por tipo: {d.tipo.value_counts().to_dict()}")

    fraco = d[d.tipo == "weekly"]
    notas_por_chave = fraco.groupby("chave").nota.nunique()
    cheias = notas_por_chave[notas_por_chave == 3].index
    tr = fraco[fraco.chave.isin(cheias)].copy()
    assert tr.groupby(["chave", "nota"]).size().max() == 1, "carta com mais de um lote na mesma nota"
    tr["conjunto"] = "treino"
    at = d[d.tipo == "fixed"].copy()
    at["conjunto"] = "atalho"
    print(f"treino: {tr.chave.nunique()} trios, {len(tr)} lotes; atalho (fixed): {len(at)} lotes, "
          f"por nota {at.nota.value_counts().sort_index(ascending=False).to_dict()}")

    rng = np.random.default_rng(a.semente)
    chaves = np.array(sorted(tr.chave.unique()))
    ordem = rng.permutation(len(chaves))
    fold_de = {chaves[i]: int(pos % a.folds) for pos, i in enumerate(ordem)}
    tr["fold"] = tr.chave.map(fold_de)
    at["fold"] = -1
    m = pd.concat([tr, at], ignore_index=True)

    with Pool(a.proc) as pool:
        imgs = pool.map(retificar, [(r.arquivo, r.cantos, a.ppm) for r in m.itertuples()], chunksize=4)
    falta = [i for i, x in enumerate(imgs) if x is None]
    if falta:
        sys.exit(f"nao li {len(falta)} imagens, por exemplo {m.arquivo.iloc[falta[0]]}")
    x = np.stack(imgs)
    print("x:", x.shape, x.dtype, f"{x.nbytes / 1e9:.2f} GB")

    os.makedirs(a.saida, exist_ok=True)
    np.savez(f"{a.saida}/cartas.npz", x=x, lote=np.array(m.lote.tolist(), dtype="U"))   # dtype U: sem pickle (pandas 3)
    cols = ["lote", "nota", "tipo", "chave", "conjunto", "fold", "carta", "colecao", "numero", "url"] + COLS_GEO
    m[cols].to_csv(f"{a.saida}/manifesto.csv", index=False)

    os.makedirs(f"{a.saida}/qa_recorte", exist_ok=True)
    for i in np.random.default_rng(1).choice(len(m), min(a.qa_n, len(m)), replace=False):
        cv2.imwrite(f"{a.saida}/qa_recorte/{m.lote.iloc[i]}_nota{int(m.nota.iloc[i])}.jpg", x[i],
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"gravado em {a.saida}/: cartas.npz, manifesto.csv, qa_recorte/")


if __name__ == "__main__":
    main()
