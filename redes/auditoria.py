"""V1: auditoria do export do Roboflow (COCO com 4 pontos-chave por carta).

Gera manifesto.csv com uma linha por imagem:
  split, arquivo, nome_original, nota (das etiquetas), largura/altura da imagem,
  largura e altura da carta em pixels (media dos lados opostos do quadrilatero),
  kappa (px/mm, media de largura/63 e altura/88), razao de aspecto anotada,
  hash perceptual (pHash 64 bits) da carta retificada, grupo de duplicatas.

Uso: python3 auditoria.py <pasta_do_export> <saida.csv>
"""
import sys, json, re
import cv2
import numpy as np
import pandas as pd

CW, CH = 63.0, 88.0


def carregar(raiz):
    rows = []
    for sp in ("train", "valid", "test"):
        d = json.load(open(f"{raiz}/{sp}/_annotations.coco.json"))
        A = {a["image_id"]: a for a in d["annotations"]}
        for im in d["images"]:
            a = A.get(im["id"])
            if a is None:
                continue
            k = np.array(a["keypoints"], float).reshape(-1, 3)[:, :2]  # TL, TR, BR, BL
            tags = im.get("extra", {}).get("user_tags", [])
            nota = next((int(t[3:]) for t in tags if re.fullmatch(r"psa\d+", t)), None)
            rows.append(dict(split=sp, arquivo=f"{sp}/{im['file_name']}",
                             nome=im.get("extra", {}).get("name", im["file_name"]),
                             nota=nota, w=im["width"], h=im["height"], k=k))
    return rows


def lados(k):
    s = [np.linalg.norm(k[(i + 1) % 4] - k[i]) for i in range(4)]
    return 0.5 * (s[0] + s[2]), 0.5 * (s[1] + s[3])   # largura, altura


def retificar(img, k, ppm=10.0):
    W, H = int(CW * ppm), int(CH * ppm)
    dst = np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]])
    M = cv2.getPerspectiveTransform(k.astype(np.float32), dst)
    return cv2.warpPerspective(img, M, (W, H), flags=cv2.INTER_AREA)


def phash(img):
    g = cv2.cvtColor(cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
    c = cv2.dct(g)[:8, :8].flatten()
    return (c > np.median(c[1:])).astype(np.uint8)


def meta_nome(nome):
    n = nome.lower()
    ano = re.match(r"(19|20)\d\d", n)
    return dict(ano=int(ano.group(0)) if ano else None,
                japones=bool(re.search(r"\bjpn\b|-jpn-|japan", n)),
                full_art_no_nome=bool(re.search(r"full-art|-fa-|secret|-sir-|special-illustration", n)))


if __name__ == "__main__":
    raiz, saida = sys.argv[1], sys.argv[2]
    rows = carregar(raiz)
    hashes = []
    for r in rows:
        img = cv2.imread(f"{raiz}/{r['arquivo']}")
        lw, lh = lados(r["k"])
        r.update(carta_w_px=lw, carta_h_px=lh, aspecto=lw / lh,
                 kappa=0.5 * (lw / CW + lh / CH), **meta_nome(r["nome"]))
        hashes.append(phash(retificar(img, r["k"], ppm=4)))
    H = np.array(hashes)
    dist = (H[:, None, :] != H[None, :, :]).sum(-1)
    # grupos de duplicatas: componentes conexas com distancia de Hamming <= 6
    grupo = list(range(len(rows)))
    def raiz_de(i):
        while grupo[i] != i:
            grupo[i] = grupo[grupo[i]]; i = grupo[i]
        return i
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            if dist[i, j] <= 6:
                grupo[raiz_de(i)] = raiz_de(j)
    for i, r in enumerate(rows):
        r["grupo_dup"] = raiz_de(i)
        r["phash"] = "".join(map(str, H[i]))
        r["k"] = ";".join(f"{x:.1f},{y:.1f}" for x, y in r["k"])
    df = pd.DataFrame(rows)
    df.to_csv(saida, index=False)

    print(f"imagens: {len(df)}  | notas: {df.nota.value_counts().to_dict()}")
    print(f"kappa (px/mm): mediana {df.kappa.median():.1f}, quartis {df.kappa.quantile(.25):.1f}-{df.kappa.quantile(.75):.1f}, "
          f">=10: {(df.kappa >= 10).sum()}, >=5: {(df.kappa >= 5).sum()}")
    print(f"aspecto anotado (63/88 = {CW/CH:.3f}): mediana {df.aspecto.median():.3f}, "
          f"fora de +-5%: {((df.aspecto/(CW/CH) - 1).abs() > .05).sum()}")
    g = df.groupby("grupo_dup")
    dups = [x for _, x in g if len(x) > 1]
    print(f"grupos com duplicatas: {len(dups)} ({sum(len(x) for x in dups)} imagens)")
    vaz = [x for x in dups if x.split.nunique() > 1]
    print(f"grupos duplicados que cruzam divisoes (vazamento): {len(vaz)}")
    for x in dups[:15]:
        print("   ", list(zip(x.split, x.nome.str[:40], x.nota)))
    print(f"japones (pelo nome): {df.japones.sum()} | ano no nome: {df.ano.notna().sum()}")
