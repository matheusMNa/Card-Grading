"""Mede a centralizacao (rho) nas frentes baixadas por coleta/coleta_leiloes.py, em paralelo.

Uso:
  python medida/medir_coleta.py coleta_local coleta_cluster --saida medidas_fanatics.csv --proc 16 [--qa qa_fanatics]

Para cada lote aceito (registros.jsonl de cada pasta): detecta os cantos da borda amarela
(detectar_amarelo, v2), retifica e mede as quatro bordas (medir_borda, borda externa pelo b*).
kappa (px/mm) vem dos proprios cantos. Grava uma linha por lote com nota, carta, colecao,
URL e as medidas; lotes que falham ficam com a coluna `falhou` preenchida.
"""
import argparse, json, os, sys
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from detectar_amarelo import cantos          # noqa: E402
import medir_borda as mb                     # noqa: E402

mb.EXT_SO_B = True; mb.JANELA_EXT = 0.5      # v2
PPM = 12.0
QA = None


def medir(rec):
    base = dict(lote=rec["lote"], nota=rec["meta"]["nota"], carta=rec["meta"]["carta"],
                colecao=rec["meta"]["colecao"], edicao=rec["meta"]["edicao"], numero=rec["meta"]["numero"],
                arquivo=rec["arquivos"][0], verso=rec["arquivos"][1] if len(rec["arquivos"]) > 1 else None,
                url=rec["url"], titulo=rec["titulo"])
    img = cv2.imread(rec["arquivos"][0])
    if img is None:
        return {**base, "falhou": "leitura"}
    k = cantos(img)
    if k is None:
        return {**base, "falhou": "cantos"}
    k = np.asarray(k, float)
    larg = (np.linalg.norm(k[1] - k[0]) + np.linalg.norm(k[2] - k[3])) / 2
    alt = (np.linalg.norm(k[3] - k[0]) + np.linalg.norm(k[2] - k[1])) / 2
    kappa = (larg / 63 + alt / 88) / 2
    try:
        out, R, linhas = mb.processar(img, k, kappa, PPM)
    except Exception as e:
        return {**base, "kappa": kappa, "falhou": f"borda: {e}"}
    if out is None or "rho_F" not in out:
        return {**base, "kappa": kappa, "falhou": "borda", **(out or {})}
    if QA:
        cv2.imwrite(f"{QA}/{rec['lote']}.jpg",
                    mb.desenhar(R, out, linhas, PPM, f"{rec['lote']} PSA {base['nota']} rho_F={out['rho_F']:.3f}"))
    return {**base, "kappa": kappa, "cantos": ";".join(f"{x:.1f},{y:.1f}" for x, y in k), **out}


def init(qa):
    global QA
    QA = qa
    cv2.setNumThreads(1)



def ler_lotes(pastas):
    """Lotes aceitos de todas as pastas, sem duplicatas.

    Jobs que escrevem na mesma pasta ao mesmo tempo podem repetir um registro (mesma URL, mesmo id de lote).
    Repeticoes identicas contam uma vez. Se o mesmo id de lote aparecer com URLs diferentes, a imagem em disco
    pode ser de qualquer uma delas, entao o lote inteiro e excluido.
    Devolve (lotes, n_registros_duplicados_removidos, ids_em_conflito)."""
    todos = []
    for p in pastas:
        for l in open(f"{p}/registros.jsonl"):
            r = json.loads(l)
            if r.get("aceito"):
                todos.append(r)
    por_lote = {}
    for r in todos:
        por_lote.setdefault(r["lote"], []).append(r)
    recs, conflito, n_dup = [], [], 0
    for lote, rs in por_lote.items():
        if len({x["url"] for x in rs}) > 1:
            conflito.append(lote)
        else:
            recs.append(rs[0])
            n_dup += len(rs) - 1
    return recs, n_dup, sorted(conflito)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pastas", nargs="+", help="pastas de saida do coleta_leiloes.py")
    ap.add_argument("--saida", default="medidas_fanatics.csv")
    ap.add_argument("--proc", type=int, default=os.cpu_count())
    ap.add_argument("--qa", default=None, help="pasta para as figuras de conferencia (opcional)")
    a = ap.parse_args()
    if a.qa:
        os.makedirs(a.qa, exist_ok=True)
    recs, n_dup, conflito = ler_lotes(a.pastas)
    print(f"{len(recs)} lotes aceitos em {len(a.pastas)} pasta(s); {n_dup} registros duplicados removidos; "
          f"{len(conflito)} lotes com URLs diferentes sob o mesmo id excluidos {conflito[:10]}; {a.proc} processos", flush=True)
    with Pool(a.proc, initializer=init, initargs=(a.qa,)) as pool:
        res = []
        for i, r in enumerate(pool.imap_unordered(medir, recs, chunksize=4), 1):
            res.append(r)
            if i % 100 == 0:
                print(f"  {i}/{len(recs)}", flush=True)
    d = pd.DataFrame(res).sort_values("lote")
    d.to_csv(a.saida, index=False)
    ok = d.falhou.isna() if "falhou" in d else pd.Series(True, index=d.index)
    print(f"medidos: {ok.sum()} de {len(d)}; falhas: {d.falhou.value_counts().to_dict() if 'falhou' in d else {}}")
    lim = {10: 0.55, 9: 0.60, 8: 0.65}
    for n in sorted(d.nota.unique(), reverse=True):
        s = d[ok & (d.nota == n)]
        if len(s):
            print(f"PSA {int(n)}: n={len(s)}, rho_F mediano {s.rho_F.median():.3f}, "
                  f"acima do limiar PSA da nota ({lim.get(int(n), float('nan'))}): {(s.rho_F > lim.get(int(n), 9)).mean():.0%}")
    print(f"gravado: {a.saida}")
