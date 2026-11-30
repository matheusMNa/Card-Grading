"""Gera as folhas de conferencia das medidas de borda e a planilha de marcacao.

Para cada carta medida: miniatura da carta retificada + os 4 trechos de borda ampliados
(esquerda, direita, superior, inferior), cada um com a borda externa a esquerda do
trecho. Linha azul = borda externa; linha vermelha = borda interna detectada.

Uso: python3 folhas_conferencia.py medidas_v3_ocr.csv <pasta DATASET_V3> <saida>
Saidas: <saida>/folhas_conferencia.pdf e <saida>/conferencia.xlsx (e .csv)
"""
import sys, os
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import openpyxl
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.styles import Font, PatternFill

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "medida"))
from detectar_amarelo import cantos
import medir_borda as mb
mb.EXT_SO_B = True; mb.JANELA_EXT = 0.5      # v2: cantos refinados + borda externa por b*

PPM, ZOOM = 12.0, 2
med, raiz, saida = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(saida, exist_ok=True)
M = pd.read_csv(med)
M["id"] = range(len(M))
LISTA = len(sys.argv) > 4                   # lista opcional "id [tipo]" por linha: mantem numeracao e ordem do arquivo
if LISTA:
    linhas = [l.split(None, 1) for l in open(sys.argv[4]) if l.strip()]
    ordem = {int(x[0]): i for i, x in enumerate(linhas)}
    tipo = {int(x[0]): (x[1].strip() if len(x) > 1 else "") for x in linhas}
    M = M[M.id.isin(ordem)].copy()
    M["tipo"] = M.id.map(tipo)
M = M[M.detectou.astype(bool) & M.rho_F.notna()].copy()
if LISTA:
    M = M.sort_values("id", key=lambda s: s.map(ordem))
else:
    M["ordem_fonte"] = (M.fonte != "pwcc").astype(int)                 # PWCC primeiro
    M = M.sort_values(["ordem_fonte", "nota", "id"], ascending=[True, False, True])


def orientar(R, lado):
    return {"esq": R, "dir": R[:, ::-1], "sup": np.transpose(R, (1, 0, 2)),
            "inf": np.transpose(R, (1, 0, 2))[:, ::-1]}[lado]


def trecho(R, lado, linha):
    t, w, ext, p = linha
    O = orientar(R, lado).copy()
    m = mb.M * PPM
    comp = O.shape[0] - 2 * m
    r0, r1 = int(m + 0.4 * comp), int(m + 0.6 * comp)
    prof = int((mb.M + 6.0) * PPM)
    S = np.ascontiguousarray(O[r0:r1, :prof])
    S = cv2.resize(S, None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_NEAREST)
    e = float(np.median(ext))
    for k in range(S.shape[0]):
        tt = ((r0 + k / ZOOM) - m) / comp
        xi = (e + np.polyval(p, tt) * PPM) * ZOOM
        cv2.circle(S, (int(xi), k), 1, (0, 0, 255), -1)
    cv2.line(S, (int(e * ZOOM), 0), (int(e * ZOOM), S.shape[0] - 1), (255, 80, 0), 1)
    cab = np.full((18, S.shape[1], 3), 255, np.uint8)
    cv2.putText(cab, {"esq": "esq", "dir": "dir", "sup": "sup", "inf": "inf"}[lado], (4, 13), 0, 0.45, (0, 0, 0), 1)
    return np.vstack([cab, S])


def ficha(r):
    img = cv2.imread(f"{raiz}/{r.arquivo}")
    q = cantos(img)
    out, R, lin = mb.processar(img, q, r.kappa, PPM)
    tiras = [trecho(R, l, lin[l]) for l in ("esq", "dir", "sup", "inf")]
    h = max(x.shape[0] for x in tiras)
    tiras = [cv2.copyMakeBorder(x, 0, h - x.shape[0], 0, 6, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for x in tiras]
    mini = cv2.resize(R, (int(h * R.shape[1] / R.shape[0]), h), interpolation=cv2.INTER_AREA)
    corpo = np.hstack([mini, np.full((h, 8, 3), 255, np.uint8)] + tiras)
    cab = np.full((26, corpo.shape[1], 3), 235, np.uint8)
    cv2.putText(cab, f"#{r.id:03d}   PSA {int(r.nota)}   fonte {r.fonte}   rho = {r.rho_F:.3f}   (v2)" + (f"   [{r.tipo}]" if LISTA and r.tipo else ""),
                (6, 18), 0, 0.55, (0, 0, 0), 1)
    return np.vstack([cab, corpo])


fichas = []
for _, r in M.iterrows():
    try:
        fichas.append(ficha(r))
    except Exception as e:
        print("falhou", r.id, e)
# paginas: 2 fichas por linha, 4 linhas
W = max(f.shape[1] for f in fichas); H = max(f.shape[0] for f in fichas)
fichas = [cv2.copyMakeBorder(f, 0, H - f.shape[0] + 10, 0, W - f.shape[1] + 10, cv2.BORDER_CONSTANT,
                             value=(255, 255, 255)) for f in fichas]
paginas = []
for i in range(0, len(fichas), 8):
    bloco = fichas[i:i + 8] + [np.full_like(fichas[0], 255)] * (8 - len(fichas[i:i + 8]))
    pag = np.vstack([np.hstack(bloco[j:j + 2]) for j in range(0, 8, 2)])
    paginas.append(Image.fromarray(cv2.cvtColor(pag, cv2.COLOR_BGR2RGB)))
paginas[0].save(f"{saida}/folhas_conferencia.pdf", save_all=True, append_images=paginas[1:], resolution=110)

# planilha de marcacao, na mesma ordem das folhas
T = M[["id", "nota", "fonte", "rho_F", "arquivo"] + (["tipo"] if LISTA else [])].copy()
T["rho_F"] = T.rho_F.round(3)
T["veredito"] = ""; T["lado_com_erro"] = ""; T["duplicata_de"] = ""; T["observacao"] = ""
T.to_csv(f"{saida}/conferencia.csv", index=False)
wb = openpyxl.Workbook(); ws = wb.active; ws.title = "conferencia"
cols = list(T.columns); ws.append(cols)
for row in T.itertuples(index=False):
    ws.append(list(row))
for c in range(1, len(cols) + 1):
    ws.cell(1, c).font = Font(bold=True); ws.cell(1, c).fill = PatternFill("solid", fgColor="F3F3F3")
ws.freeze_panes = "A2"
n = len(T) + 1
from openpyxl.utils import get_column_letter as _L
for col, ops in ((_L(cols.index("veredito") + 1), "ok,erro,fora"), (_L(cols.index("lado_com_erro") + 1), "esq,dir,sup,inf,varios")):
    dv = DataValidation(type="list", formula1=f'"{ops}"', allow_blank=True)
    ws.add_data_validation(dv); dv.add(f"{col}2:{col}{n}")
for col, w in zip("ABCDEFGHIJ", (6, 6, 10, 8, 40, *((22,) if LISTA else ()), 10, 14, 13, 40)):
    ws.column_dimensions[col].width = w
wb.save(f"{saida}/conferencia.xlsx")
print(f"{len(fichas)} cartas, {len(paginas)} paginas; PWCC: {(M.fonte == 'pwcc').sum()}")
