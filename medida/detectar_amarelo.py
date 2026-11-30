"""Detecta a carta WOTC (borda amarela) numa foto de slab e devolve os 4 cantos.
Mascara de amarelo em Lab (b* alto, L medio-alto), fechamento morfologico, maior
componente, casco convexo, quadrilatero por approxPolyDP; aceita so se a razao de
aspecto estiver a 6% de 63/88.

v2 (refinar=True, padrao): os vertices do approxPolyDP caem no arco dos cantos
arredondados, e as arestas entre eles ficam ~1 mm para dentro da carta. Agora cada lado
e reajustado (cv2.fitLine) so com os pontos do contorno no trecho reto (20%-80% da aresta),
e os cantos viram as intersecoes das quatro retas (cantos virtuais do retangulo)."""
import cv2, numpy as np

def ordenar(q):
    c = q.mean(0); a = np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]); q = q[np.argsort(a)]
    return np.roll(q, -np.argmin(q.sum(1)), axis=0)

def cantos(img, refinar=True):
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (0, 0), 1.5), cv2.COLOR_BGR2LAB)
    L, b = lab[..., 0].astype(int), lab[..., 2].astype(int)
    m = ((b > 150) & (L > 110)).astype(np.uint8) * 255
    k = max(5, int(0.02 * max(img.shape[:2])))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    n, lab_cc, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2: return None
    i = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])
    cs, _ = cv2.findContours((lab_cc == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cont = max(cs, key=cv2.contourArea)
    h = cv2.convexHull(cont); per = cv2.arcLength(h, True)
    for eps in np.linspace(0.005, 0.06, 40):
        ap = cv2.approxPolyDP(h, eps * per, True)
        if len(ap) == 4: break
    else:
        return None
    q = ordenar(ap.reshape(4, 2).astype(float))
    s = [np.linalg.norm(q[(j + 1) % 4] - q[j]) for j in range(4)]
    asp = (s[0] + s[2]) / (s[1] + s[3])
    if abs(asp / (63 / 88) - 1) > 0.06: return None
    return _refinar(q, cont) if refinar else q


def _refinar(q, cont):
    """reta por lado com os pontos do trecho reto; cantos = intersecoes"""
    P = cont.reshape(-1, 2).astype(float)
    retas = []
    for j in range(4):
        a, b = q[j], q[(j + 1) % 4]
        d = b - a; L = np.linalg.norm(d); u = d / L; nrm = np.array([-u[1], u[0]])
        t = (P - a) @ u / L; dist = np.abs((P - a) @ nrm)
        sel = P[(t > 0.2) & (t < 0.8) & (dist < 0.03 * L)]
        if len(sel) < 10:
            return q
        vx, vy, x0, y0 = cv2.fitLine(sel.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        retas.append((np.array([x0, y0]), np.array([vx, vy])))
    out = []
    for j in range(4):
        (p1, d1), (p2, d2) = retas[j - 1], retas[j]       # lado anterior e lado atual se cruzam no canto j
        A = np.array([d1, -d2]).T
        try:
            s1, _ = np.linalg.solve(A, p2 - p1)
        except np.linalg.LinAlgError:
            return q
        out.append(p1 + s1 * d1)
    out = np.array(out)
    return out if np.abs(out - q).max() < 0.05 * np.linalg.norm(q[2] - q[0]) else q
