"""Estimativa de tau_10 e AUC de rho_F na Fanatics (so CPU), bootstrap por carta.

Uso: python tau_fanatics.py manifesto.csv [--boot 1000] [--semente 0]
Reaproveita nll/ajustar do modelo do elo mais fraco (conferencia/incorporar_conferencia.py),
com o piso de sigma configuravel. Sensibilidade: sem lotes com borda fora de [2,3; 4,7] mm (D21).
"""
import argparse
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm, rankdata

LIM9 = 0.60


def nll(p, rho, s, y):
    tau, le, lr = p
    eps, r = 1/(1+np.exp(-le)), 1/(1+np.exp(-lr))
    num = norm.cdf((tau-rho)/s)
    den = np.clip(norm.cdf((LIM9-rho)/s), 1e-12, None)
    q = np.clip((1-eps)*r*np.clip(num/den, 0, 1)+eps*r, 1e-9, 1-1e-9)
    return -np.sum(y*np.log(q)+(1-y)*np.log(1-q))


def ajustar(d, piso):
    rho = d.rho_F.values
    s = np.maximum(d.sig_F.fillna(0.0125).values, piso)
    y = (d.nota == 10).astype(float).values
    best = None
    for t0 in (0.53, 0.55, 0.57, 0.59):
        r = minimize(nll, [t0, -2.0, 1.0], args=(rho, s, y), method="L-BFGS-B",
                     bounds=[(0.50, LIM9), (-8, 3), (-5, 6)])
        if best is None or r.fun < best.fun:
            best = r
    t, le, lr = best.x
    return t, 1/(1+np.exp(-le)), 1/(1+np.exp(-lr))


def auc_menor(a, b):
    """P(a < b) + 0,5 P(a = b): AUC de 'rho menor => nota maior' (a = nota maior)."""
    x = np.concatenate([a, b]); rk = rankdata(x)
    u = rk[len(a):].sum() - len(b)*(len(b)+1)/2   # U de b
    return u/(len(a)*len(b))


def pares(d, hi, lo):
    p = d[d.nota == hi][["chave", "rho_F"]].merge(d[d.nota == lo][["chave", "rho_F"]], on="chave", suffixes=("_hi", "_lo"))
    return p


def boot_cartas(d, rng):
    cs = d.chave.unique()
    sel = rng.choice(cs, len(cs))
    g = {c: x for c, x in d.groupby("chave")}
    return pd.concat([g[c] for c in sel], ignore_index=True)


def metricas(d):
    out = {}
    for hi, lo in ((10, 9), (10, 8), (9, 8)):
        out[f"AUC {hi}x{lo}"] = auc_menor(d[d.nota == hi].rho_F.values, d[d.nota == lo].rho_F.values)
        p = pares(d, hi, lo)
        out[f"P(rho {hi} < rho {lo}) intra-carta"] = (np.mean(p.rho_F_hi < p.rho_F_lo) if len(p) else np.nan)
        out[f"dif mediana rho ({lo}-{hi})"] = (p.rho_F_lo - p.rho_F_hi).median() if len(p) else np.nan
    return out


def ic(vals):
    return np.nanpercentile(vals, [2.5, 97.5])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("manifesto"); ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--semente", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.semente)
    m = pd.read_csv(a.manifesto)
    ws = ["w_esq", "w_dir", "w_sup", "w_inf"]
    m["borda_ok"] = m[ws].apply(lambda r: ((r >= 2.3) & (r <= 4.7)).all(), axis=1)
    print(f"lotes {len(m)}, cartas {m.chave.nunique()}, borda fora de [2,3;4,7]: {(~m.borda_ok).sum()}")
    conj = {
        "weekly (todos)": m[m.tipo == "weekly"],
        "weekly (borda ok)": m[(m.tipo == "weekly") & m.borda_ok],
        "weekly+fixed (todos)": m,
        "fixed": m[m.tipo == "fixed"],
    }
    for nome, d in conj.items():
        print(f"\n=== {nome}: n={len(d)}, cartas={d.chave.nunique()} ===")
        pt = metricas(d)
        bs = [metricas(boot_cartas(d, rng)) for _ in range(a.boot)]
        for k, v in pt.items():
            lo, hi = ic([b[k] for b in bs])
            print(f"  {k:36s} {v:6.3f} [IC95 {lo:6.3f}, {hi:6.3f}]")
        d109 = d[d.nota.isin([10, 9])]
        for piso in (0.005, 0.01):
            if d109.nota.nunique() < 2:
                continue
            t, e, r = ajustar(d109, piso)
            tb = []
            for _ in range(a.boot // 2):
                tb.append(ajustar(boot_cartas(d109, rng), piso)[0])
            lo, hi = ic(tb)
            na_fr = np.mean(np.array(tb) >= LIM9-1e-3), np.mean(np.array(tb) <= 0.50+1e-3)
            print(f"  tau_10 (piso s={piso}): {t:.3f} [IC95 {lo:.3f}, {hi:.3f}] lapso={e:.2f} r={r:.2f} "
                  f"| boot na fronteira sup {na_fr[0]:.0%}, inf {na_fr[1]:.0%} "
                  f"| viol. PSA10 (rho>0,55) {(d109[d109.nota==10].rho_F>0.55).mean():.0%}")
