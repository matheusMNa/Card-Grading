"""Incorpora a conferencia humana das bordas (conferencia.xlsx preenchida) e reajusta tau_10.

Uso:
  python incorporar_conferencia.py conferencia.xlsx medidas_v3_ocr.csv [--boot 1000]

Le os vereditos (ok / erro / fora), junta com as medidas pelo arquivo, e:
  1. relata a fracao aceita por fonte e nota (validacao da medida);
  2. ajusta, para 10 vs 9, o modelo do elo mais fraco com lapso
       P(10 | rho, g>=9) = (1-eps) r Phi((tau-rho)/s) / Phi((0.60-rho)/s) + eps r
     com s = max(sig_F, 0.005) por carta, em tres conjuntos:
       todas as medidas | so as conferidas como ok | so ok da fonte pwcc
     com IC por bootstrap;
  3. grava medidas_conferidas.csv (as medidas com o veredito) para os passos seguintes.
Linhas com duplicata_de preenchida saem do ajuste (a duplicata, nao o original).
"""
import argparse, sys
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

LIM9 = 0.60          # limiar PSA 9, frente


def nll(p, rho, s, y):
    tau, logit_eps, logit_r = p
    eps, r = 1 / (1 + np.exp(-logit_eps)), 1 / (1 + np.exp(-logit_r))
    num = norm.cdf((tau - rho) / s)
    den = np.clip(norm.cdf((LIM9 - rho) / s), 1e-12, None)
    q = np.clip((1 - eps) * r * np.clip(num / den, 0, 1) + eps * r, 1e-9, 1 - 1e-9)
    return -np.sum(y * np.log(q) + (1 - y) * np.log(1 - q))


def ajustar(d):
    rho, s, y = d.rho_F.values, np.maximum(d.sig_F.fillna(0.0125).values, 0.005), (d.nota == 10).astype(float).values
    melhor = None
    for t0 in (0.53, 0.55, 0.57, 0.59):
        r = minimize(nll, [t0, -2.0, 1.0], args=(rho, s, y), method="L-BFGS-B",
                     bounds=[(0.50, LIM9), (-8, 3), (-5, 6)])
        if melhor is None or r.fun < melhor.fun:
            melhor = r
    tau, le, lr = melhor.x
    return tau, 1 / (1 + np.exp(-le)), 1 / (1 + np.exp(-lr))


def relatar(nome, d, B, rng):
    if d.nota.nunique() < 2 or len(d) < 10:
        print(f"{nome}: dados insuficientes (n={len(d)})"); return None
    tau, eps, r = ajustar(d)
    bs = []
    for _ in range(B):
        bs.append(ajustar(d.iloc[rng.integers(0, len(d), len(d))])[0])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f"{nome:28s} n={len(d):4d} (10:{(d.nota == 10).sum()}, 9:{(d.nota == 9).sum()})  "
          f"tau_10={tau:.3f} [IC95 {lo:.3f}, {hi:.3f}]  lapso={eps:.2f}  r={r:.2f}  "
          f"viol. PSA10 (rho>0.55)={(d[d.nota == 10].rho_F > 0.55).mean():.0%}")
    return dict(conjunto=nome, n=len(d), tau=tau, ic_lo=lo, ic_hi=hi, lapso=eps, r=r)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("conferencia"); ap.add_argument("medidas")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--v3", "--curta", dest="revisao", nargs="*", default=[],
                    help="planilha(s) conferidas sobre a medida v2 (v3 ou curta); seus vereditos substituem os da v1")
    a = ap.parse_args()
    c = pd.read_excel(a.conferencia) if a.conferencia.endswith("xlsx") else pd.read_csv(a.conferencia)
    m = pd.read_csv(a.medidas)
    c["veredito"] = c.veredito.fillna("").astype(str).str.strip().str.lower().replace({"nan": "", "none": ""})
    d = m.merge(c[["arquivo", "veredito", "lado_com_erro", "duplicata_de", "observacao"]], on="arquivo", how="inner")
    if "rho_F_v1" in d and "rho_F_v2" in d:
        mudou = (d.rho_F_v2 - d.rho_F_v1).abs() > 0.02
        d["veredito_v1"] = d.veredito
        cv = d[d.veredito.isin(["ok", "erro"])]
        if len(cv):
            m_ = mudou[cv.index]
            print(f"validacao da correcao: 'erro' na v1 entre cartas que a v2 mudou > 0,02: "
                  f"{(cv.veredito[m_] == 'erro').mean():.0%} de {m_.sum()}; entre as que nao mudaram: "
                  f"{(cv.veredito[~m_] == 'erro').mean():.0%} de {(~m_).sum()}")
        d.loc[mudou, "veredito"] = ""            # o veredito da v1 nao vale onde a medida mudou > 0,02
        print(f"{mudou.sum()} cartas mudaram > 0,02 da v1 para a v2: veredito da v1 descartado nelas")
    for arq in a.revisao:
        c2 = pd.read_excel(arq) if arq.endswith("xlsx") else pd.read_csv(arq)
        c2["veredito"] = c2.veredito.fillna("").astype(str).str.strip().str.lower()
        c2 = c2[c2.veredito != ""]
        idx = d.arquivo.isin(c2.arquivo)
        for col in ("veredito", "lado_com_erro", "duplicata_de", "observacao"):
            if col in c2:
                d.loc[idx, col] = d.loc[idx, "arquivo"].map(dict(zip(c2.arquivo, c2[col])))
        print(f"{arq}: {idx.sum()} vereditos sobre a v2 aplicados")
    print(f"{len(c)} linhas na conferencia, {len(d)} casadas com as medidas")
    nao = (d.veredito == "").sum()
    if nao:
        print(f"ATENCAO: {nao} cartas sem veredito (ficam fora do conjunto 'ok')")

    print("\nvereditos por fonte e nota:")
    print(pd.crosstab([d.fonte, d.nota], d.veredito.replace("", "(vazio)"), margins=True))
    conf = d[d.veredito.isin(["ok", "erro"])]
    if len(conf):
        print(f"\nfracao aceita entre as conferidas (ok / (ok+erro)): {(conf.veredito == 'ok').mean():.1%} de {len(conf)}")
        print("por nota:", conf.groupby("nota").veredito.apply(lambda v: f"{(v == 'ok').mean():.0%} de {len(v)}").to_dict())
        e = d[d.veredito == "erro"].lado_com_erro.fillna("(nao indicado)")
        if len(e):
            print("lado com erro:", e.value_counts().to_dict())

    d.to_csv("medidas_conferidas.csv", index=False)
    base = d[d.nota.isin([9, 10]) & d.rho_F.notna() & d.duplicata_de.isna()]
    for c in ("japones", "eletrico"):          # fora do escopo (layout japones; carta eletrica amarela)
        if c in base:
            base = base[~base[c].fillna(False).astype(bool)]
    rng = np.random.default_rng(0)
    print(f"\najuste 10 vs 9 (bootstrap B={a.boot}):")
    res = [relatar("todas as medidas", base, a.boot, rng),
           relatar("so conferidas ok", base[base.veredito == "ok"], a.boot, rng),
           relatar("so ok, fonte pwcc", base[(base.veredito == "ok") & (base.fonte == "pwcc")], a.boot, rng)]
    pd.DataFrame([r for r in res if r]).to_csv("tau_conferencia.csv", index=False)
    print("\ngravado: medidas_conferidas.csv, tau_conferencia.csv")
