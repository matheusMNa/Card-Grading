"""Filtra offline as URLs da Fanatics Collect (ex-PWCC) pelo slug, sem nenhuma requisicao.

Formato observado do slug:
  /weekly/<uuid>/<ano>-pokemon-[<idioma>-]<colecao>[-1st-edition|-shadowless][-holo]-<carta>-<num>-psa-<nota>[-5]-<rotulo>[-<qualif>]

Uso:
  python filtrar_urls.py teste/urls.txt --saida teste --notas 10,9 --por-nota 120
Gera:
  <saida>/urls_parseadas.csv   todas as URLs com os campos lidos e o motivo de exclusao
  <saida>/selecionadas.txt     amostra pareada por estrato (colecao x edicao x holo) entre as notas
e imprime as contagens.
"""
import argparse, csv, random, re, sys
from collections import Counter, defaultdict

from coleta_leiloes import COLECOES, ELETRICOS, TREINADORES

IDIOMAS = {"german", "dutch", "french", "italian", "spanish", "portuguese", "japanese",
           "korean", "chinese", "polish", "swedish", "danish", "finnish", "norwegian"}
IDIOMAS_ACEITOS = {"english"}   # trocado por --idiomas
QUALIFS = {"oc", "mc", "st", "pd", "of", "mk"}
LOTE = re.compile(r"\b(lot|lots|set of|collection|complete|booster|box|pack|sealed|bundle|deck|binder)\b")

PADRAO = re.compile(r"(?P<ano>\d{4})-pokemon-(?P<resto>.+?)-(?P<num>\d{1,3})-psa-"
                    r"(?P<nota>10|[1-9])(?P<meia>-5)?(?P<rot>(?:-[a-z]+)*)$")


def ler_slug(url):
    uuid_slug = url.rstrip("/").split("/")
    slug, uid = uuid_slug[-1].lower(), uuid_slug[-2]
    d = dict(url=url, uuid=uid, ano=None, idioma="english", colecao=None, edicao="Não indicada",
             holo="Não holo", carta=None, numero=None, nota=None, qualificador=False, motivo="")
    m = PADRAO.match(slug)
    if not m:
        d["motivo"] = "slug fora do padrao"
        return d
    d["ano"] = int(m["ano"]); d["numero"] = m["num"]
    d["nota"] = float(m["nota"]) + (0.5 if m["meia"] else 0)
    rot = [t for t in m["rot"].split("-") if t]
    d["qualificador"] = bool(rot) and rot[-1] in QUALIFS
    toks = m["resto"].split("-")
    if toks and toks[0] in IDIOMAS:
        d["idioma"] = toks.pop(0)
    texto = " ".join(toks)
    d["colecao"] = next((r for r, pads in COLECOES if any(re.search(p, texto) for p in pads)), None)
    if re.search(r"\b1st edition\b", texto): d["edicao"] = "1ª Edição"
    elif "shadowless" in texto: d["edicao"] = "Shadowless"
    elif "unlimited" in texto: d["edicao"] = "Unlimited"
    if d["edicao"] in ("Unlimited", "Não indicada"):
        d["edicao"] = "Unlimited/não indicada"   # a Fanatics costuma omitir "unlimited"; 1st ed. e shadowless vêm marcados
    if re.search(r"\bholo\b", texto): d["holo"] = "Holo"
    nome = re.sub(r".*?\b(base set 2|base 2|base set|team rocket|jungle|fossil|base)\b", "", texto, count=1)
    nome = re.sub(r"\b(1st edition|shadowless|unlimited|holo|rare|reverse|foil)\b", " ", nome)
    d["carta"] = re.sub(r"\s+", " ", nome).strip() or None

    mot = []
    if d["idioma"] not in IDIOMAS_ACEITOS: mot.append(f"idioma {d['idioma']}")
    if d["ano"] not in (1999, 2000, 2001): mot.append("ano")
    if d["colecao"] is None: mot.append("colecao fora do escopo")
    if d["qualificador"]: mot.append("qualificador")
    if LOTE.search(texto): mot.append("lote")
    if any(e in texto for e in ELETRICOS): mot.append("eletrico")
    if any(k in texto for k in TREINADORES): mot.append("treinador/energia")
    if d["nota"] != int(d["nota"]): mot.append("meia nota")
    d["motivo"] = ", ".join(mot)
    return d


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("urls")
    ap.add_argument("--saida", default=".")
    ap.add_argument("--notas", default="10,9")
    ap.add_argument("--por-nota", type=int, default=120)
    ap.add_argument("--semente", type=int, default=0)
    ap.add_argument("--mesma-carta", action="store_true",
                    help="seleciona cartas identicas (idioma, colecao, edicao, holo, numero) presentes em TODAS as notas")
    ap.add_argument("--fatias", type=int, default=1,
                    help="divide a lista em N arquivos por carta (alternando), um por maquina")
    ap.add_argument("--por-carta", type=int, default=1, help="lotes por nota em cada carta (com --mesma-carta)")
    ap.add_argument("--n-cartas", type=int, default=None, help="quantas cartas (com --mesma-carta); padrao: todas")
    ap.add_argument("--primeiro", default="",
                    help='cartas que vao para o topo da lista, em ordem, ex.: "charizard,blastoise,venusaur"')
    ap.add_argument("--por-idioma", default=None,
                    help='cota por nota em cada idioma, ex.: "english:200,german:100,french:80,spanish:60"')
    ap.add_argument("--idiomas", default="english",
                    help="ex.: english,german,french,italian,spanish,dutch (o pareamento e feito dentro de cada idioma)")
    a = ap.parse_args()
    IDIOMAS_ACEITOS.clear(); IDIOMAS_ACEITOS.update(a.idiomas.split(","))
    notas = [float(x) for x in a.notas.split(",")]

    vistos, regs = set(), []
    for l in open(a.urls):
        u = l.strip()
        if not u:
            continue
        r = ler_slug(u)
        if r["uuid"] in vistos:
            continue
        vistos.add(r["uuid"]); regs.append(r)
    campos = list(regs[0].keys())
    with open(f"{a.saida}/urls_parseadas.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, campos); w.writeheader(); w.writerows(regs)

    print(f"{len(regs)} lotes unicos")
    print("motivos mais comuns:", Counter(m for r in regs for m in r["motivo"].split(", ") if m).most_common(8))
    ok = [r for r in regs if not r["motivo"]]
    print("por idioma e nota:", sorted(Counter((r["idioma"], r["nota"]) for r in ok).items()))
    print(f"{len(ok)} no escopo ({a.idiomas}, 1999-2001, 5 colecoes, sem eletrico/treinador/qualificador/lote)")
    print("por nota:", sorted(Counter(r["nota"] for r in ok).items(), reverse=True))

    if a.mesma_carta:
        grupos = defaultdict(lambda: defaultdict(list))
        for r in ok:
            if r["nota"] in notas:
                grupos[(r["idioma"], r["colecao"], r["edicao"], r["holo"], r["numero"])][r["nota"]].append(r)
        completos = {k: v for k, v in grupos.items() if all(len(v[n]) >= a.por_carta for n in notas)}
        print(f"\n{len(completos)} cartas com pelo menos {a.por_carta} lote(s) em cada nota {a.notas}")
        print("por idioma:", Counter(k[0] for k in completos).most_common())
        rng = random.Random(a.semente)
        chaves = list(completos); rng.shuffle(chaves)
        prio = [x.strip() for x in a.primeiro.split(",") if x.strip()]

        def nome(k):
            return Counter(r["carta"] for n in notas for r in completos[k][n]).most_common(1)[0][0] or ""

        def ordem(k):
            i = next((j for j, p in enumerate(prio) if p in nome(k)), len(prio))
            return (i, k[0] != "english")          # prioridade pedida; depois ingles primeiro
        chaves.sort(key=ordem)
        if a.n_cartas:
            chaves = chaves[:a.n_cartas]
        sel = []
        with open(f"{a.saida}/cartas_selecionadas.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(["grupo", "idioma", "colecao", "edicao", "holo", "numero", "carta", "nota", "url"])
            for g, k in enumerate(chaves):
                for n in notas:
                    for r in rng.sample(completos[k][n], a.por_carta):
                        sel.append(r); w.writerow([g, *k, nome(k), n, r["url"]])
        open(f"{a.saida}/selecionadas.txt", "w").write("\n".join(r["url"] for r in sel) + "\n")
        if a.fatias > 1:
            por = len(notas) * a.por_carta
            for i in range(a.fatias):
                parte = [r["url"] for g in range(i, len(chaves), a.fatias) for r in sel[g * por:(g + 1) * por]]
                open(f"{a.saida}/selecionadas_parte{i + 1}de{a.fatias}.txt", "w").write("\n".join(parte) + "\n")
                print(f"parte {i + 1}/{a.fatias}: {len(parte)} URLs")
        for k in chaves[:10]:
            print("  ", k, nome(k))
        print(f"{len(sel)} URLs ({len(chaves)} cartas x {len(notas)} notas x {a.por_carta}) em {a.saida}/selecionadas.txt,"
              " na ordem: carta por carta, todas as notas juntas")
        sys.exit()

    # amostra pareada: em cada estrato (colecao, edicao, holo), o mesmo numero de lotes por nota,
    # para que a composicao de cartas nao diferencie as notas (atalho para a CNN)
    estr = defaultdict(lambda: defaultdict(list))
    for r in ok:
        if r["nota"] in notas:
            estr[(r["idioma"], r["colecao"], r["edicao"], r["holo"])][r["nota"]].append(r)
    cap = {k: min(len(v[n]) for n in notas) for k, v in estr.items()}
    print("\nestrato (idioma, colecao, edicao, holo) -> lotes por nota disponiveis:")
    for k, v in sorted(estr.items(), key=lambda kv: -cap[kv[0]]):
        print(f"  {k}: " + ", ".join(f"PSA {int(n)}={len(v[n])}" for n in notas) + f"  -> pareavel {cap[k]}")

    def alocar(chaves, alvo):
        """alocacao proporcional ao pareavel, por maiores restos, sem passar do teto do estrato"""
        tot = sum(cap[k] for k in chaves)
        alvo = min(alvo, tot)
        q = {k: min(cap[k], int(alvo * cap[k] / tot)) for k in chaves} if tot else {}
        for k in sorted(chaves, key=lambda k: -(alvo * cap[k] / tot % 1) if tot else 0):
            if sum(q.values()) >= alvo: break
            if q[k] < cap[k]: q[k] += 1
        return q

    if a.por_idioma:
        quota = {}
        for item in a.por_idioma.split(","):
            idi, n = item.split(":")
            q = alocar([k for k in cap if k[0] == idi], int(n))
            print(f"{idi}: {sum(q.values())} por nota (pedido {n})")
            quota.update(q)
    else:
        quota = alocar(list(cap), a.por_nota)
    if not sum(quota.values()):
        sys.exit("nenhum estrato com todas as notas")
    alvo = sum(quota.values())
    rng = random.Random(a.semente)
    sel = []
    for k, q in quota.items():
        for n in notas:
            sel += rng.sample(estr[k][n], q)
    rng.shuffle(sel)
    open(f"{a.saida}/selecionadas.txt", "w").write("\n".join(r["url"] for r in sel) + "\n")
    print(f"\n{len(sel)} URLs selecionadas ({alvo} por nota) em {a.saida}/selecionadas.txt")
