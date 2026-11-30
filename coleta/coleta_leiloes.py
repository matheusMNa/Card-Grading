"""Coleta de slabs PSA (WOTC 1999-2001) a partir do arquivo publico de uma casa de leilao,
baseada no guia "Automated PSA Slab Dataset Pipeline", com tres mudancas:

  1. Acesso: curl_cffi com impersonate="chrome", como no guia (--sem-imitar usa requests
     com User-Agent proprio); robots.txt e Crawl-delay respeitados, contato no cabecalho
     From, e parada imediata em 403/429/503 ou pagina de captcha.
  2. Titulo lido por regras deterministicas, sem modelo de linguagem: titulos de leilao
     sao padronizados, e regras nao alucinam nota nem colecao. O que as regras nao lerem
     fica registrado como fora do escopo, com o motivo.
  3. Filtro do escopo do projeto: Base Set, Jungle, Fossil, Base Set 2, Team Rocket;
     sem treinador, energia, Pokemon eletrico, qualificador, lote ou "Authentic".

Saidas (retomaveis): <saida>/imagens/<lote>_frente.jpg e _verso.jpg, <saida>/registros.jsonl
e <saida>/coleta.csv com as mesmas colunas da planilha de coleta manual.

Uso:
  pip install curl_cffi requests beautifulsoup4
  python3 coleta_leiloes.py --sitemap https://SITE/sitemap.xml --contato seu@email --listar
        (so lista as URLs que passam no filtro de URL; nada de paginas de lote)
  python3 coleta_leiloes.py --sitemap ... --contato ... --max 15 --saida piloto
        (piloto: confira a ordem frente/verso nas imagens antes de escalar)
  python3 coleta_leiloes.py --sitemap ... --contato ... --max 600 --saida coleta
"""
import argparse, csv, gzip, io, json, os, random, re, sys, time
import urllib.robotparser
import xml.etree.ElementTree as ET
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

# ------------------------------------------------------------------ escopo
COLECOES = [  # (rotulo na planilha, padroes no titulo, em ordem de especificidade)
    ("Base Set 2", [r"base\s*set\s*2", r"base\s*2\b"]),
    ("Team Rocket", [r"team\s*rocket"]),
    ("Jungle", [r"\bjungle\b"]),
    ("Fossil", [r"\bfossil\b"]),
    ("Base Set", [r"base\s*set", r"\bbase\b"]),
]
ELETRICOS = ["pikachu", "raichu", "electabuzz", "electrode", "magnemite", "magneton",
             "voltorb", "zapdos", "jolteon"]
TREINADORES = ["energy", "trainer", "professor oak", "bill", "computer search", "item finder",
               "gust of wind", "potion", "switch", "pokemon center", "pokémon center", "defender",
               "plus power", "pluspower", "devolution spray", "super potion", "full heal", "lass",
               "imposter oak", "pokedex", "pokédex", "scoop up", "maintenance", "pokemon breeder",
               "pokemon trader", "recycle", "mr. fuji", "gambler", "rocket's", "here comes team rocket",
               "challenge!", "nightly garbage run", "goop gas attack", "digger", "sleep!", "the boss's way",
               "dark city", "rainbow energy", "full art"]
LOTE = r"\b(lot|lots|set of|collection|complete set|booster|box|pack|sealed|bundle|x\d+|\d+\s*cards)\b"
# qualificador logo depois da nota ("PSA 9 (OC)", "PSA 9OC", "MINT 9 OC"); "of" solto e palavra comum
QUALIF = (r"(?:psa|mint|nm-mt|gem\s*mint|gem\s*mt|nm|ex-mt|ex|vg-ex)\s*(?:10|[1-9](?:\.5)?)\s*\(?\s*(oc|mc|st|pd|of|mk)\b"
          r"|\bauthentic\b|\bpsa\s*a\b|\bqualifier\b")


def ler_titulo(t):
    """Regras deterministicas. Devolve dict ou None se algo essencial nao foi achado."""
    s = t.lower().replace("pokémon", "pokemon")
    m = re.search(r"\bpsa\s*(?:[a-z\-]*\s*)?(10|[1-9](?:\.5)?)\b", s)
    nota = float(m.group(1)) if m else None
    ano = re.search(r"\b(1999|2000|2001)\b", s)
    colecao = next((rot for rot, pads in COLECOES if any(re.search(p, s) for p in pads)), None)
    edicao = ("1ª Edição" if re.search(r"1st\s*ed", s) else
              "Shadowless" if "shadowless" in s else
              "Unlimited" if "unlimited" in s else "Não sei")
    num = re.search(r"#\s*(\d{1,3})(?:\s*/\s*(\d{2,3}))?", s)
    holo = "Holo" if re.search(r"\bholo\b", s) else "Não holo"
    # nome da carta: o que vem entre a colecao/edicao e o numero, heuristica simples
    nome = None
    if num:
        antes = s[:num.start()]
        antes = re.sub(r".*?(base\s*set\s*2|base\s*set|team\s*rocket|jungle|fossil|base)\s*", "", antes, count=1)
        antes = re.sub(r"\b(1st\s*edition|1st\s*ed\.?|shadowless|unlimited|holo|rare|pokemon|game|wotc)\b", " ", antes)
        nome = re.sub(r"\s+", " ", antes).strip(" -,") or None
    return dict(nota=nota, ano=int(ano.group(1)) if ano else None, colecao=colecao, edicao=edicao,
                numero=num.group(1) if num else None, holo=holo, carta=nome,
                lote=bool(re.search(LOTE, s)), qualificador=bool(re.search(QUALIF, s)),
                eletrico=any(e in s for e in ELETRICOS),
                treinador_ou_energia=any(k in s for k in TREINADORES))


def no_escopo(m, notas):
    motivos = []
    if m["lote"]: motivos.append("lote")
    if m["qualificador"]: motivos.append("qualificador")
    if m["eletrico"]: motivos.append("eletrico")
    if m["treinador_ou_energia"]: motivos.append("treinador/energia")
    if m["colecao"] is None: motivos.append("colecao fora do escopo")
    if m["nota"] not in notas: motivos.append(f"nota {m['nota']}")
    if m["ano"] is not None and m["ano"] not in (1999, 2000, 2001): motivos.append("ano")
    return motivos


# ------------------------------------------------------------------ acesso educado
class Bloqueado(Exception):
    pass


class Cliente:
    """Sessao HTTP. Com impersonate (padrao), usa curl_cffi imitando o Chrome, como no
    guia; sem ele, requests com User-Agent proprio. Nos dois casos: robots.txt e
    Crawl-delay respeitados, contato no cabecalho From, e parada em 403/429/503/captcha
    (sem novas tentativas, troca de IP ou resolucao de captcha)."""

    def __init__(self, contato, atraso_min, atraso_max, imitar=True):
        if imitar:
            from curl_cffi import requests as creq
            self.s = creq.Session(impersonate="chrome")
            self.ua = "*"                                   # regras gerais do robots.txt
        else:
            self.s = requests.Session()
            self.ua = f"PokemonCenteringStudy/1.0 (projeto academico; contato: {contato})"
            self.s.headers["User-Agent"] = self.ua
        if contato:
            self.s.headers["From"] = contato
        self.atraso = (atraso_min, atraso_max)
        self.atraso_img = None                 # atraso para hosts de imagem (CDN), se diferente
        self.host_pagina = None
        self.ultimo = {}                       # host -> instante do ultimo acesso
        self.robots = {}

    def permitido(self, url):
        host = "{0.scheme}://{0.netloc}".format(urlparse(url))
        if host not in self.robots:
            rp = urllib.robotparser.RobotFileParser()
            try:
                r = self.s.get(host + "/robots.txt", timeout=30)
                rp.parse(r.text.splitlines() if r.status_code == 200 else [])
            except Exception:
                rp.parse([])
            self.robots[host] = rp
            cd = rp.crawl_delay(self.ua) or rp.crawl_delay("*")
            if cd:
                self.atraso = (max(self.atraso[0], float(cd)), max(self.atraso[1], float(cd) + 2))
                print(f"Crawl-delay de {host}: {cd}s", flush=True)
        return self.robots[host].can_fetch(self.ua, url)

    def get(self, url):
        if not self.permitido(url):
            raise PermissionError(f"robots.txt nao permite: {url}")
        host = urlparse(url).netloc
        if self.host_pagina is None:
            self.host_pagina = host
        faixa = self.atraso if (host == self.host_pagina or not self.atraso_img) else self.atraso_img
        alvo = random.uniform(*faixa)
        passou = time.time() - self.ultimo.get(host, 0)
        if passou < alvo:
            time.sleep(alvo - passou)          # cortesia por host: so espera o que falta
        r = self.s.get(url, timeout=60)
        self.ultimo[host] = time.time()
        if r.status_code in (403, 429, 503) or "captcha" in r.text[:5000].lower():
            raise Bloqueado(f"HTTP {r.status_code} em {url}: o site esta recusando o acesso; parando.")
        r.raise_for_status()
        return r


# ------------------------------------------------------------------ sitemaps e paginas
def urls_do_sitemap(cli, url, filtro, limite_sitemaps=200, incluir=None, amostrar=0, bruto=None):
    """Percorre o indice. Sub-sitemaps cujo endereco nao casa com `incluir` (regex) sao pulados
    sem requisicao. `amostrar` imprime as N primeiras URLs de cada folha, sem filtro.
    `bruto` (arquivo aberto) recebe todas as URLs que contem 'pokemon', para refiltrar offline."""
    vistos, fila, achadas = set(), [url], []
    ns = {"ns": "http://www.sitemaps.org/schemas/sitemap/0.9"}
    while fila and len(vistos) < limite_sitemaps:
        u = fila.pop(0)
        if u in vistos:
            continue
        vistos.add(u)
        c = cli.get(u).content
        if u.endswith(".gz") and c[:2] == b"\x1f\x8b":
            c = gzip.decompress(c)
        raiz = ET.fromstring(c)
        locs = [l.text.strip() for l in raiz.findall(".//ns:loc", ns)]
        if raiz.tag.endswith("sitemapindex"):
            filhos = [x for x in locs if not incluir or re.search(incluir, x)]
            print(f"indice: {len(locs)} sub-sitemaps, {len(filhos)} selecionados", flush=True)
            fila += filhos
            continue
        pk = [x for x in locs if "pokemon" in x.lower()]
        if bruto:
            bruto.write("\n".join(pk) + ("\n" if pk else "")); bruto.flush()
        novas = [x for x in locs if filtro(x.lower())]
        achadas += novas
        print(f"{u.rsplit('/', 1)[-1]}: {len(locs)} URLs, {len(pk)} com 'pokemon', "
              f"{len(novas)} no filtro (total {len(achadas)})", flush=True)
        if amostrar:
            for x in locs[:amostrar]:
                print("   ", x)
            for x in pk[:amostrar]:
                print("   [pokemon]", x)
    return achadas


def filtro_url(u):
    return ("pokemon" in u and "psa" in u and any(y in u for y in ("1999", "2000", "2001"))
            and not any(k in u for k in ("lot-of", "booster", "-box", "sealed")))


def json_ld(html):
    soup = BeautifulSoup(html, "html.parser")
    for sc in soup.find_all("script", type="application/ld+json"):
        try:
            d = json.loads(sc.string or "")
        except Exception:
            continue
        itens = d if isinstance(d, list) else d.get("@graph", [d]) if isinstance(d, dict) else []
        for it in itens:
            if isinstance(it, dict) and it.get("name") and it.get("image"):
                imgs = it["image"]
                imgs = [imgs] if isinstance(imgs, str) else [i if isinstance(i, str) else i.get("url") for i in imgs]
                return it["name"], [i for i in imgs if i]
    return None, []


# ------------------------------------------------------------------ principal
COLS = ["id", "Nota", "Carta", "Coleção", "Número", "Edição", "Holo", "Arquivo salvo",
        "URL do anúncio", "Vendedor", "Certificado", "Coletado por", "Observações"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sitemap", default=None)
    ap.add_argument("--urls", default=None, help="arquivo com URLs ja selecionadas (pula o sitemap)")
    ap.add_argument("--contato", default=None, help="e-mail de contato (cabecalho From)")
    ap.add_argument("--sem-imitar", action="store_true", help="usa requests com User-Agent proprio em vez do curl_cffi")
    ap.add_argument("--saida", default="coleta")
    ap.add_argument("--max", type=int, default=15, help="lotes aceitos nesta execucao")
    ap.add_argument("--notas", default="10,9,8")
    ap.add_argument("--atraso", type=float, nargs=2, default=(3.0, 6.0),
                    help="segundos entre acessos ao site das paginas (por host)")
    ap.add_argument("--atraso-img", type=float, nargs=2, default=None,
                    help="segundos entre acessos ao host das imagens, SE for outro (ex.: CDN); padrao = --atraso")
    ap.add_argument("--prefixo", default="lt", help="prefixo dos ids de lote (use um por maquina)")
    ap.add_argument("--listar", action="store_true")
    ap.add_argument("--casa", default=None, help="nome da casa de leilao para a coluna Vendedor")
    ap.add_argument("--cota", type=int, default=80, help="maximo de lotes aceitos por nota")
    ap.add_argument("--incluir", default="sales-history",
                    help="regex: so le sub-sitemaps cujo endereco casa (vazio = todos)")
    ap.add_argument("--amostrar", type=int, default=0,
                    help="imprime N URLs de cada sub-sitemap e para depois do primeiro")
    a = ap.parse_args()
    notas = {float(x) for x in a.notas.split(",")}
    cli = Cliente(a.contato, *a.atraso, imitar=not a.sem_imitar)
    cli.atraso_img = tuple(a.atraso_img) if a.atraso_img else None
    os.makedirs(f"{a.saida}/imagens", exist_ok=True)
    casa = a.casa or urlparse(a.sitemap or open(a.urls).readline().strip()).netloc

    if not (a.sitemap or a.urls):
        sys.exit("informe --sitemap ou --urls")
    if a.urls:
        urls = [l.strip() for l in open(a.urls) if l.strip()]
    else:
        try:
            bruto = open(f"{a.saida}/urls_pokemon_todas.txt", "w")
            urls = urls_do_sitemap(cli, a.sitemap, filtro_url, incluir=a.incluir or None,
                                   amostrar=a.amostrar, bruto=bruto,
                                   limite_sitemaps=2 if a.amostrar else 200)
        except Bloqueado as e:
            sys.exit(str(e))
    print(f"{len(urls)} URLs candidatas")
    if a.listar:
        open(f"{a.saida}/urls.txt", "w").write("\n".join(urls)); sys.exit()

    feitos = set()
    reg = f"{a.saida}/registros.jsonl"
    if os.path.exists(reg):
        feitos = {json.loads(l)["url"] for l in open(reg)}
    novo_csv = not os.path.exists(f"{a.saida}/coleta.csv")
    fcsv = open(f"{a.saida}/coleta.csv", "a", newline="", encoding="utf-8"); W = csv.writer(fcsv)
    if novo_csv:
        W.writerow(COLS)
    from collections import Counter
    linhas = [json.loads(l) for l in open(reg)] if os.path.exists(reg) else []
    aceitos = sum(r["aceito"] for r in linhas)
    por_nota = Counter(r["meta"]["nota"] for r in linhas if r["aceito"])
    freg = open(reg, "a")
    for url in urls:
        if aceitos >= a.max:
            break
        if url in feitos:
            continue
        try:
            titulo, imgs = json_ld(cli.get(url).text)
        except Bloqueado as e:
            print(e); break
        except Exception as e:
            print("pulado:", url, e); continue
        rec = dict(url=url, titulo=titulo, n_imagens=len(imgs), aceito=False)
        if not titulo:
            rec["motivo"] = "sem JSON-LD"
        else:
            m = ler_titulo(titulo)
            motivos = no_escopo(m, notas)
            if len(imgs) < 1:
                motivos.append("sem imagem")
            if not motivos and por_nota[m["nota"]] >= a.cota:
                motivos.append(f"cota da nota {m['nota']} cheia")
            rec.update(meta=m, motivo=", ".join(motivos))
            if not motivos:
                lote = f"{a.prefixo}{len(feitos) + 1:05d}"
                arqs = []
                try:
                    for k, lado in enumerate(("frente", "verso")[:len(imgs)]):
                        f = f"{a.saida}/imagens/{lote}_{lado}.jpg"
                        open(f, "wb").write(cli.get(imgs[k]).content)
                        arqs.append(f)
                except Bloqueado as e:
                    print(e); break
                rec.update(aceito=True, lote=lote, arquivos=arqs, imagens=imgs[:2])
                aceitos += 1; por_nota[m["nota"]] += 1
                W.writerow([lote, int(m["nota"]) if m["nota"] == int(m["nota"]) else m["nota"], m["carta"],
                            m["colecao"], m["numero"], m["edicao"], m["holo"], os.path.basename(arqs[0]),
                            url, casa, "", "robô", f"titulo: {titulo}"])
                fcsv.flush()
        freg.write(json.dumps(rec, ensure_ascii=False) + "\n"); freg.flush()
        feitos.add(url)
        print(("OK  " if rec["aceito"] else "fora") + f" | {titulo} | {rec.get('motivo', '')}", flush=True)
    print(f"aceitos ate agora: {aceitos} | por nota: {dict(por_nota)}")
