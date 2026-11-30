"""Consulta a API publica da PSA para uma lista de certificados, com o token de UMA
pessoa, respeitando o limite diario dela. Cada pessoa roda na propria maquina, com o
proprio token, sobre a sua fatia da lista (--fatia i/n); nada de compartilhar tokens.

Para cada certificado:
  1. GET cert/GetByCertNumber/<cert>  -> salva o JSON bruto em <saida>/json/<cert>.json
  2. se --imagens e o certificado passar no filtro (nota 9 ou 10 por padrao), GET no
     endpoint de imagens (configuravel, NAO verificado) -> salva o JSON e baixa as
     URLs de imagem que aparecerem na resposta para <saida>/img/<cert>_<n>.jpg
Retomavel: certificados ja salvos sao pulados. Para ao atingir --limite chamadas,
ou ao receber 401/403/429.

Uso:
  export PSA_TOKEN=...                          (nunca coloque o token no codigo)
  python3 psa_api.py --teste 101439518          (1 chamada; imprime a resposta)
  python3 psa_api.py --certs certs.txt --fatia 1/4 --limite 95 --imagens
  python3 psa_api.py --expandir certs.txt 3 > vizinhos.txt   (cert +-1..3, sem chamadas)
"""
import argparse, json, os, re, sys, time, csv
import urllib.request, urllib.error

BASE = "https://api.psacard.com/publicapi/"
ap = argparse.ArgumentParser()
ap.add_argument("--certs")
ap.add_argument("--fatia", default="1/1")
ap.add_argument("--limite", type=int, default=95, help="chamadas nesta execucao (margem abaixo de 100)")
ap.add_argument("--saida", default="psa")
ap.add_argument("--imagens", action="store_true")
ap.add_argument("--endpoint-imagens", default="cert/GetImagesByCertNumber/{}",
                help="caminho do metodo de imagens; confirme na documentacao da PSA")
ap.add_argument("--notas", default="9,10")
ap.add_argument("--pausa", type=float, default=1.0)
ap.add_argument("--teste")
ap.add_argument("--expandir", nargs=2, metavar=("ARQ", "K"))
a = ap.parse_args()


def expandir(arq, k):
    vistos = set()
    for linha in open(arq):
        c = linha.strip()
        if not c.isdigit():
            continue
        for d in range(-k, k + 1):
            v = int(c) + d
            if v > 0 and v not in vistos:
                vistos.add(v); print(v)


if a.expandir:
    expandir(a.expandir[0], int(a.expandir[1])); sys.exit()

TOKEN = os.environ.get("PSA_TOKEN")
if not TOKEN:
    sys.exit("defina PSA_TOKEN no ambiente")
chamadas = 0


def get(caminho):
    global chamadas
    req = urllib.request.Request(BASE + caminho, headers={"Authorization": f"bearer {TOKEN}",
                                                          "Accept": "application/json"})
    chamadas += 1
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read().decode() or "null")
    except urllib.error.HTTPError as e:
        return e.code, None


def achar(obj, *chaves):
    """Procura recursivamente a primeira chave (sem diferenciar maiusculas) com valor."""
    alvo = {c.lower() for c in chaves}
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k.lower() in alvo and v not in (None, ""):
                return v
        for v in obj.values():
            r = achar(v, *chaves)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = achar(v, *chaves)
            if r is not None:
                return r
    return None


def urls(obj):
    if isinstance(obj, str):
        return [obj] if re.match(r"https?://", obj) else []
    if isinstance(obj, dict):
        return [u for v in obj.values() for u in urls(v)]
    if isinstance(obj, list):
        return [u for v in obj for u in urls(v)]
    return []


def nota_de(j):
    g = achar(j, "CardGrade", "GradeDescription", "Grade")
    m = re.search(r"(\d+(\.5)?)\s*$", str(g or ""))
    return float(m.group(1)) if m else None


if a.teste:
    st, j = get(f"cert/GetByCertNumber/{a.teste}")
    print("status", st); print(json.dumps(j, indent=1, ensure_ascii=False)[:3000])
    if a.imagens:
        st, j = get(a.endpoint_imagens.format(a.teste))
        print("imagens status", st); print(json.dumps(j, indent=1, ensure_ascii=False)[:3000])
    print(f"chamadas usadas: {chamadas}")
    sys.exit()

i, n = map(int, a.fatia.split("/"))
certs = [c.strip() for c in open(a.certs) if c.strip().isdigit()]
certs = certs[i - 1::n]
notas_ok = {float(x) for x in a.notas.split(",")}
os.makedirs(f"{a.saida}/json", exist_ok=True); os.makedirs(f"{a.saida}/img", exist_ok=True)
log = open(f"{a.saida}/log_{i}de{n}.csv", "a", newline=""); W = csv.writer(log)
for c in certs:
    if chamadas >= a.limite:
        print("limite desta execucao atingido"); break
    fj, fi = f"{a.saida}/json/{c}.json", f"{a.saida}/json/{c}_imagens.json"
    if os.path.exists(fj):
        j = json.load(open(fj))["dados"]; nota = nota_de(j)
        if not (a.imagens and nota in notas_ok and not os.path.exists(fi)):
            continue                                   # dados e imagens ja salvos
    else:
        st, j = get(f"cert/GetByCertNumber/{c}")
        if st in (401, 403, 429):
            print(f"parando: HTTP {st} (token invalido ou limite da conta)"); break
        json.dump(dict(status=st, dados=j), open(fj, "w"), ensure_ascii=False)
        nota = nota_de(j)
        assunto = achar(j, "Subject", "CardName")
        var = achar(j, "Variety")
        W.writerow([c, st, nota, assunto, var, achar(j, "Brand"), achar(j, "Year")]); log.flush()
        print(c, st, nota, assunto, var, flush=True)
    if a.imagens and nota in notas_ok and chamadas < a.limite:
        st2, ji = get(a.endpoint_imagens.format(c))
        json.dump(dict(status=st2, dados=ji), open(f"{a.saida}/json/{c}_imagens.json", "w"), ensure_ascii=False)
        for k, u in enumerate(urls(ji)):
            try:
                urllib.request.urlretrieve(u, f"{a.saida}/img/{c}_{k}.jpg")   # CDN, nao conta como chamada da API
            except Exception as e:
                print("   falha ao baixar", u, e)
    time.sleep(a.pausa)
print(f"chamadas usadas nesta execucao: {chamadas}")
