"""Resumo de uma ou mais pastas de coleta (somente leitura).

Mostra: registros repetidos e ids de lote em conflito, lotes aceitos por nota, motivos de recusa, quantas
cartas tem o trio completo de notas e os grupos suspeitos, isto e, grupos em que os slugs dos lotes diferem
em palavras alem da nota (ano diferente, "w stamp", "prerelease" etc.), o que indica cartas diferentes
tratadas como a mesma.

--chave filtro (padrao): a mesma chave de `filtrar_urls.py --mesma-carta` (idioma, colecao, edicao, holo, numero).
--chave titulo: carta com a variante escrita no titulo, colecao, numero, edicao, holo. E a identidade proposta
em D16 do diario de decisoes (docs/DECISOES.md); lista tambem as cartas incompletas.

Uso (na pasta de dados, chamando o script pelo clone):
  python ~/projects/card-grading/coleta/resumo_coleta.py coleta_local [coleta_cluster ...] [--notas 10,9,8] [--chave filtro|titulo]

Nao altera nenhum arquivo.
"""
import argparse, json, os, sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from filtrar_urls import ler_slug


def palavras_do_slug(url):
    """Palavras do slug antes de 'psa' (identidade da carta, sem a nota nem o rotulo)."""
    toks = url.rstrip("/").split("/")[-1].lower().split("-")
    return set(toks[:toks.index("psa")]) if "psa" in toks else set(toks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pastas", nargs="+")
    ap.add_argument("--notas", default="10,9,8")
    ap.add_argument("--chave", choices=["filtro", "titulo"], default="filtro")
    a = ap.parse_args()
    notas = [float(x) for x in a.notas.split(",")]

    regs = []
    for p in a.pastas:
        f = os.path.join(p, "registros.jsonl")
        if not os.path.exists(f):
            sys.exit(f"nao achei {f}")
        regs += [json.loads(l) for l in open(f)]
    urls = Counter(r["url"] for r in regs)
    por_lote = defaultdict(set)
    for r in regs:
        if r["aceito"]:
            por_lote[r["lote"]].add(r["url"])
    conf = [l for l, u in por_lote.items() if len(u) > 1]
    print(f"{len(regs)} registros para {len(urls)} URLs distintas ({len(regs) - len(urls)} repetidos); "
          f"ids de lote com URLs diferentes: {len(conf)} {conf[:10]}")
    vistos, unicos = set(), []
    for r in regs:                       # mantem o primeiro registro de cada URL
        if r["url"] not in vistos:
            vistos.add(r["url"]); unicos.append(r)
    regs = unicos
    acei = [r for r in regs if r["aceito"]]
    rec = [r for r in regs if not r["aceito"]]
    print(f"{len(regs)} registros unicos: {len(acei)} aceitos, {len(rec)} recusados")
    print("aceitos por nota:", dict(sorted(Counter(r["meta"]["nota"] for r in acei).items(), reverse=True)))
    print("motivos de recusa:", dict(Counter(r.get("motivo", "") for r in rec)))
    outros = [r for r in rec if r.get("motivo") not in ("treinador/energia",)]
    if outros:
        print("\nURLs recusadas (que nao sao treinador/energia):")
        for r in outros:
            print(" ", r.get("motivo", ""), "|", r["url"])

    grupos = defaultdict(list)
    for r in acei:
        if a.chave == "filtro":
            d = ler_slug(r["url"])
            k = (d["idioma"], d["colecao"], d["edicao"], d["holo"], d["numero"])
        else:
            m = r["meta"]
            k = (m["carta"], m["colecao"], m["edicao"], m["holo"], m["numero"])
        grupos[k].append(r)
    completos = {k: v for k, v in grupos.items()
                 if all(any(x["meta"]["nota"] == n for x in v) for n in notas)}
    print(f"\ncartas (chave: {a.chave}): {len(grupos)} | com todas as notas {a.notas}: {len(completos)} "
          f"({len(completos) * len(notas)} lotes)")
    falt = Counter()
    for k, v in grupos.items():
        tem = {x["meta"]["nota"] for x in v}
        for n in notas:
            if n not in tem:
                falt[n] += 1
    print("cartas sem a nota:", {int(n): c for n, c in sorted(falt.items(), reverse=True)})

    if a.chave == "titulo":
        inc = {k: v for k, v in grupos.items() if k not in completos}
        print(f"\ncartas incompletas: {len(inc)}")
        for k, v in sorted(inc.items(), key=lambda kv: str(kv[0])):
            print(f"  {k[0]} | {k[1]} #{k[4]} | tem: {sorted(int(x['meta']['nota']) for x in v)}")
    sus = []
    for k, v in grupos.items():
        ws = [palavras_do_slug(x["url"]) for x in v]
        comum = set.intersection(*ws)
        dif = sorted(set.union(*ws) - comum)
        if len(v) > 1 and dif:
            sus.append((k, v, dif))
    print(f"\ngrupos suspeitos (slugs com palavras diferentes alem da nota): {len(sus)}")
    for k, v, dif in sus:
        nome = f"{k[1]} #{k[4]}" if a.chave == "filtro" else f"{k[0]} | {k[1]} #{k[4]}"
        print(f"  {nome} {k[2]} {k[3]} | notas {sorted(int(x['meta']['nota']) for x in v)} | palavras que variam: {dif}")
    if sus:
        print("\nSe forem cartas diferentes (carimbo, ano), o trio nao e a mesma carta: tratar como exclusao.")


if __name__ == "__main__":
    main()
