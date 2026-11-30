# card-grading

Projeto da disciplina de aprendizado de máquina (Ilum): a partir de fotos de slabs da PSA de cartas Pokémon WOTC (1999 a 2001), medir a centralização da carta e estimar qual limiar de centralização a PSA aplica de fato, comparando com as regras publicadas pela PSA e pela TAG.

Duas redes:

- **Rede 1** (U-Net, codificador ResNet-18): localiza os quatro cantos da carta.
- **Rede 2** (ResNet-18): classifica PSA 10 contra 9 a partir da carta retificada, comparada com uma escada de baselines: só a fonte da imagem, regra fixa sobre ρ e regressão logística nas medidas.

A medida de centralização por eixo é

$$\rho = \frac{\max(l, r)}{l + r},$$

com $\rho_F$ o maior valor entre os eixos, no pior ponto da borda.

## Estrutura

| Pasta | Conteúdo |
| --- | --- |
| `coleta/` | `coleta_leiloes.py` (coletor do arquivo de leilões da Fanatics Collect, ex-PWCC), `filtrar_urls.py` (filtro offline pelo slug e seleção pareada), `coleta.sbatch` (coleta no cluster), `psa_api.py` (API pública da PSA, cada pessoa com o próprio token) |
| `medida/` | `detectar_amarelo.py` (cantos pela borda amarela WOTC), `medir_borda.py` (bordas e ρ com incerteza), `medir_coleta.py` (mede tudo o que foi coletado, em paralelo) |
| `conferencia/` | `folhas_conferencia.py` (fichas em PDF para conferência humana das bordas), `incorporar_conferencia.py` (junta os vereditos e reajusta τ) |
| `redes/` | `auditoria.py`, `preparar.py`, `rede1_cantos.py`, `rede2_nota.py`, `rodar_tudo.sbatch` |
| `docs/` | notas de método e resultados |

## Dados (fora do repositório)

Imagens, listas de URLs, saídas da coleta e pesos de modelos **não** entram no git. Os motivos são o tamanho (cerca de 6 MB por lote) e o fato de as fotos não serem nossas: são da Fanatics Collect, do Roboflow e do dataset do Hugging Face usado no DATASET_V3. O `.gitignore` já exclui esses arquivos.

Cada máquina tem uma pasta de dados própria, fora do clone:

```
~/projects/pokemon_tcg/      (local)      ~/pokemon/      (cluster)
├── teste/urls.txt, selecionadas_parte*.txt
├── coleta_local/  ou  coleta_cluster/
│   ├── imagens/  registros.jsonl  coleta.csv
└── medidas_fanatics.csv
```

Os scripts são chamados pelo caminho do clone, por exemplo `python ~/card-grading/coleta/coleta_leiloes.py ...`, a partir da pasta de dados.

## Ambiente

```bash
conda env create -f environment.yml     # local: coleta, medida, conferência
conda activate pokemon_tcg
```

No cluster, o ambiente `ilumpy` precisa de `curl_cffi` e `beautifulsoup4` para a coleta, e de `torch` e `torchvision` para as redes.

## Fluxo

1. **Listar** os lotes do sitemap (uma vez): `coleta_leiloes.py --sitemap https://www.fanaticscollect.com/sitemap.xml --listar --saida teste`
2. **Selecionar**, offline: `filtrar_urls.py teste/urls.txt --saida teste --notas 10,9,8 --idiomas english --mesma-carta --fatias 2`. Cada carta (idioma, coleção, edição, holo, número) entra com PSA 10, 9 e 8. A lista sai dividida em duas partes, uma por máquina.
3. **Coletar.**
   - Parte 1, local: `coleta_leiloes.py --urls teste/selecionadas_parte1de2.txt --prefixo lc --saida coleta_local --atraso 2 4 --atraso-img 0.5 1 ...`
   - Parte 2, no cluster: `coleta.sbatch`
4. **Medir**: `medir_coleta.py coleta_local coleta_cluster --saida medidas_fanatics.csv --proc 16 --qa qa_fanatics`
5. **Conferir** uma amostra das medidas à mão (`folhas_conferencia.py`) e **incorporar** os vereditos (`incorporar_conferencia.py`).
6. **Treinar e avaliar** as redes (`redes/rodar_tudo.sbatch`).

### Regras da coleta

- O coletor se identifica como Chrome (curl_cffi).
- Respeita o robots.txt e o Crawl-delay.
- Espera entre acessos a cada servidor: páginas a 2 a 4 s, imagens do CDN a 0,5 a 1 s.
- Para na primeira resposta 403, 429, 503 ou captcha. Com duas máquinas, se uma for bloqueada, a outra também é parada: o bloqueio não é contornado.
- A taxa somada no servidor das páginas fica abaixo de cerca de 1 requisição por segundo.

## Versões da medida

- **v1**: cantos ajustados por `approxPolyDP`.
  - Os vértices caíam no arco dos cantos arredondados, cerca de 1 mm para dentro da carta.
  - A borda externa era buscada pelo gradiente de cor completo a ±1 mm, e às vezes pegava o acrílico do slab.
- **v2** (atual):
  - Cada lado é reajustado com os pontos do trecho reto, e os cantos são as interseções.
  - A borda externa é buscada só no canal b*, a ±0,5 mm.
  - Validada nas imagens de alta resolução da Fanatics: o amarelo começa a 0 ± 0,08 mm da linha dos cantos.
- **Limitação conhecida**: a borda interna (linha vermelha nas fichas) ainda falha em imagens de baixa resolução (κ ≈ 6 px/mm) e quando há texto ou sombreado perto da moldura. Na conferência humana da v1, foi a falha mais apontada: 31 dos 40 "erro". A correção proposta é ajustar a moldura interna como um retângulo de tamanho fixo, com translação e rotação livres.
