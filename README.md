# Card Grading

Este repositório reúne o código de um estudo sobre quanto a centralização da frente de uma carta Pokémon TCG explica a nota que ela recebe da PSA (10, 9 ou 8). Foram usadas cartas da era WOTC (1999 a 2001), fotografadas dentro de slabs e vendidas na Fanatics Collect. A centralização é medida por visão computacional clássica e por duas redes neurais convolucionais: uma U-Net que localiza os cantos da carta (Rede 1) e uma ResNet-18 que estima, a partir da carta retificada, a probabilidade de nota 10 (Rede 2). O repositório contém os scripts de coleta, medida, treino e análise, além do diário de decisões (`docs/DECISOES.md`) que registra a evidência e o nível de confiança de cada resultado. O objetivo de longo prazo, estimar a nota de cartas próprias fotografadas com celular fora do slab, **não foi alcançado**.

![Badge Ilum](https://img.shields.io/badge/Ilum%20-%20purple) ![Badge Status](https://img.shields.io/badge/Status%20-%20Em_Desenvolvimento%20-%20orange) ![Badge Python](https://img.shields.io/badge/python-3670A0?style=flat&logo=python&logoColor=ffdd54)

---

# 📄 O problema 📄

Para cada eixo da frente da carta, com margens opostas $l$ e $r$ (em mm), a centralização é

$$\rho = \frac{\max(l, r)}{l + r},$$

e $\rho_F$ é o maior valor entre os dois eixos. A pergunta do projeto é quanto de $\rho_F$ aparece na nota. O modelo adotado é o do elo mais fraco: a nota observada é $g = \min(G(\rho), h)$, em que $G(\rho)$ é a nota que a centralização permite e $h$ reúne os demais defeitos (cantos, superfície, bordas), que não são observados. Em 508 lotes de nota 10 ou 9, o ajuste por máxima verossimilhança dá o limiar efetivo $\hat\tau = 0{,}558$ com intervalo de confiança de 95% $[0{,}544;\ 0{,}578]$, condicionado ao modelo. Esse valor cai dentro da faixa aproximada de 55/45 a 60/40 que a [PSA publica](https://www.psacard.com/gradingstandards) para a nota 10.

Os dados são lotes de venda da Fanatics Collect com a nota PSA no endereço da página. Foram coletadas 1.500 URLs (500 cartas, cada uma com um lote nas notas 10, 9 e 8), o que resultou em **1.446 lotes únicos** (487 de nota 10, 481 de nota 9 e 478 de nota 8). A medida clássica funcionou em **1.309** deles; as 137 falhas são todas de detecção de cantos e a causa não foi investigada. O treino e a validação cruzada usam **254 trios inteiramente do tipo `weekly`** (762 lotes, 5 folds agrupados por carta). O teste é o conjunto `fixed`, com 125 lotes de 114 cartas (59 de nota 10, 36 de nota 9 e 30 de nota 8), sem carta em comum com o treino.

# 🧪 Método e resultados 🧪

A **medida clássica** (`medida/`) acha os quatro cantos pela borda amarela da carta, retifica a imagem por homografia e mede as bordas externa e interna de cada lado. A **Rede 1** (U-Net com codificador ResNet-18) prevê os cantos por mapas de calor e foi treinada em 248 fotos de cartas soltas do Roboflow. A **Rede 2** (ResNet-18 pré-treinada na ImageNet) recebe a carta retificada e prediz "nota 10 contra {9, 8}"; a entrada adotada é o `anel`, uma faixa de 8 mm junto à borda, porque a moldura do slab não existe numa carta solta. Os hiperparâmetros foram buscados com Optuna (82 tentativas, 29 concluídas e 53 podadas) e o modelo final, com três sementes, foi avaliado uma única vez em `fixed`. Uma **camada de decisão** (regressão logística multinomial sobre o escore da Rede 2 e $-\rho_F$) converte os escores em nota de três classes.

As medidas abaixo são AUC de nota 10 contra {9, 8}, com intervalo de confiança de 95% por bootstrap de cartas, quando indicado. Todas as comparações são pareadas e sem correção para comparações múltiplas.

| Conjunto | Modelo ou entrada | Resultado |
|---|---|---|
| `weekly` (validação cruzada) | $-\rho_F$ (regra fixa, B0) | 0,623 [0,583; 0,664] |
| `weekly` (validação cruzada) | Rede 2: carta inteira, `anel`, `interior` | 0,724; 0,686 [0,648; 0,727]; 0,585 |
| `weekly` (validação cruzada) | `anel` menos B0 | +0,063 [0,016; 0,113] |
| `weekly` (validação cruzada) | 9 contra 8: B0 | 0,522 (não separa) |
| `fixed` | modelo final (`anel`) | 0,716 [0,623; 0,802] |
| `fixed` | B0 | 0,612 [0,513; 0,711] |
| `fixed` | modelo final menos B0 | +0,104 [−0,001; 0,202] |
| `fixed`, nota de 3 classes | acurácia; acurácia balanceada | 0,512; 0,48 [0,40; 0,57] (a resposta "sempre 10" acerta 0,47) |
| `fixed`, ponta a ponta | cantos clássicos; cantos da Rede 1 | AUC 0,715; 0,632 [0,537; 0,726] |

O que esses números sustentam: a centralização medida separa pouco o 10 dos demais e não separa 9 de 8; a Rede 2 supera a regra fixa por $\rho_F$ em validação cruzada, mas em `fixed` o intervalo da diferença contém 0 por pouco; e a Rede 2 usa a faixa junto à borda, onde estão tanto as margens quanto o desgaste de arestas e cantos, sem que o experimento separe as duas fontes de sinal. A Rede 1 tem erro mediano de canto de 0,75 mm fora do fold, e o AUC de ponta a ponta com os cantos dela (0,632) fica abaixo do obtido com os cantos clássicos (0,715).

Limitações que o leitor deve ter em mente:

- `fixed` foi consultado várias vezes e **não serve mais como conjunto de teste virgem**.
- Não há nenhuma avaliação em fotos de celular; a Rede 1 foi treinada em cartas modernas soltas e nunca foi avaliada em cartas WOTC conferidas à mão.
- Os [padrões de classificação da PSA](https://www.psacard.com/gradingstandards) dão, para a nota 10, uma tolerância aproximada de 55/45 a 60/40 na frente. Para a nota 9 não há razão própria (60/40 aparece como exemplo de carta que cumpre o padrão de frente, e 65/35 pode ser aceito se o apelo visual for bom), e para a nota 8 e abaixo a página não traz razões. A PSA também admite um juízo subjetivo de apelo visual sobre essas diretrizes. Os limiares fixos (0,55; 0,60; 0,65) usados como linha de base da nota de três classes coincidem com os de um [blog de terceiros](https://pregradecards.com/blog/centering-standards-explained-psa-bgs), que os autores indicam como provável origem e que não atribui explicitamente esses números à PSA. Para as notas 9 e 8, **não** são razões publicadas pela PSA.
- Cerca de 422 lotes medidos não foram usados, e há duas contaminações conhecidas nos dados (cartas de treinador no treino e variantes de impressão que a chave do título não distingue).

O detalhamento, com os níveis de confiança (`[E]` estabelecido, `[P]` provável, `[H]` hipótese) e as correções de erros, está em [`docs/DECISOES.md`](docs/DECISOES.md), congelado no estado entregue (entradas D01 a D37). O índice comentado para o relatório está em [`docs/GUIA_RELATORIO.md`](docs/GUIA_RELATORIO.md).

# 🗂️ Estrutura do repositório 🗂️

```
├── coleta/          # coleta no arquivo de vendas da Fanatics Collect e seleção das cartas
├── medida/          # detecção dos cantos, medida das bordas e de rho, medida em lote
├── conferencia/     # fichas em PDF para conferência humana das medidas e incorporação dos vereditos
├── redes/           # Rede 1, Rede 2, Optuna, modelo final e testes de ponta a ponta (scripts e .sbatch)
├── analise/         # estimativa de tau, comparações pareadas, camada de nota, figuras e painéis
├── docs/            # diário de decisões (congelado) e guia do relatório
├── environment.yml  # ambiente conda local (coleta, medida, conferência e análises)
└── LICENSE          # MIT
```

Em `redes/`, `rede2_nota.py` e `rodar_tudo.sbatch` são históricos, da fase anterior à coleta da Fanatics, e não produziram números do relatório final.

---

# 🛠️ Tecnologias utilizadas 🛠️

## IA

Os modelos Claude utilizados foram:

![Claude Sonnet 5.5](https://img.shields.io/badge/Claude-Sonnet_5.5-D97757?style=flat&logo=claude&logoColor=white) ![Claude Opus 5.5](https://img.shields.io/badge/Claude-Opus_5.5-D97757?style=flat&logo=claude&logoColor=white)

O Claude (Anthropic) foi usado como apoio ao longo do projeto, inclusive o Claude Code, instalado no cluster para executar e ler comandos. As finalidades foram escrever e depurar os scripts, estruturar os _pipelines_ de coleta, medida e treino, discutir a fundamentação estatística, manter o diário de decisões (`docs/DECISOES.md`) e organizar o repositório. Todo o código e todo o texto produzidos com esse apoio foram revisados pelos autores.

## Bibliotecas e módulos

As principais bibliotecas, módulos e pacotes utilizados foram:

- [PyTorch](https://docs.pytorch.org/docs/stable/index.html) e [torchvision](https://docs.pytorch.org/vision/stable/index.html), para a Rede 1 e a Rede 2
- [Optuna](https://optuna.readthedocs.io/en/stable/)
- [Scikit-learn](https://scikit-learn.org/stable/)
- [SciPy](https://docs.scipy.org/doc/scipy/)
- [OpenCV](https://docs.opencv.org/), na detecção dos cantos e na retificação
- [NumPy](https://numpy.org/)
- [Pandas](https://pandas.pydata.org/)
- [Matplotlib](https://matplotlib.org/)
- [Pillow](https://pillow.readthedocs.io/) e [openpyxl](https://openpyxl.readthedocs.io/), nas fichas de conferência e nas planilhas
- [Requests](https://requests.readthedocs.io/), [Beautiful Soup](https://www.crummy.com/software/BeautifulSoup/bs4/doc/) e [curl_cffi](https://curl-cffi.readthedocs.io/), na coleta
- [Conda](https://docs.conda.io/en/latest/)

**Ambiente virtual.** Há dois ambientes, e é importante distingui-los:

- `pokemon_tcg` (máquina local, Python 3.11), definido em [environment.yml](environment.yml): coleta, medida, conferência e análises de CPU. Ele **não** contém PyTorch nem Optuna.
- `ilumpy` (cluster da Ilum, Python 3.13.2, GPU RTX 4090, SLURM): treino e avaliação das redes. Este ambiente não tem arquivo de especificação no repositório. As versões em que o relatório foi produzido, lidas no próprio ambiente, são: numpy 2.2.6, pandas 3.0.2, opencv-python-headless 5.1.0.95, torch 2.11.0+cu130, torchvision 0.26.0+cu130 (compilados para CUDA 13.0), optuna 4.8.0, scikit-learn 1.8.0, scipy 1.17.1, matplotlib 3.10.8 e pillow 12.2.0.

---

# 💻 Instalação e Instruções 💻

Pré-requisito: [Conda](https://docs.conda.io/en/latest/) instalado. Para preparar o ambiente local:

1. Clone o repositório e acesse a pasta:

   ```bash
   git clone https://github.com/matheusMNa/Card-Grading.git
   cd Card-Grading
   ```

2. Crie o ambiente virtual a partir do `environment.yml`:

   ```bash
   conda env create -f environment.yml
   ```

3. Ative o ambiente:

   ```bash
   conda activate pokemon_tcg
   ```

**Dados fora do repositório.** Imagens, listas de URLs, saídas da coleta e pesos de modelos **não** estão no git, por causa do tamanho (cerca de 6 MB por lote) e porque as fotos não são dos autores: são da Fanatics Collect e do Roboflow. O `.gitignore` já exclui esses arquivos. Cada máquina usa uma pasta de dados própria, fora do clone (no projeto, `~/projects/pokemon_tcg` na máquina local e `~/pokemon` no cluster), e os scripts são chamados pelo caminho do clone a partir dessa pasta. A coleta reproduz-se pelos scripts, mas depende do arquivo público da Fanatics Collect no momento da execução, então o conjunto exato de 30/11/2026 pode não ser recuperável por esse caminho. O script `coleta/psa_api.py` usa a API pública da PSA e exige um token pessoal de cada usuário.

**Ordem de execução.** Cada comando abaixo indica onde roda; argumentos completos estão no cabeçalho de cada script.

1. **Listar** os lotes do sitemap (local, uma vez): `coleta/coleta_leiloes.py --sitemap https://www.fanaticscollect.com/sitemap.xml --listar --saida teste`
2. **Selecionar** as cartas, offline (local): `coleta/filtrar_urls.py teste/urls.txt --saida teste --notas 10,9,8 --idiomas english --mesma-carta --fatias 2`. Cada carta entra com os lotes de nota 10, 9 e 8, e a lista sai em duas partes, uma por máquina.
3. **Coletar:** a parte 1 no local, com `coleta/coleta_leiloes.py --urls teste/selecionadas_parte1de2.txt --prefixo lc --saida coleta_local`, e a parte 2 no cluster, com `coleta/coleta.sbatch`.
4. **Medir** (local ou cluster): `medida/medir_coleta.py coleta_local coleta_cluster --saida medidas_fanatics.csv --proc 16 --qa qa_fanatics`
5. **Conferir à mão** uma amostra das medidas (`conferencia/folhas_conferencia.py`) e **incorporar** os vereditos (`conferencia/incorporar_conferencia.py`).
6. **Preparar** os recortes da Rede 2 (cluster): `redes/preparar_fanatics.sbatch`, que gera `dados_fanatics/cartas.npz` e `manifesto.csv`.
7. **Treinar a Rede 2** (cluster, GPU): `redes/rede2_fanatics.sbatch` (validação cruzada, linhas de base e teste em `fixed`) e `redes/rede2_ablacao.sbatch` (um job por máscara: `margem`, `anel` e `interior`).
8. **Buscar hiperparâmetros e treinar o modelo final** (cluster, GPU): dois workers de `redes/rede2_optuna.sbatch` no mesmo estudo e, depois deles, `redes/rede2_final.sbatch`, que usa `redes/escolher_config.py` e avalia uma única vez em `fixed`. A máscara do modelo final tem de ser a mesma do Optuna.
9. **Rede 1** (cluster, GPU): `redes/preparar.py` e `redes/rede1_cantos.py`, a partir do export do Roboflow, que não está no repositório.
10. **Camada de nota** (CPU): `analise/camada_nota.py`, que grava `camada_nota.json`. **Testes de ponta a ponta em `fixed`** (cluster, GPU): `redes/teste_classico.py` e `redes/teste_pipeline.py`.
11. **Análises, tabelas e figuras** (CPU, local ou cluster): `analise/rodar_analises.py` roda em ordem as comparações pareadas, as figuras 1 a 6, a análise de erros, os painéis de casos e as figuras do Optuna e do modelo final. Estimativa de $\tau$: `analise/tau_fanatics.py`. Figura das matrizes de confusão: `analise/fig_confusao_pipelines.py`.

`analise/fig_confusao_pipelines.py` é uma **reconstrução** de 02/12/2026, feita a partir dos JSON de resultado, porque o código que gerou a figura entregue em 30/11/2026 não foi salvo. Os dados e a estrutura da figura são idênticos aos da figura entregue; diferem apenas a geometria dos eixos, os tamanhos de fonte e a fonte tipográfica.

---

# 👥 Desenvolvedores do Projeto 👥

[<img loading="lazy" src="https://github.com/matheusMNa.png" width=115><br><sub>Matheus Macedo do Nascimento</sub>](https://github.com/matheusMNa)

Aluno de Ciência e Tecnologia na Ilum Escola de Ciência

- Desenvolveu o código e as análises deste repositório: a coleta, a medida clássica de centralização, a Rede 1, a Rede 2, a camada de decisão e a análise estatística. Estruturou este repositório e o diário de decisões.

[<img loading="lazy" src="https://github.com/giovaninagano5.png" width=115><br><sub>Giovani Massayuki Miranda Nagano</sub>](https://github.com/giovaninagano5)

Aluno de Ciência e Tecnologia na Ilum Escola de Ciência

- Idealizou o projeto e levantou os panoramas técnicos. Montou o conjunto de dados do Roboflow, de onde vêm as imagens de treino da Rede 1, e revisou manualmente os dados gerados pelas _pipelines_.

---

# 🙏 Agradecimentos 🙏

Agradecimento ao professor da matéria de Processamento de Linguagem Natural e de Imagens:

📍Professor James Moraes de Almeida
