# Guia para redigir o relatório

Este arquivo é um índice comentado de `docs/DECISOES.md` (a fonte). Ele não é o relatório: aponta o que merece ir para cada seção, com os números que já temos, o nível de confiança e onde está o detalhe (Dxx). Se este guia e o diário divergirem, vale o diário. Atualizado em 30/11/2026, antes de qualquer resultado da Rede 2 nos dados da Fanatics.

Confiança: `[E]` medido ou verificado nos dados, `[P]` provável, `[H]` hipótese, `[a verificar]` não conferido na fonte.

Nota sobre a estrutura: as seções abaixo seguem a divisão usual de um relatório de aprendizado de máquina (motivação, dados, métodos, experimentos, resultados, discussão, reprodutibilidade). Eu não tive acesso ao relatório de PLN, então se ele usava outros títulos ou outra ordem, basta reordenar os blocos; o conteúdo não depende disso.

---

## 0. A história em poucas linhas

O que o relatório precisa transmitir é uma trajetória, mais do que um número final. Começamos com a ideia de reconhecer cartas, passamos a avaliar o estado delas e fechamos em prever uma nota no estilo PSA (10, 9 ou 8) só pela centralização, a partir de fotos de celular de cartas nossas (D01, D02). Treinar com slabs da PSA é o meio, porque só eles têm nota.

Houve uma virada de dados que explica boa parte das escolhas. O primeiro conjunto (chamado V3, imagens heterogêneas de várias fontes) permitia que a rede acertasse sem olhar a carta: o rótulo do slab sozinho dava AUC 1,000 e a fonte da imagem dava 0,887 (D05, D07). Isso nos levou a coletar o arquivo de leilões da Fanatics Collect, com imagens padronizadas e o desenho **mesma carta nas notas 10, 9 e 8**, para que identidade da carta, idioma e fonte deixem de prever a nota (D07, D08).

Depois disso a medição geométrica ganhou uma segunda versão (D10), foi aplicada em larga escala (D19) e revelou um defeito na borda interna superior (D21), cuja primeira correção testada falhou. Esse caminho, com erros incluídos, é conteúdo legítimo de discussão.

---

## 1. Introdução e motivação (D01, D02)

Pontos a cobrir: tema lúdico; a centralização como critério numérico e publicado pela PSA, o que a torna mensurável; objetivo final em fotos de celular de cartas WOTC (1999 a 2001) fora de slab; o motivo de a nota ser prevista só pela centralização e o que isso deixa de fora (cantos, superfície, bordas).

Definição que o texto vai precisar, para cada eixo com margens $l$ e $r$ (ou $t$ e $b$) em mm:

$$\rho = \frac{\max(l, r)}{l + r}, \qquad \rho_F = \max(\rho_{LR},\, \rho_{TB}).$$

Limiares publicados pela PSA (frente, $\rho$ máximo): nota 10 com 0,55; 9 com 0,60; 8 com 0,65; 7 com 0,70. **`[a verificar]`: esses valores foram transcritos de memória durante o trabalho. Conferir na página oficial da PSA (e na rubrica de TCG da TAG) antes de citar.** É a pendência mais barata e mais perigosa do projeto.

Limite do objetivo que precisa ser declarado (D02, seção 1.4 do diário): não temos a nota que a PSA daria às nossas cartas, então o uso final só pode ser avaliado de forma indireta.

---

## 2. Dados

**2.1 Fonte e coleta (D08, D09).** Arquivo de vendas da Fanatics Collect (ex-PWCC): 76 sub-sitemaps, 71 de histórico de vendas; a nota PSA vem no slug da URL. Filtro offline no slug (idioma inglês, coleções do escopo, sem lotes múltiplos, sem treinadores e energias, sem meia nota). Foram coletadas 750 URLs por máquina, em partes disjuntas, e resultaram **1446 lotes únicos** (nota 10: 487, 9: 481, 8: 478) `[E]`.

A conduta de coleta merece um parágrafo próprio: respeito ao `robots.txt` e ao `Crawl-delay`, atrasos de 2 a 4 s entre páginas, parada em 403, 429, 503 ou captcha, nenhum contorno de bloqueio, e imagens fora do repositório. Há uma pendência a decidir antes de escrever isso (D09): as primeiras execuções enviaram um e-mail de exemplo literal no cabeçalho `From`. Vale confirmar a partir de qual lote foi corrigido e decidir se isso entra no texto.

**2.2 Desenho mesma carta (D07, D16).** Cada carta entra com um lote em cada nota. A identidade correta é a chave do **título** (carta com variante, coleção, edição, holo, número), e não a chave do filtro, que mistura variantes de impressão (exemplo: Dark Arbok #19, em que o 10 é a versão com carimbo W e o 9 e o 8 são a sem carimbo; 13 números de carta afetados no cluster) `[E]`. Resultado: **436 trios completos, 1308 lotes, exatamente 1 lote por carta e nota** (219 local, 217 cluster, nenhuma carta nas duas pastas), `[E]`.

**2.3 Subconjuntos finais (D19, D20, D22).** 1309 de 1446 lotes tiveram os cantos detectados (90,5%, sem diferença entre notas). Restam 384 trios medidos. O treino usa **254 trios inteiramente `weekly` (762 lotes)**. Os **125 lotes `fixed`** medidos (59, 36 e 30 nas notas 10, 9 e 8) ficam fora do treino e são o teste de atalho. `buy-now` e `premier` foram descartados.

**2.4 Por que `fixed` ficou à parte (D20).** `fixed` está concentrado na nota 10 (68 contra 38 e 33; Fisher de 10 contra {9, 8}, $p \approx 10^{-4}$) e a foto é em média mais escura (cinza mediano de 124 contra 133). O tamanho do arquivo cresce com a nota menor dentro de `weekly` (3,19 MB na nota 10 contra 3,51 MB na 8); a interpretação (mais textura de superfície nas notas baixas) é `[H]`. A leitura do UUID da URL como data da listagem também é `[H]`.

**2.5 Conjunto de cantos da Rede 1 e conferência humana (D04, D11).** A Rede 1 usa cartas modernas anotadas no Roboflow (248 imagens, 4 pontos por carta). A conferência humana de bordas, feita por um colega, cobre 143 cartas do V3 (106 `ok`, 37 `erro`; 74,1% aceitas) `[E]`. Atenção: são cartas de domínio diferente do resto do trabalho, e a conferência só serve como conjunto de teste da medida, não como alvo de treino (os comentários são qualitativos).

---

## 3. Métodos

**3.1 Medida geométrica (D03, D10).** Retificação por homografia para 63 x 88 mm; localização das bordas externa e interna por eixo; $\rho$ por eixo com incerteza. A v1 tinha cantos recuados cerca de 1 mm sobre o arco do canto arredondado e a borda externa presa em $\pm 1$ mm; a v2 ajusta uma reta (Huber, `cv2.fitLine`) no trecho reto de 20% a 80% de cada lado e toma a interseção como canto, com a borda externa só no canal $b^*$ `[E]`. Resolução nas imagens da Fanatics: $\kappa$ mediano de 36,8 px/mm, cerca de 7 vezes a do V3 `[E]`.

Propagação de incerteza (seção 2 do diário), com $s = l + r$:

$$\sigma_\rho = \frac{\sigma_{px}}{\kappa\, s}\sqrt{\rho^2 + (1-\rho)^2}.$$

Com $\kappa \approx 37$ e $s \approx 6{,}5$ mm, $\sigma_F$ mediano é 0,0015 `[E]`. Essa é uma incerteza **estatística**: não inclui erro sistemático da definição da borda interna (ver 6.2).

**3.2 Rede 1 (D04).** U-Net com codificador ResNet-18, entrada 512 x 512 em letterbox, 4 mapas de calor 128 x 128 com alvo gaussiano ($\sigma = 2$ px), decodificação com subpixel; 5 folds por carta, 60 épocas, lote 16, taxa $3\times10^{-4}$, AdamW, pré-treino ImageNet.

**3.3 Rede 2 e escada de baselines (D22; histórico em D05).** Alvo: nota 10 contra {9, 8}, em carta retificada a 10 px/mm (660 x 910 px) sem o rótulo do slab. B0: escore $-\rho_F$ (regra da PSA sem limiar). B1: regressão logística sobre as medidas geométricas. B2: ResNet-18 pré-treinada. B2c: B2 com dois canais de coordenadas (x, y), porque a rede convolucional com pooling global é quase invariante a translação e poderia perder a posição absoluta das bordas (`[H]`). AdamW, taxa $10^{-4}$, cosseno, 20 épocas, lote 16, 3 sementes, 5 folds por carta, aumento só com espelhos (preservam $\rho$), imagem padronizada por canal para remover a diferença de brilho entre `weekly` e `fixed`. **Os hiperparâmetros não foram otimizados** (ver 6.4).

**3.4 Modelo do elo mais fraco e $\tau$ (D06).** A nota observada é $g = \min(G(\rho), h)$, em que $h$ resume defeitos não observados. Para 10 contra 9, com $\hat\rho$ medido com desvio $s_\rho$, lapso $\varepsilon$ e fator $r$:

$$P(g = 10 \mid \hat\rho,\, g \ge 9) = (1-\varepsilon)\, r\, \frac{\Phi\!\left(\frac{\tau - \hat\rho}{s_\rho}\right)}{\Phi\!\left(\frac{0{,}60 - \hat\rho}{s_\rho}\right)} + \varepsilon\, r.$$

Ajuste por L-BFGS-B com $\tau \in [0{,}50;\ 0{,}60]$ e IC por bootstrap sobre cartas; estimativas em 0,50 ou 0,60 são soluções de fronteira. Interpretar $\tau$ como limiar efetivo, não como o publicado.

**3.5 Avaliação (D22).** AUC de 10 contra {9, 8} e dois a dois, e `top1_trio` (fração de trios em que o lote 10 recebe o maior escore; acaso $= 1/3$), IC de 95% por bootstrap reamostrando cartas, 2000 repetições. Reportado em três subconjuntos: todos os lotes de treino, só os "plausíveis" (quatro bordas medidas em 2,3 a 4,7 mm; faixa pós-hoc, D21) e `fixed`.

---

## 4. Resultados que já podem ser citados

| Resultado | Número | Conf. | Onde |
| --- | --- | --- | --- |
| Lotes únicos coletados | 1446 (487 / 481 / 478) | `[E]` | D08, D19 |
| Trios completos, chave do título | 436 (1308 lotes) | `[E]` | D16 |
| Cantos detectados | 1309 de 1446 (90,5%) | `[E]` | D19 |
| Resolução, $\kappa$ mediano | 36,8 px/mm (V3: cerca de 5,7) | `[E]` | D19 |
| Rede 1, erro por canto | mediana 0,75 mm, p90 1,52 mm (linha de base 8,41 mm) | `[E]` | D04 |
| Conferência humana, aceitação | 74,1% de 143 | `[E]` | D11 |
| V3, só o rótulo do slab | AUC 1,000 | `[E]` | D05 |
| V3, só a fonte da imagem | AUC 0,887 (IC 0,839 a 0,933) | `[E]` | D05 |
| Determinismo da medição | diferença máxima 0,0 em 717 lotes | `[E]` | D19 |
| Defeito da borda superior | 105 de 1309 lotes com borda fora de [2,3; 4,7] mm (8,0%) | `[E]` | D21 |

Dois resultados que dependem de ressalva antes de aparecer no texto. Primeiro, a centralização isolada separa pouco as notas: AUC de $\rho_F$ de 0,640 (8 contra 10), 0,606 (9 contra 10) e 0,542 (8 contra 9), e diferença intra-carta mediana de $\rho_F$ de +0,008, +0,012 e +0,002. Esses números foram calculados **antes** de descobrir o defeito da borda superior (D21) e **sem IC**; precisam ser refeitos com bootstrap por carta, com e sem os 105 lotes marcados, antes de entrar no relatório. A leitura (a centralização distingue o 10 dos demais, mas pouco o 9 do 8, o que combina com o elo mais fraco) é `[P]`. Segundo, as frações com $\rho_F$ alto de D19 estão inflados por erro de medida (D21), então os números válidos são os do D21.

---

## 5. O que ainda NÃO existe e é preciso produzir

Estes itens decidem o que o relatório consegue afirmar. Nenhum deles tem resultado hoje.

1. **Rede 2 na Fanatics (D22).** Código escrito e testado só com dados sintéticos; o treino real ainda não foi lido. A tabela B0, B1, B2, B2c com IC e o teste de atalho em `fixed` são o resultado central do trabalho. Antes de ler os números, conferir `qa_recorte/` (rótulo fora do recorte, cartas inteiras).
2. **$\tau$ na Fanatics.** Nenhuma estimativa válida. A do V3 foi descartada porque não é identificada (D12: IC cobrindo quase todo o intervalo permitido, lapsos de 0,29 a 0,47, pontos na fronteira).
3. **Rede 1 contra o método clássico nas 143 cartas conferidas (D13, D14).** Pendente. Hoje só se pode afirmar que erra 0,75 mm (mediano), o que é maior que a janela de $\pm 0{,}5$ mm da v2.
4. **Borda interna superior sem correção válida (D21).** O próximo candidato (primeiro salto de cor em vez do maior) não foi implementado.
5. **Desempenho em fotos de celular.** Nada medido (D02).
6. **Limiares PSA e TAG conferidos na fonte.**

---

## 6. Discussão, limitações e o que NÃO afirmar

**6.1 Não afirmar, até haver evidência nova:** qualquer valor de $\tau$; que a v2 reduziu os erros da v1 de forma mensurável (Fisher $p = 0{,}55$, D11; a hipótese é que o erro dominante era a borda interna, que a v2 não altera); que a Rede 1 supera o método clássico; desempenho em celular; que a CNN aprendeu centralização (se B2 ganhar de B0 e B1, ela pode estar usando defeitos de superfície ou de quina, e então o resultado não é "nota pela centralização", D22).

**6.2 Limitações que o texto deve nomear (seção 5 do diário):** mudança de domínio entre scans de slab e celular; ausência de verdade de referência para as nossas cartas; atalhos possíveis na rede (fonte, rótulo, idioma, identidade, tipo de URL, variante de impressão); borda interna como principal fonte de erro sistemático; viés de seleção se filtrarmos por qualidade (usar $\sigma_F$, nunca $\rho_F$, e conferir a distribuição de $\rho_F$ depois); amostra pequena (254 cartas no treino, 143 na conferência); o conjunto vem de lotes vendidos em leilão, com vieses próprios não medidos.

**6.3 Armadilhas de análise para citar com cuidado.** O teste de $\sigma_F$ como preditor de `erro` (AUC cerca de 0,88) é exploratório e otimista (melhor entre cerca de 40 variáveis, sem validação cruzada). O teste binomial das 9 notas 8 entre 16 páginas "sem JSON-LD" ($P \approx 0{,}05$) é exploratório, sem correção para comparações múltiplas. A faixa [2,3; 4,7] mm do D21 foi escolhida depois de ver a distribuição.

**6.4 Lacuna em relação ao relatório de PLN.** Pelo que sei daquele trabalho, ele teve otimização de hiperparâmetros. Aqui **não houve**: os hiperparâmetros da Rede 2 são fixos, escolhidos sem validação separada. Se o relatório exigir esse passo, isso precisa ser dito como limitação ou feito, e ajustar hiperparâmetros com folds por carta, mantendo um teste limpo, dificilmente cabe antes do prazo.

---

## 7. Erros e correções que valem uma subseção (seção 8 do diário)

Quatro entradas têm valor metodológico real. A medida v1 com cantos recuados e a v2 que a corrige (D10). A correção "salto" da borda interna: o teste sintético que a aprovou não tinha texto impresso, e a validação em imagens reais mostrou que ela põe a borda sobre o texto da carta (D21); a lição é que teste sintético que reproduz o defeito não valida a correção. A hipótese de que as medidas de $\rho_F > 0{,}55$ na nota 10 poderiam ser tolerância da PSA, que as figuras mostraram ser, ao menos nos maiores valores, erro do detector (D21). E o conjunto V3, cujos resultados bons eram atalhos (D05, D07). Vale também mencionar que o total de lotes é 1446: o cluster tem 724 registros aceitos, dos quais 7 são repetições idênticas, e elas não contam (D16).

---

## 8. Reprodutibilidade (seção 4 do diário)

Código no GitHub (`matheusMNa/Card-Grading`, branch `estrutura-inicial`), dados fora do repositório. Ambiente local `pokemon_tcg` (`environment.yml`); cluster `ilumpy`, SLURM com partições `cpu` e `gpu`, GPU 4090 para o treino. Medição: jobs 27128 a 27130 (md5 dos scripts na tabela do diário). Sementes: `filtrar_urls.py` e Rede 1 com semente 0; Rede 2 com `100 s + f` por semente $s$ e fold $f$. Versões exatas de pacotes ainda não registradas (rodar `conda env export`).

O que não se reproduz só com o repositório: os tokens das imagens da Fanatics expiram e não são deriváveis; o conjunto exato fica em `registros.jsonl`, fora do git. Isso precisa constar no texto.

---

## 9. Divergências internas do diário (para o colega não se confundir)

A seção 6 do `DECISOES.md` ("Guia para o relatório") é anterior a D19 a D22 e está desatualizada: este arquivo a substitui. Algumas entradas têm status `proposta` que já foram executadas (D16, D14); valem como decididas na prática. `D05` está substituída por D22, mas seus números do V3 continuam úteis como demonstração de atalho. Os números de $\rho_F$ de D19 foram corrigidos por D21.
