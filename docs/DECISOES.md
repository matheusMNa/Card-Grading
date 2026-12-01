# Diário de decisões e reprodutibilidade

Este arquivo registra o escopo do projeto, cada decisão tomada, o motivo, a evidência e o que é preciso para reproduzir o trabalho e relatar os resultados sem exagero. É atualizado a cada mudança de rumo. Entradas antigas não são apagadas: se uma decisão mudar, a entrada antiga recebe o status `substituída por Dxx` e a nova é acrescentada no fim.

Registros anteriores a 30/11/2026 foram reconstruídos depois, a partir da conversa de trabalho, e por isso as datas deles são aproximadas.

**Níveis de confiança usados nas entradas**

- `[E]` estabelecido: medido ou verificado nos dados, com o procedimento descrito aqui.
- `[P]` provável: bem apoiado, mas sem teste direto.
- `[H]` hipótese: explicação plausível, ainda não testada.

**Modelo de entrada** (copiar ao acrescentar uma decisão)

```
### Dxx. Título curto  (data)  status: vigente | proposta | substituída por Dxx
- Decisão:
- Motivo:
- Evidência e confiança:
- Alternativas descartadas:
- Como reproduzir / onde está no código:
- Consequência para o relatório:
```

---

## 1. Escopo

### 1.1 Objetivo

Prever uma nota no estilo PSA (10, 9 ou 8) **a partir da centralização da carta** em fotos de celular de cartas Pokémon WOTC (1999 a 2001) que pertencem a nós e não estão em slab. A centralização é a única característica usada. Cantos, superfície e bordas (whitening) ficam de fora.

As imagens de treino vêm de slabs da PSA, porque são as únicas com nota PSA conhecida. Cada foto de slab tem de ser retificada para a mesma geometria das fotos de celular.

### 1.2 Pipeline

1. **Captura** da carta sobre uma folha com marcadores ArUco (`folha_aruco.py`, `sim_captura.py`), que dá a escala em px/mm e permite retificar por homografia.
2. **Rede 1** (U-Net, codificador ResNet-18) encontra os cantos externos da carta e, se der tempo, os cantos do quadro impresso interno.
3. **Medida** de $\rho$ por eixo, com incerteza.
4. **Rede 2** (CNN) estima 10, 9 ou 8 a partir da carta retificada.
5. **Modelo estrutural** do elo mais fraco, com limiar $\tau$ aprendido, comparado com a regra publicada pela PSA e com a da TAG.

### 1.3 Fora do escopo

Julgar cantos, superfície e bordas; autenticar cartas; notas abaixo de 8 e notas com meio ponto; cartas japonesas, elétricas, treinadores e energias nesta etapa (ver D08).

### 1.4 Limite conhecido do objetivo

Não existe verdade de referência para as nossas cartas: não temos a nota que a PSA lhes daria. A avaliação do uso final tem de ser indireta: repetibilidade entre fotos, comparação com a regra PSA e TAG, hold-out em slabs fotografados por celular e, se houver, uma carta com nota conhecida. `[E]`

---

## 2. Definições e fórmulas

**Centralização.** Para cada eixo, com margens $l$ e $r$ (ou $t$ e $b$) em mm,

$$\rho = \frac{\max(l, r)}{l + r}.$$

$\rho_F$ é o maior valor entre os dois eixos, medido no pior ponto da borda.

**Limiares publicados pela PSA** (frente, $\rho$ máximo): nota 10 com 0,55; 9 com 0,60; 8 com 0,65; 7 com 0,70; 6 com 0,80; 5 e 4 com 0,85; 3 e 2 com 0,90. Verso: nota 10 com 0,75 e notas até 9 com 0,90. A TAG tem uma rubrica própria para cartas TCG. **Estes valores foram transcritos de memória do assistente durante o trabalho e ainda não foram conferidos na página oficial. Conferir antes de citar no relatório.** `[a verificar]`

**Incerteza de $\rho$.** Com $s = l + r$ em mm, erros independentes de mesma magnitude $\sigma_{px}$ em $l$ e $r$, e $\kappa$ em px/mm, a propagação linear de $\rho = l/s$ dá

$$\frac{\partial \rho}{\partial l} = \frac{1-\rho}{s}, \qquad \frac{\partial \rho}{\partial r} = -\frac{\rho}{s}, \qquad \sigma_\rho = \frac{\sigma_{px}}{\kappa\, s}\sqrt{\rho^2 + (1-\rho)^2}.$$

Para $\sigma_\rho \le 0{,}0125$ foi preciso $\kappa \ge 9{,}5$ px/mm com o $\sigma_{px}$ assumido na época. Isso não vale para fotos de celular de baixa resolução. `[P]`

**Modelo do elo mais fraco.** A nota observada é $g = \min(G(\rho), h)$, em que $G(\rho)$ é a nota que a centralização permite e $h$ resume os demais defeitos, que não observamos. Para 10 contra 9, com $\hat\rho$ medido com desvio $s_\rho$, lapso $\varepsilon$ e fator $r$,

$$P(g = 10 \mid \hat\rho,\, g \ge 9) = (1-\varepsilon)\, r\, \frac{\Phi\!\left(\frac{\tau - \hat\rho}{s_\rho}\right)}{\Phi\!\left(\frac{0{,}60 - \hat\rho}{s_\rho}\right)} + \varepsilon\, r.$$

O ajuste de $\tau$ é feito por L-BFGS-B, com intervalo por bootstrap (reamostrando cartas). No código (`incorporar_conferencia.py`, L-BFGS-B), $\tau$ é restrito a $[0{,}50;\ 0{,}60]$, em que 0,60 é o limiar do 9. Estimativas em 0,60 ou perto de 0,50 são, portanto, soluções na fronteira e não pontos interiores. `[E]` (confirmado no código)

---

## 3. Registro de decisões

### D01. Tema e escopo do projeto  (início)  status: vigente
- Decisão: projeto de processamento de imagem com Pokémon TCG, centrado em centralização de cartas WOTC 1999 a 2001 em slab PSA.
- Motivo: pedido do tema lúdico; há dados públicos de slabs com nota e o critério de centralização da PSA é numérico e publicado.
- Consequência para o relatório: declarar que a nota vem só da centralização e que o PSA real depende de outros fatores.

### D02. O alvo final são as fotos de celular de cartas nossas  (30/11)  status: vigente
- Decisão: o sistema deve prever a nota de cartas nossas fotografadas, fora de slab. Treinar em slabs é um meio, não o fim. As conferências manuais da medida (D11) só têm sentido dentro deste pipeline.
- Motivo: correção do usuário durante a conversa. Antes o assistente tinha tratado a U-Net como ferramenta secundária, o que estava errado.
- Evidência e confiança: o risco central é a mudança de domínio entre scans de slab e fotos de celular. `[E]` que existe, `[H]` sobre a sua magnitude, que não foi medida.
- Mitigações previstas: aumento de dados que imita celular (blur, compressão, reflexos, 5 a 10 px/mm) e apoio no $\rho$ geométrico, que depende menos da aparência.
- Consequência para o relatório: declarar a falta de verdade de referência para as nossas cartas e a avaliação indireta (ver 1.4).

### D03. Medida geométrica por retificação e linhas  (29/11 a 30/11)  status: vigente
- Decisão: retificar por homografia para 63 x 88 mm, localizar as bordas externa e interna por eixo e calcular $\rho$ e $\rho_F$ com incerteza.
- Onde: `medida/detectar_amarelo.py`, `medida/medir_borda.py`, `medida/medir_coleta.py`. Constantes da v2: `PPM = 12`, `EXT_SO_B = True`, `JANELA_EXT = 0.5`.

### D04. Rede 1: U-Net com codificador ResNet-18, 4 cantos externos  (29/11)  status: vigente (treino atual), extensão proposta em D13
- Decisão: entrada em letterbox 512 x 512, saída de 4 mapas 128 x 128, alvo gaussiano com $\sigma = 2$ px nessa escala, decodificação por argmax e média ponderada em janela 7 x 7 (subpixel).
- Treino já feito: job SLURM 27108 no cluster, com cartas modernas anotadas do Roboflow (`Pokemon_Grading.v1i.coco`, 4 pontos-chave por carta). 5 folds agrupados por carta, 60 épocas, lote 16, taxa de aprendizado $3\times10^{-4}$, AdamW com decaimento $10^{-4}$, semente 0, pré-treino ImageNet. Pesos `rede1_fold*.pt` ficam no cluster, fora do git.
- Resultados do job 27108 (`rede1_resultados.json`, 248 imagens, previsões fora do fold, $\kappa$ mediano 4,6 px/mm, de 2,4 a 26,4): erro por canto, mediana **0,75 mm**, percentil 90 1,52 mm, percentil 99 2,70 mm; por imagem (média dos 4 cantos) mediana 0,80 mm e percentil 90 1,24 mm. Linha de base (posição média dos cantos) 8,41 mm. Medianas por fold de 0,70 a 0,87 mm. `[E]` Isso equivale a cerca de 3 a 4 px nesse conjunto. O erro não melhora com a resolução da imagem: 0,72 mm para $\kappa < 5$, 0,69 mm para $5 \le \kappa < 8$ e 0,88 mm para $\kappa \ge 8$ (pode refletir ruído da anotação manual; não investigado). `[H]`
- Leitura (hipótese): um erro mediano de 0,75 mm é maior que a janela de $\pm 0{,}5$ mm com que a v2 refina a borda externa, então a Rede 1 sozinha **não** substitui a retificação clássica para medir $\rho$; serviria como inicialização grosseira dos cantos. Essa leitura não foi testada. A avaliação nas 143 cartas conferidas continua pendente. `[P]`
- Onde: `redes/rede1_cantos.py`, `redes/preparar.py`, `redes/auditoria.py`.

### D05. Rede 2: ResNet-18 para 10 contra 9 com escada de baselines  (29/11)  status: substituída por D22 (dados da Fanatics); resultados do V3 mantidos só como histórico
- Decisão: carta retificada de 448 x 320 (cerca de 5,1 px/mm) sem o rótulo do slab. Modelos: B0 regra PSA sobre $\rho_F$; B1 regressão logística em medidas geométricas; B2 ResNet-18 pré-treinada (3 sementes, 20 épocas, lote 16, $10^{-4}$); V7 mesma rede só na região do rótulo (teste de atalho). Métricas: AUC, Brier, acurácia e ECE, com IC de 95% por bootstrap sobre cartas.
- Onde: `redes/rede2_nota.py`. Folds agrupados por carta e estratificados pela nota.
- Resultados do job 27108 no conjunto V3 (248 imagens, prevalência de 10 de 0,625; **descartado como evidência de nota, ver D07 e D12**), AUC com IC de 95%: baseline só pela fonte da imagem 0,887 (0,839 a 0,933); B0 (regra PSA sobre $\rho_F$) 0,519 (0,446 a 0,592); B1 0,610 (0,534 a 0,681); B2 0,850 (0,795 a 0,899); V7 (só o rótulo do slab) **1,000**. Só fotos grandes (n = 73, 35 de nota 10): B0 0,418, B1 0,541, B2 0,721 (0,601 a 0,832). `[E]` Leitura: o rótulo sozinho prevê a nota perfeitamente e a fonte da imagem prevê com AUC 0,89, então o B2 de 0,85 não mede centralização nem qualidade da carta. Isso confirma, nesse conjunto, os atalhos que motivaram D07. `[P]`

### D06. Modelo estrutural do elo mais fraco para $\tau$  (29/11)  status: vigente
- Decisão: estimar $\tau$ (limiar efetivo da PSA para a nota 10) pelo modelo da seção 2, com lapso, e comparar com 0,55 da PSA e com a regra da TAG.
- Consequência para o relatório: $\tau$ só será reportado a partir do conjunto da Fanatics (D07, D08). A estimativa do V3 foi descartada (D12).

### D07. Desenho de dados: a mesma carta em notas 10, 9 e 8  (30/11)  status: vigente
- Decisão: cada carta entra com um lote em cada uma das notas 10, 9 e 8. A identidade da carta é (idioma, coleção, edição, holo, número).
- Motivo: a rede pode usar atalhos que não são centralização: fonte da imagem, rótulo do slab (a nota é legível, então o recorte do rótulo é obrigatório), idioma e a identidade da carta. Pareando a mesma carta nas três notas, a identidade deixa de prever a nota.
- Evidência e confiança: o raciocínio é `[P]`. Os atalhos de fonte e rótulo foram motivados pelo baseline V7 em `rede2_nota.py`.
- Ressalva de desenho encontrada na leitura de `filtrar_urls.py`: a chave de carta do filtro é (idioma, coleção, edição, holo, número), **sem ano e sem carimbo**. Portanto um lote com `w-stamp` e outro sem, do mesmo número, caem no mesmo grupo. `[E]` (lido no código). Se isso ocorreu em quantos grupos é medido por `coleta/resumo_coleta.py` (somente leitura), que sinaliza grupos cujos slugs diferem além da nota.
- Dados da coleta local (30/11): recontando por chave tirada do título, houve 265 grupos (o planejado eram 250) e 219 com trio completo, o que é uma chave diferente da do filtro e **não** deve ser citada como número final. `[E]` para os números, mas a chave é inadequada.
- **Verificação (resolvida, ver D16):** no log do cluster, `1999 ... Team Rocket W Stamp Dark Arbok #19 PSA 10` apareceu junto de `2000 ... Team Rocket Dark Arbok #19 PSA 9` e `PSA 8`. Se o agrupamento tratou carimbo e carta sem carimbo como a mesma carta, a nota 10 dessa carta teria um carimbo que as outras notas não têm. Confirmado no cluster (D16): a nota 10 é a versão `w stamp`, e as notas 9 e 8 são a sem carimbo. `[E]`
- Onde: `coleta/filtrar_urls.py --mesma-carta`.

### D08. Fonte de dados: arquivo de leilões da Fanatics Collect  (29/11 a 30/11)  status: vigente
- Decisão: usar o arquivo de vendas da Fanatics Collect (ex-PWCC) como base para $\tau$ e para o treino. Só lotes em inglês nesta etapa.
- Motivo: imagens padronizadas, alta resolução e nota PSA no slug. Piloto de 15 lotes confirmou scans padronizados, ordem frente e verso correta e resolução alta. `[E]`
- Como funciona: o índice do sitemap tem 76 sub-sitemaps (71 `sales-history-*`). O slug segue `/weekly/<uuid>/<ano>-pokemon-[<idioma>-]<coleção>[-1st-edition|-shadowless][-holo]-<carta>-<nº>-psa-<nota>-<rótulo>[-<qualificador>]`. Há também URLs do tipo `/fixed/<uuid>/...` (visto numa URL recusada do cluster), que não eram previstas aqui; o tipo de venda e o estilo da foto podem diferir, e isso ainda não foi checado. As imagens ficam no CloudFront com tokens assinados, que não são deriváveis: cada lote exige 1 página e 2 imagens.
- Exclusões (feitas offline, no slug, por `filtrar_urls.py`): idioma não pedido, ano ou coleção fora do escopo, qualificador, lote múltiplo, elétricas, treinadores e energias, meia nota, slug fora do padrão. Os rótulos "Unlimited" e "não indicada" foram unificados.
- Primeira listagem: 114 026 lotes analisados. Após o filtro de mesma carta, 500 cartas (750 URLs por máquina).
- Por que só inglês: cartas europeias não eram sistematicamente de nota baixa, como o assistente supôs no início (hipótese refutada pelos dados). O idioma continua sendo um atalho possível. Testar $\tau$ por idioma só faz sentido se houver mais de um.

### D09. Conduta de coleta  (29/11 a 30/11)  status: vigente
- Respeitar `robots.txt` e `Crawl-delay`. Parar em 403, 429, 503 ou captcha. Se uma máquina for bloqueada, parar as duas. Nunca contornar bloqueio.
- Atrasos: 2 a 4 s entre páginas e 0,5 a 1 s entre imagens do CDN, por host. A taxa total no servidor de páginas fica abaixo de cerca de 1 requisição por segundo. Mantida a imitação de navegador (`curl_cffi`, chrome).
- Duas máquinas em paralelo, partes disjuntas: local (prefixo `lc`, pasta `coleta_local`, parte 1) e cluster (prefixo `cl`, pasta `coleta_cluster`, parte 2). Fazer tudo no cluster não ajudaria, porque o gargalo é o servidor de páginas, não a CPU.
- API pública da PSA: cada pessoa usa a própria chave. **Recusado:** criar e-mails temporários para multiplicar a cota. O recurso `--llm`/Ollama foi removido do coletor.
- Contato no cabeçalho: usar o e-mail real do responsável ou omitir `--contato`. Um valor literal de exemplo (`seu@email`) foi enviado por engano no cabeçalho `From` das primeiras execuções nas duas máquinas. O usuário foi orientado a reiniciar com o e-mail real ou sem `--contato` (a retomada é segura); **confirmar se isso foi feito e a partir de qual lote.** `[pendente]`
- Imagens e saídas de coleta ficam fora do git (tamanho e direitos das imagens).

### D10. Medida v2 substitui a v1  (30/11)  status: vigente
- Problema da v1: os vértices de `approxPolyDP` ficavam sobre o arco do canto arredondado, cerca de 1 mm para dentro da carta, e a busca da borda externa ficava presa em $\pm 1$ mm, às vezes capturando o acrílico.
- Decisão (v2): ajuste de reta por lado com `cv2.fitLine` (Huber) no trecho reto de 20% a 80% de cada lado, cantos como interseção das retas, borda externa só no canal $b^*$ (`EXT_SO_B = True`, `JANELA_EXT = 0.5`). O refinamento só é aceito se os cantos se moverem menos de 5% da diagonal.
- Evidência e confiança: nas imagens da Fanatics o amarelo começa a $0 \pm 0{,}08$ mm da reta do canto. `[E]` Nas fichas do V3, a v2 mudou o $\rho_F$ em mais de 0,02 em 116 de 227 cartas. `[E]`
- Limite conhecido: a **borda interna** continua sendo a principal fonte de erro, em baixa resolução (V3 PWCC, $\kappa \approx 5{,}7$ px/mm) e perto de texto ou sombreado. A v2 não mexe nela. Correção proposta: ajustar o quadro interno como retângulo de tamanho fixo, com translação e pequena rotação livre. Não implementada nem testada. `[pendente]`

### D11. Conferência humana das bordas  (29/11 a 30/11)  status: vigente
- Decisão: um colega conferiu à mão as bordas medidas em cartas do DATASET_V3 (fontes como rotuladas na planilha: `pwcc`, `dealer (rf)`, `ebay s-l500`, `ebay-psaXX`, `captura`, `outro`). Veredito por carta: `ok`, `erro` (com o lado) ou `fora`. A v1 foi feita sobre a medida v1. A v3 (100 cartas) foi feita sobre a medida v2, e inclui as que a v1 não cobriu e as que a v2 alterou.
- Regras de incorporação (`conferencia/incorporar_conferencia.py`): descartar o veredito da v1 onde $|\rho_{F,v2} - \rho_{F,v1}| > 0{,}02$; aplicar por cima os vereditos da v3; excluir japonesas e elétricas do ajuste de $\tau$.
- Resultado: 227 cartas na planilha; 143 com veredito (106 `ok`, 37 `erro`); 84 sem veredito, dos quais 71 fora de escopo (japonesas e elétricas) e 13 dentro do escopo com veredito da v1 descartado e sem substituto. Os 29 ids ausentes da v1 são cartas em que o detector clássico não achou a carta (`detectou = False`), então não têm medida. O id 0 não foi verificado.
- Fração aceita: 74,1% das 143 (71% na nota 8, 72% na 9, 80% na 10). Por fonte: `dealer (rf)` 21 de 21 `ok`, PWCC 51 de 69 (74%), eBay `s-l500` 5 de 12 (42%, a de menor resolução, n pequeno). `[E]` para os números, `[H]` para a explicação por resolução.
- Lado do erro: 13 `varios`, 7 `sup`, 7 `inf`, 5 `dir`, 5 `esq`. Sem lado dominante.
- **O que não se pode afirmar:** a comparação de taxas de `erro` na v1 entre cartas que a v2 mudou (24 de 60, 40%) e que não mudou (16 de 48, 33%) não distingue as duas (teste exato de Fisher, $p = 0{,}55$). Não reportar isso como validação da correção da v2. Hipótese `[H]`: o erro dominante na v1 era a borda interna, que a v2 não altera.
- Os comentários livres dele ("a linha pode ir levemente para a direita") são qualitativos, sem coordenada, e não servem como alvo de treino.

### D12. $\tau$ estimado no V3 descartado  (30/11)  status: vigente
- Decisão: não reportar nenhuma estimativa de $\tau$ vinda do DATASET_V3. $\tau$ virá da Fanatics.
- Evidência: ajustes com 10 contra 9 e bootstrap de 1000 reamostragens. Todas as medidas ($n = 75$): $\tau = 0{,}600$, IC 95% $[0{,}507;\ 0{,}600]$, lapso 0. Só as `ok` ($n = 63$): $\tau = 0{,}556$, IC $[0{,}509;\ 0{,}600]$, lapso 0,47. Só `ok` do PWCC ($n = 26$): $\tau = 0{,}509$, IC $[0{,}503;\ 0{,}600]$, lapso 0,29. Os intervalos cobrem quase todo o intervalo permitido, e o ponto de "todas as medidas" está na fronteira. `[E]` sobre os números.
- Interpretação: lapsos de 0,29 a 0,47 indicam que o modelo explica a sobreposição entre 10 e 9 por lapso e não por limiar. Os dados não identificam $\tau$. `[P]`
- Atenção: o valor 0,556 está perto de 0,55 da PSA, mas com esse intervalo é coincidência e não confirmação.

### D13. Uso do feedback humano: teste da Rede 1 e filtro de rótulos  (30/11)  status: proposta
- O feedback do colega **não altera pesos hoje**. Usos previstos, em ordem de prioridade:
  1. **Conjunto de teste da Rede 1.** As 143 cartas com veredito medem onde a rede acerta e erra em relação ao método clássico. As do V3 de baixa resolução (V3 PWCC, $\kappa \approx 6$ px/mm) são um teste mais duro e mais próximo de fotos de celular.
  2. **Filtro de qualidade de rótulos** para um possível retreino da Rede 1 com medidas clássicas da Fanatics (rótulos automáticos). Verificação exploratória: nas 122 cartas rotuladas e dentro do escopo (27 `erro`), a incerteza $\sigma_F$ prevê `erro` com AUC de cerca de 0,88; $\rho_F$ prevê com 0,83. O erro padrão do AUC por Hanley e McNeil, em $A = 0{,}88$, é cerca de 0,044. O valor é otimista: foi a melhor entre cerca de 40 variáveis, sem validação cruzada. `[H]`
  3. **Desenho da correção da borda interna** (D10), cujo ganho se mede nas cartas já conferidas.
- Risco de viés de seleção: como $\rho_F$ também prevê `erro`, um filtro por qualidade tende a remover as cartas mais descentradas, que são as que importam perto do limiar 10 contra 9. O filtro deve usar $\sigma_F$ e não $\rho_F$, e a distribuição de $\rho_F$ deve ser conferida depois (cobertura de 0,50 a 0,65).
- Extensão proposta da Rede 1 para 8 pontos (4 cantos externos e 4 do quadro interno), com degradação de dados que imita celular. Não decidida.

### D14. Prioridade para o prazo de 30/11 às 23:59  (30/11)  status: proposta, aguardando decisão
- Caminho mínimo: (1) esperar o fim das duas coletas; (2) medir tudo (`medir_coleta.py`); (3) avaliar a Rede 1 já treinada nas 143 cartas conferidas, comparando com o método clássico; (4) só retreinar com o filtro por $\sigma_F$ se a Rede 1 perder para o clássico em baixa resolução. Se ela já for razoável, o retreino fica como trabalho futuro.

### D15. Versionamento  (30/11)  status: vigente
- Código no clone (`~/projects/card-grading` local; `~/pokemon/card-grading` no cluster); dados em pastas separadas fora do clone (`~/projects/pokemon_tcg` local, `~/pokemon` cluster). Os scripts são chamados pelo caminho do clone e gravam na pasta atual.
- **Commits são feitos manualmente pelo usuário.** O assistente não commita nem faz push no repositório público; indica o que acompanhar. Branch de trabalho: `estrutura-inicial`. O remoto foi renomeado para `Card-Grading`.
- Acompanhar no git: código, `environment.yml`, `README.md`, este diário, notas de método. Não acompanhar: imagens, zips, `.npz`, pesos, saídas de coleta, listas de URLs, logs, PDFs, planilhas, segredos (o `.gitignore` já cobre). Possível exceção a decidir: CSVs pequenos de resultado (`cartas_selecionadas.csv`, `medidas_fanatics.csv`, `tau_conferencia.csv`) numa pasta `resultados/`, e a planilha do colega só como CSV e com a concordância dele.

### D16. Identidade da carta pelo título, com a variante de impressão  (30/11)  status: proposta
- Observação no cluster (job 27122): `registros.jsonl` tem 757 registros para 750 URLs, ou seja, 7 registros repetidos, provavelmente dos jobs 27119 e 27121 que se sobrepuseram antes de serem cancelados. Há 717 pares de imagens em disco para 724 lotes aceitos, e 717 + 33 recusas = 750, o que é compatível com 7 repetições idênticas (mesma URL, mesmo id de lote). Verificado no cluster (leitura do `registros.jsonl` pelo Claude Code de lá): os 724 registros aceitos têm 717 ids de lote distintos e **nenhum id aparece com mais de uma URL**, então as 7 repetições são idênticas e não corrompem rótulo. Os 33 registros sem o campo `lote` são exatamente os 33 recusados (o campo só é gravado em lotes aceitos). `[E]`
- Recusas no cluster (33): 16 "sem JSON-LD", 16 treinador/energia, 1 coleção fora do escopo. Local (21): 15 "sem JSON-LD", 6 treinador/energia.
- Pela chave do título (carta com variante, coleção, número, edição, holo) há 259 grupos no cluster, 217 com o trio 10, 9 e 8 completo; 42 incompletos. Desses, **28 grupos (13 números de carta) são cartas partidas por variante de impressão** e 14 são perdas reais por recusa. As variantes que apareceram: `'99-00 copyright` (Fossil, 7 cartas), `prerelease` e `prerelease cosmos` (Aerodactyl #1), `no symbol` e `no set symbol` (Clefable, Mr. Mime, Venomoth), `fight symbol error` (Diglett #47) e `w stamp` (Dark Arbok #19). `[E]` (lido na saída do cluster)
- Consequência: a chave do `filtrar_urls.py` (idioma, coleção, edição, holo, número) não separa essas variantes. Para essas 13 cartas, o "trio" do filtro mistura impressões diferentes. No caso do Dark Arbok #19, a nota 10 é a versão com carimbo W e as notas 9 e 8 são a sem carimbo. Uma rede poderia aprender a variante como atalho para a nota. `[E]` sobre a mistura, `[H]` sobre o efeito no modelo.
- Decisão proposta: a identidade da carta no conjunto pareado é a chave do **título**, e só entram trios completos nessa chave: 217 (cluster) mais 219 (local) = **436 cartas**. Isso dá pelo menos 1308 lotes (3 por carta); pode ser mais se alguma carta tiver mais de um lote na mesma nota, o que ainda não foi contado. As contagens de trios são por conjunto de notas, então as repetições do cluster não as alteram. Atualização após a medição (D19): a chave do título (`carta`, `colecao`, `edicao`, `holo`, `numero`, a mesma de `resumo_coleta.py --chave titulo`) dá **436 trios completos, 1308 lotes, exatamente 1 lote por carta e nota, sem carta repetida entre as duas pastas**; depois da medição, 384 trios. `[E]` A chave do título pode dividir uma mesma carta por diferença de grafia, o que só reduz o conjunto e não cria mistura. Ela também não vê variante que não esteja escrita no título. `[H]`
- Outras observações do mesmo levantamento: (i) a lista `TREINADORES` do filtro não cobre "The Boss's Way", "Challenge!", "Rocket's Sneak Attack" nem a promo "League Black Star Promo Team Rocket's Meowth", que casou com a coleção Team Rocket por substring; o coletor os recusou pelo título, a um custo de 16 requisições. (ii) Um lote com título "Pokemon Game" (que acredito ser o nome que a PSA usa para o Base Set, `[P]`) foi recusado como "coleção fora do escopo". (iii) Entre as 16 páginas "sem JSON-LD" do cluster, 9 são PSA 8; sob proporção igual de $1/3$ por nota, $P(X \ge 9) \approx 0{,}05$ (binomial, $n = 16$). Exploratório, sem correção para múltiplas comparações. `[H]`
- Como reproduzir: `python ~/projects/card-grading/coleta/resumo_coleta.py coleta_local coleta_cluster --chave titulo` (e `--chave filtro` para comparar). As contagens acima foram obtidas com um trecho equivalente, rodado em cada máquina separadamente, antes de o script ganhar a opção `--chave`. `medida/medir_coleta.py` agora remove repetições idênticas e exclui ids de lote com URLs diferentes.

### D17. Claude Code no cluster  (30/11)  status: proposta
- Decisão: instalar o Claude Code (instalador nativo, em `~/.local/bin`, sem sudo) no login node do cluster, para executar e ler comandos lá sem copiar saídas à mão. Instruções de contexto num `CLAUDE.md` em `~/pokemon` (específico do cluster, fora do git).
- Salvaguardas: login node só para trabalho leve, qualquer treino ou medição em lote por `sbatch`; sem commits do agente; sem apagar dados; mesma conduta de coleta (D09).
- Consequência para o relatório: comandos executados por um agente no cluster devem aparecer aqui ou nos logs do `sbatch`, para que os métodos sejam reproduzíveis sem o agente.

### D18. Consolidar no cluster as imagens da coleta local  (30/11)  status: vigente
- Decisão: copiar `coleta_local/` para `~/pokemon/` no cluster (`rsync`, sem compressão) e medir as duas pastas num único job, em vez de medir cada pasta onde ela está.
- Motivo: a medição em 16 CPUs de só metade das imagens deixaria o trabalho incompleto, e o treino das redes também precisa de todas as imagens no cluster. Alternativa descartada: medir cada pasta no seu lado e juntar só os CSVs, que evitaria mover cerca de 4,6 GB estimados (o piloto de 15 lotes ocupou 94,9 MB, cerca de 6,3 MB por lote, e 729 lotes locais dão da ordem de 4,6 GB; estimativa, não medida).
- Como reproduzir: os caminhos em `registros.jsonl` são relativos à pasta de dados (por exemplo `coleta_local/imagens/lc00001_frente.jpg`), então a estrutura `~/pokemon/coleta_local/` e `~/pokemon/coleta_cluster/` precisa ser mantida. Imagens ficam fora do git.

### D19. Medição das duas coletas e o que ela mostra  (30/11)  status: vigente
- Decisão: medir os 1446 lotes aceitos (`coleta_local` mais `coleta_cluster`) num único job, com `medida/medir_coleta.py` (md5 `20499f45f2de`), $\kappa$ calculado pelos cantos detectados e só a imagem da frente. Job 27129, nó `work3`, 16 CPUs, 1 min 03 s, `COMPLETED`, memória máxima cerca de 9,0 GB. `[E]` (relatório do job)
- Resultado de detecção: 1309 de 1446 lotes medidos (90,5%); as 137 falhas foram todas `cantos`. Taxa por nota: 10: 438/487 (89,9%), 9: 437/481 (90,9%), 8: 434/478 (90,8%). Por pasta: falha em 9,3% dos lotes locais e 9,6% dos do cluster. Por tipo de URL as taxas de falha são parecidas (`weekly` 9,5%, `fixed` 10,1%). A falha é um pouco maior em Jungle (12,4%) e Fossil (11,7%) do que em Team Rocket (6,1%) e Base Set 2 (5,4%), sem teste estatístico. `[E]` para os números; a causa da falha é `[H]` e **não foi investigada**: as figuras de controle de qualidade dos 137 lotes não foram vistas por mim.
- Resolução: $\kappa$ mediano 36,8 px/mm nas três notas (quartis 36,6 a 37,0), ou seja, as imagens da Fanatics têm cerca de 7 vezes a resolução do conjunto V3 da PWCC ($\kappa \approx 5{,}7$). Com $\kappa \approx 37$ e $s \approx 6{,}5$ mm, $\sigma_F$ mediano é 0,0015 (percentil 95: 0,0025 na nota 10, 0,0032 na nota 9, 0,0059 na nota 8). Essa incerteza é **estatística**; ela não inclui erro sistemático da definição da borda interna. `[E]`
- Centralização por nota (lotes medidos): mediana de $\rho_F$ 0,530 (nota 10), 0,536 (nota 9), 0,540 (nota 8). Fração com $\rho_F > 0{,}55$: 13,7% na nota 10, 31,6% na 9, 37,8% na 8. Fração com $\rho_F > 0{,}60$: 2,5%, 8,2%, 16,6%. `[E]`
- A centralização sozinha separa pouco as notas: AUC de $\rho_F$ (escore: maior $\rho_F$, nota menor) de 0,640 para 8 contra 10, 0,606 para 9 contra 10 e 0,542 para 8 contra 9 (sem IC ainda; fazer bootstrap por carta antes de citar). Dentro da mesma carta (384 trios com os três lotes medidos, chave do título), a diferença mediana de $\rho_F$ entre os lotes é +0,008 (9 menos 10), +0,012 (8 menos 10) e +0,002 (8 menos 9), com $\rho_F$ maior na nota menor em 61%, 66% e 52% dos trios; Wilcoxon pareado $p = 2\times10^{-9}$, $8\times10^{-14}$ e 0,08, exploratório, três comparações, sem correção. Só com os 254 trios inteiramente `weekly` as medianas são +0,008, +0,013 e +0,001. Leitura: a centralização distingue a nota 10 das demais, mas quase nada entre 9 e 8, o que é o esperado se o motivo do 9 ou do 8 for outro defeito (elo mais fraco, D06). `[P]`
- **Corrigido por D21 (ver as figuras de QA):** a cauda direita de $\rho_F$ nesta lista é contaminada por erro do detector na borda interna superior; as frações com $\rho_F > 0{,}60$ acima estão infladas. Texto original mantido para o histórico: 60 dos 438 lotes de nota 10 (13,7%) têm $\rho_F > 0{,}55$, acima do limiar publicado para o 10 (valor transcrito de memória, `[a verificar]`). Em 45 deles o eixo que define $\rho_F$ é o vertical, e em 80% desses a borda inferior é a maior. Em todas as notas a borda inferior é mais larga que a superior em 55% a 63% dos lotes, com diferença mediana de 0,05 a 0,14 mm. Como $\sigma_F$ é cerca de 0,0016 nesses lotes, o desvio não é ruído de medida. Hipóteses concorrentes, **não separadas**: (i) tolerância ou arredondamento da PSA acima do publicado, (ii) assimetria de desenho da carta que a borda interna medida incorpora, (iii) erro sistemático na borda interna do detector. `[H]`
- Teste de determinismo: os 717 lotes do cluster medidos no job 27128 (só `coleta_cluster`) e no 27129 (as duas pastas) dão $\kappa$, $\rho_F$, $\sigma_F$, $\rho_{LR}$, $\rho_{TB}$ e `falhou` **idênticos** (diferença máxima 0,0). `[E]`
- Cobertura de pares: pela chave do título (`carta`, `colecao`, `edicao`, `holo`, `numero`, igual a `resumo_coleta.py --chave titulo`): 436 trios completos antes da medição (219 local, 217 cluster, **nenhuma carta nas duas pastas**), com exatamente um lote por carta e nota (máximo 1), portanto 1308 lotes e não "pelo menos". Depois da medição restam **384 trios completos** (1152 lotes), porque a falha de detecção de um lote derruba o trio. `[E]`
- Os 5 avisos `divide by zero` em `medir_borda.py:99` (`wt = np.where(u <= 1, 1, 1 / u)`) aparecem nos dois jobs e não impedem o resultado; o `np.where` avalia os dois ramos, então o aviso é esperado quando $u = 0$. Não investigado se esses lotes têm medida correta. `[H]`
- Como reproduzir: `sbatch ~/pokemon/card-grading/medida/medir_coleta.sbatch` a partir de `~/pokemon`. Saídas: `medidas_fanatics.csv`, `qa_fanatics/` (1309 figuras), `medir_27129.log`. A análise acima foi feita sobre `medidas_fanatics.csv` e os dois `registros.jsonl` (código de análise ainda não está no repositório: **pendente**).

### D20. Tipo de URL é possível atalho; subconjunto de treino  (30/11)  status: vigente (escolha do usuário em 30/11: 254 trios `weekly`, `fixed` reservados para o teste de atalho)
- Observação: nos lotes aceitos (1446), o tipo de URL vem de `meta`/URL: `weekly` 1263, `fixed` 139, `buy-now` 41, `premier` 3. Os lotes `fixed` estão desigualmente distribuídos entre as notas: 68 na nota 10, 38 na 9 e 33 na 8 ($\chi^2$ sobre `weekly` e `fixed`, $p = 3\times10^{-4}$; Fisher de 10 contra {9, 8}, $p = 1\times10^{-4}$). `[E]` Também os lotes `fixed` concentram-se nos anos de 2022 e de 2024 a 2025 pela data embutida no UUID da URL (a interpretação do UUID como data da listagem é `[H]`).
- Risco: se o estilo da foto ou do slab difere entre `fixed` e `weekly`, uma rede pode usar isso para prever a nota 10. Não foi verificado visualmente nem por estatística de imagem (largura, altura, tamanho do arquivo, brilho). $\kappa$ e $\rho_F$ medianos são parecidos entre os tipos (36,73 contra 36,86 px/mm; 0,533 contra 0,535), o que sugere geometria igual, mas não diz nada sobre aparência. `[H]`
- Outras checagens de atalho já feitas: a data embutida no UUID difere pouco entre notas (mediana intra-carta de menos de 0,1 ano, mas com $p = 0{,}01$ para 10 contra 9 e $p = 4\times10^{-4}$ para 9 contra 8; exploratório); $\rho_F$ cresce com a data nas notas 8 e 9 (Spearman 0,21 e 0,13) e não na 10 (0,03).
- Estatística de imagem (job 27130, 1309 frentes medidas, `estatistica_imagens.csv`): largura e altura medianas são iguais entre tipos e notas (cerca de 2960 x 4990 px). Média de cinza mediana: `weekly` 132,5 / 132,7 / 133,9 (notas 10 / 9 / 8); `fixed` 123,6 / 123,7 / 129,3. Tamanho do arquivo mediano (MB): `weekly` 3,19 / 3,29 / 3,51; `fixed` 3,08 / 3,14 / 3,01. Logo os lotes `fixed` são em média mais escuros que os `weekly` (cerca de 9 níveis de cinza, com IQR de 8,7 a 24), o que confirma que o tipo de URL carrega uma diferença de aparência, e dentro de `weekly` o tamanho do arquivo cresce com a nota menor (3,19 contra 3,51 MB, cerca de 10%), compatível com mais textura de superfície nas notas baixas, mas não testado como atalho. `[E]` para os números, `[H]` para a interpretação. `buy-now` e `premier` têm n pequeno (38 e 3).
- Decisão proposta: o conjunto principal de treino da Rede 2 usa só trios em que os três lotes são `weekly` e foram medidos (**254 trios, 762 lotes**); os lotes `fixed`, `buy-now` e `premier` ficam fora do treino e servem de **teste de atalho** (um modelo que depende do tipo de URL cai neles). Alternativa: usar os 384 trios, com perda de controle do atalho. `[P]`
- Consequência: o conjunto cai de 384 para 254 trios, o que reduz o poder estatístico, sobretudo para a CNN.


### D21. Defeito da borda interna superior; a correção "salto" foi testada e REJEITADA  (30/11)  status: defeito confirmado, sem correção válida
- Observação nas figuras de QA (7 figuras de nota 10 vistas por mim, em 792 px de largura, escolha não aleatória: as 3 de maior $\rho_F$, 3 sorteadas com $\rho_F > 0{,}55$ e controles): nos 3 lotes de maior $\rho_F$ (0,751 a 0,779; `lc00148`, `cl00244`, `lc00442`, todos Fossil) a linha da borda interna superior está **dentro da moldura amarela**, a $w_\text{sup}$ de 1,06 a 1,23 mm, enquanto a moldura visível termina a cerca de 3,4 mm; as cartas parecem centradas. Em `lc00394` (Team Rocket, $\rho_F = 0{,}620$) a reta da borda superior sai inclinada ($\sigma_F = 0{,}0063$). Em `lc00241` ($\rho_F = 0{,}566$) a carta parece de fato um pouco deslocada na vertical, sem que eu consiga confirmar o décimo de milímetro nessa resolução. `lc00709` e `lc00211` parecem corretos. `[E]` para o que se vê nas figuras, amostra pequena e viesada.
- Quantificação: $w_\text{sup}$ tem mediana 3,46 mm e percentil 5 de 1,55 mm, enquanto as outras três bordas têm percentil 1 acima de 2,5 mm; há 98 lotes com $w_\text{sup}$ fora de [2,3; 4,7] mm contra 5, 3 e 7 nas outras bordas. Lotes com alguma borda fora dessa faixa: 105 de 1309 (8,0%), a saber 62 de 434 na nota 8 (14,3%), 32 de 437 na nota 9 (7,3%) e 11 de 438 na nota 10 (2,5%). Dos lotes com $\rho_F > 0{,}65$, 98,8% têm borda fora da faixa; nenhum lote com $\rho_F \le 0{,}55$ tem. `[E]` A faixa [2,3; 4,7] foi escolhida por mim depois de ver a distribuição, então é pós-hoc.
- Efeito sobre D19: excluindo esses 105 lotes (1204 restantes), a mediana de $\rho_F$ é 0,5295 (nota 10), 0,5353 (9) e 0,5353 (8); $\rho_F > 0{,}55$ em 11,5%, 26,2% e 27,4%; $\rho_F > 0{,}60$ em 0,2%, 1,0% e 3,2%. As frações de D19 (2,5%, 8,2%, 16,6% acima de 0,60) estavam portanto muito infladas por erro de medida, mais na nota 8. **Esta exclusão é um diagnóstico, não a correção:** ela pode retirar cartas realmente descentradas e enviesar $\tau$ (risco de D13). Os $\sigma_F$ desses lotes são normais (por exemplo 0,0025), então $\sigma_F$ não os sinaliza. `[E]`
- Hipótese do mecanismo (não confirmada em imagem real): a v2 define a borda interna como o primeiro ponto, a partir de 0,8 mm, em que $\Delta E$ em relação à cor de referência medida entre 0,4 e 1,0 mm passa do limiar e permanece por 0,3 mm. Uma variação suave de brilho dentro do amarelo (por exemplo iluminação do scanner perto do topo) ultrapassaria o limiar antes da borda verdadeira. Num teste sintético com gradiente de brilho que eu desenhei depois de ver os valores reais, a v2 reproduz $w_\text{sup} = 1{,}21$ mm (verdade 3,4 mm); isso mostra que o mecanismo é possível, não que seja a causa nos dados reais. `[H]`
- Correção proposta ("salto"): em `medida/medir_borda.py`, `INT_MODO = "salto"` toma como borda interna o maior salto de cor (norma em Lab) entre as médias de duas janelas de 0,25 mm, dentro de 1,8 a 5,2 mm da borda externa, com salto mínimo $\Delta E = 12$. `medida/medir_coleta.py` ganhou `--int-modo limiar|salto`; o padrão continua `limiar`, e o resultado do modo `limiar` é idêntico ao do arquivo anterior numa imagem sintética (37 campos). No teste sintético, `salto` recupera $w_\text{sup}$ = 3,37 mm (verdade 3,4) e, numa carta descentrada de 2,4 mm no topo, 2,37 mm (verdade 2,4); numa imagem sem gradiente, `salto` dá larguras cerca de 0,08 mm maiores nas quatro bordas e o mesmo $\rho$. A janela mínima de 1,8 mm supõe lado fino de pelo menos cerca de 2,3 mm, o que cobre as notas 8 a 10 pelo limite publicado de 65/35 (valor `[a verificar]`). **Não testado em nenhuma imagem real.**
- **Resultado da validação no cluster (jobs 27131 e 27132, 1309 lotes cada): o modo `salto` NÃO funciona e está rejeitado.** (a) Regressão: o modo padrão reproduz `medidas_fanatics.csv` com diferença máxima 0,0 em `kappa`, `rho_F` e `sig_F`, e com `falhou` idêntico. `[E]` (b) O `salto` não muda quais lotes falham (0 novos, 0 a menos), mas altera lotes que a v2 media certo: $|\rho_F^\text{salto} - \rho_F^\text{v2}|$ nos 1204 lotes cujas quatro bordas da v2 estão em [2,3; 4,7] mm tem mediana 0,012, percentil 90 0,041, percentil 99 0,067 e máximo 0,109 (nos 105 com borda fora, mediana 0,178). O número de lotes com a borda **inferior** fora da faixa sobe de 7 (v2) para 29 (`salto`), e com a superior de 98 para 18. Fração com $\rho_F > 0{,}55$ na nota 10 sobe de 13,7% para 18,7%. `[E]`
- Verificação visual do `salto` (figuras de `qa_fanatics_salto/`, ampliadas): em `lc00709` a v2 estava certa (borda superior em 3,2 mm, linha vermelha no limite amarelo/branco) e o `salto` põe a linha superior a 4,39 mm e a inferior a 4,45 mm, **sobre o texto** ("Evolves from Dratini" e a linha "Illus. ... ©"); em `lc00148` o `salto` põe a borda superior a 4,07 mm, também sobre o texto, enquanto a moldura visível termina perto de 3,3 mm. Ou seja, o maior salto de cor dentro de 1,8 a 5,2 mm é muitas vezes a tinta do texto e não o limite da moldura. Os $\rho_F$ de 0,51 que o `salto` dá aos três lotes antes absurdos não são confiáveis (a largura está errada), apesar de parecerem razoáveis. `[E]`
- Erro meu: o teste sintético que me deu confiança não tinha texto impresso dentro da janela, então não podia revelar isso. Registrado em 8. A janela, o limiar e o critério do argmax eram escolhas minhas sem validação em imagem real.
- Próximo candidato (**não implementado, só proposta**): trocar o argmax pelo **primeiro** salto com $\Delta E \ge 20$ a 25 entre as médias de duas janelas de 0,25 mm, a partir de 0,8 mm, para que o texto, que vem depois da moldura, não concorra, e a variação suave de brilho do amarelo, que dá saltos pequenos, não dispare. Testar primeiro em imagens reais: os `qa_fanatics/*.jpg` são a carta retificada a 12 px/mm com 1,5 mm de margem (a mesma geometria de `processar`), com anotações finas por cima que podem ser removidas combinando duas figuras do mesmo lote (v2 e `salto`). Até lá, a medida v2 fica como oficial e os lotes com borda fora de [2,3; 4,7] mm devem ser **marcados** como medida inválida, com análise de sensibilidade (com e sem eles), nunca descartados em silêncio (risco de D13).
- Como validar qualquer nova versão: rodar a medição no cluster com `--int-modo salto` em arquivo de saída separado, comparar com a v2 nos 1309 lotes (esperado: diferença de $\rho_F$ abaixo de 0,01 nos lotes plausíveis e correção nos 105) e olhar as figuras de QA dos 105 e de uma amostra de lotes plausíveis.
- Também visto: as duas falhas de `cantos` que olhei (`cl00320`, `lc00099`) são cartas normais, com a moldura inteira visível e o slab com rótulo legível; o detector de cantos falha sem motivo aparente. As outras duas falhas da amostra não foram vistas. Causa não investigada. `[E]` quanto ao que se vê, `[pendente]` a causa.
- Consequência para a Rede 2: as frentes completas mostram o rótulo do slab com a nota legível; a retificação pelos cantos exclui o rótulo, e é preciso verificar isso nas figuras do recorte antes de treinar.


### D22. Rede 2 na Fanatics: trios `weekly`, 10 px/mm, teste de atalho em `fixed`  (30/11)  status: vigente (rodada em 30/11, job 27135, RTX 4090; resultados e leitura no fim desta seção; hiperparâmetros não ajustados)
- Decisão do usuário em 30/11: usar os **254 trios inteiramente `weekly`** (762 lotes, 3 por carta, medidos e com os três lotes `weekly`), guardar os lotes `fixed` (125 medidos: 59 de nota 10, 36 de nota 9 e 30 de nota 8) como **teste de atalho**, e retificar a **10 px/mm**. `buy-now` e `premier` ficam de fora. `[E]` para as contagens (D19, D20).
- Motivo da resolução (hipótese `[P]`, não testada): com os 5,1 px/mm do `preparar.py` do V3, uma diferença de 0,01 em $\rho$ (cerca de 0,13 mm entre bordas opostas, com $s \approx 6{,}5$ mm) equivale a cerca de 0,7 px; a 10 px/mm, a cerca de 1,3 px.
- Entrada: carta retificada pelos 4 cantos da medição (`cantos` de `medidas_fanatics.csv`, mesma homografia de `medir_borda.retificar_com_margem`), margem de 1,5 mm fora da carta, 660 x 910 px. O rótulo do slab fica fora do recorte pela geometria (verificado em 1 imagem de teste; **conferir em `qa_recorte/` nos dados reais**). Os cantos de cada lote não foram conferidos um a um; se algum estiver errado o recorte sai errado. `[pendente]`
- Alvo: nota 10 contra {9, 8} (prevalência 1/3 por construção). Folds: 5, por carta, com permutação de semente 0; cada carta tem um lote de cada nota, então os folds ficam balanceados.
- Modelos, nos mesmos folds: B0 escore $-\rho_F$; B1 regressão logística sobre as medidas geométricas (sem $\kappa$); B2 ResNet-18 pré-treinada ImageNet; B2c igual a B2 com 2 canais de coordenadas (x, y) somados à entrada, com pesos iniciais zero. Motivo de B2c (hipótese `[H]`): a ResNet com pooling global é quase invariante a translação e poderia perder a posição absoluta das bordas; os canais de coordenadas deixam a rede usar essa posição.
- Treino: AdamW, taxa $10^{-4}$, decaimento $10^{-4}$, cosseno, 20 épocas, lote 16, perda BCE com peso da classe positiva, 3 sementes (`100 s + f`). Aumento: só espelhos horizontal e vertical (preservam $\rho$). Cada imagem é padronizada por canal (média 0, desvio 1) para tirar a diferença de brilho entre `fixed` e `weekly` (D20); isso também elimina informação de brilho absoluto. Sem recorte, translação nem rotação. Hiperparâmetros **não** foram ajustados e não há conjunto de validação separado (número de épocas fixo).
- Métricas, sem calibração (o peso da classe desloca as probabilidades): AUC de 10 contra {9, 8}, AUC de 10 x 9, 10 x 8 e 9 x 8 pelo escore de "ser 10", e `top1_trio` (fração dos trios em que o lote de nota 10 tem o maior escore; acaso 1/3). IC de 95% por bootstrap sobre cartas, 2000 repetições. Reportadas em três subconjuntos: todos os lotes de treino, só os "plausíveis" (as quatro bordas medidas em [2,3; 4,7] mm, D21, pós-hoc) e o conjunto `fixed`.
- Como ler o teste de atalho: se o AUC cair muito em `fixed` em relação ao dos mesmos modelos nos folds de `weekly`, o modelo depende do estilo da foto; se for parecido, não há evidência de dependência (não é prova de ausência, pois `fixed` tem n = 125). O B0 e o B1 usam $\rho_F$ e portanto herdam o defeito de D21; a CNN não usa a medição, só os cantos.
- Ameaças conhecidas: (i) o conjunto é pequeno (254 cartas); (ii) a geração do slab e a data da foto podem correlacionar com a nota e não foram controladas (a data embutida no UUID difere um pouco entre notas, D20); (iii) o tamanho do arquivo cresce com a nota menor dentro de `weekly` (D20), o que é compatível com mais textura de superfície mas não foi testado como atalho; (iv) a CNN pode usar defeitos de superfície e de quina em vez de centralização, o que é o que se quer saber (B2 contra B0 e B1), mas então o resultado não deve ser descrito como "nota pela centralização".
- Como reproduzir (a partir de `~/pokemon`): `sbatch card-grading/redes/preparar_fanatics.sbatch`, depois `sbatch --dependency=afterok:<id> card-grading/redes/rede2_fanatics.sbatch`. Saídas: `dados_fanatics/` (cartas.npz, manifesto.csv, qa_recorte/), `rede2_fanatics_predicoes.csv`, `rede2_fanatics_resultados.json`.
- Tempo esperado (estimativa de contas, **não medida**): ResNet-18 a 660 x 910 px custa cerca de 12 vezes o de 224 x 224, ou seja cerca de 130 GFLOP por imagem em treino; com cerca de 610 imagens por fold, isso dá cerca de 80 TFLOP por época. Numa RTX 4090 com bf16 supus 3 a 5 s por época, cerca de 75 s por (variante, semente, fold) e **cerca de 40 min no total** (2 variantes x 3 sementes x 5 folds = 30 execuções), mais cerca de 3 min de preparo e 2 min de bootstrap. Se a GPU for uma 3060, cerca de 3 vezes mais (cerca de 2 h); numa T4 não há bf16 nativo e o treino corre em fp32, provavelmente acima do limite de 3 h. Por isso `rede2_fanatics.sbatch` pede `--gres=gpu:4090:1`. `[H]`
- Avisos por e-mail: os dois `.sbatch` têm `#SBATCH --mail-type=END,FAIL,TIME_LIMIT`; o endereço é passado na linha de comando com `--mail-user`, e **não** fica no arquivo, que vai para o repositório público. Não verificado se o cluster envia e-mail (teste com um job de 5 s).
- Teste feito: 23 lotes sintéticos (as 4 imagens de falha, com cantos aproximados à mão, repetidas), `preparar_fanatics.py` e `rede2_fanatics.py` em CPU com 1 época sem pré-treino e imagens reduzidas a 1/4: roda de ponta a ponta e produz os JSON e CSV; os AUC desse teste não significam nada. Um erro de `dtype` do `numpy` com `pandas` 3 (pickle de objetos) apareceu e foi corrigido.
- **QA do recorte (12 imagens de `qa_recorte/`, 5 de nota 10, 5 de nota 9 e 2 de nota 8, metade de cada coleta; não verifiquei como foram escolhidas).** As 12 cartas aparecem inteiras, sem o rótulo do slab e sem texto do slab dentro do recorte. Nas miniaturas vê-se, na margem de 1,5 mm, uma faixa escura (moldura do slab) nas laterais e embaixo em várias imagens. Os cantos de cada lote continuam sem conferência individual, e 12 de 887 imagens não excluem recortes errados nas demais. Risco `[H]`, não testado: a moldura na margem poderia servir de atalho se sua aparência variar com a geração do slab ou com a nota.
- **Resultados do job 27135** (`rede2_fanatics_resultados.json`; AUC com IC de 95% por bootstrap sobre cartas, 2000 repetições; 254 cartas, 762 lotes; `[E]`, recalculei os valores pontuais a partir de `rede2_fanatics_predicoes.csv` e batem):

| Modelo | 10 contra {9, 8} | 10 x 9 | 10 x 8 | 9 x 8 | `top1_trio` (acaso 0,333) |
|---|---|---|---|---|---|
| B0 ($-\rho_F$) | 0,623 [0,580; 0,665] | 0,616 [0,566; 0,664] | 0,630 [0,578; 0,682] | 0,522 [0,471; 0,573] | 0,453 [0,390; 0,512] |
| B1 (logística) | 0,610 [0,568; 0,651] | 0,615 [0,566; 0,662] | 0,605 [0,552; 0,653] | 0,501 [0,448; 0,554] | 0,461 [0,398; 0,520] |
| B2 (ResNet-18) | 0,724 [0,687; 0,760] | 0,676 [0,633; 0,722] | 0,772 [0,730; 0,812] | 0,625 [0,575; 0,672] | 0,579 [0,520; 0,638] |
| B2c (+ coordenadas) | 0,726 [0,689; 0,761] | 0,674 [0,629; 0,720] | 0,778 [0,735; 0,816] | 0,623 [0,575; 0,670] | 0,614 [0,555; 0,677] |

  AUC de 10 contra {9, 8} por subconjunto:

| Modelo | todos (762) | plausíveis (699) | `fixed` (125) |
|---|---|---|---|
| B0 | 0,623 [0,580; 0,665] | 0,593 [0,554; 0,634] | 0,612 [0,518; 0,707] |
| B1 | 0,610 [0,568; 0,651] | 0,580 [0,539; 0,619] | 0,570 [0,475; 0,664] |
| B2 | 0,724 [0,687; 0,760] | 0,711 [0,671; 0,748] | 0,697 [0,607; 0,779] |
| B2c | 0,726 [0,689; 0,761] | 0,712 [0,671; 0,748] | 0,691 [0,602; 0,774] |

- **Diferenças pareadas** (bootstrap por carta, 1000 repetições, feito no sandbox a partir das predições; **o código não está no repositório** `[pendente]`): B2 menos B0 = +0,102 [0,051; 0,146]; B2 menos B1 = +0,114 [0,064; 0,164]; B2c menos B2 = +0,002 [−0,010; +0,013] (10 contra {9, 8}). A diferença de `top1_trio` entre B2c e B2 (0,035) não foi testada em pareado.
- **Leitura, só o que os números sustentam:**
  - Todos os modelos ficam acima do acaso em 10 contra {9, 8} (IC sem 0,5), mas com AUC modestos: a geometria sozinha (B0, B1) dá cerca de 0,61 a 0,62, e a CNN cerca de 0,72. B1 não supera B0.
  - B2 supera B0 e B1 (IC pareado exclui 0). B2c não se distingue de B2 em AUC; a hipótese `[H]` das coordenadas (acima) não ganha apoio.
  - O B0 não separa 9 de 8 (0,522, IC contém 0,5), e separa 10 dos outros dois em grau parecido (0,616 e 0,630). Em subconjunto plausível o B0 cai de 0,623 para 0,593 (diferença de ponto, sem teste, subconjuntos não independentes); `[P]` parte do AUC de $\rho_F$ nos "todos" vinha do defeito da borda, que é mais frequente na nota 8 (D21).
  - Teste de atalho: o AUC de B2 em `fixed` (0,697) é próximo do de `weekly` (0,724) e o IC de `fixed` contém esse valor; para B0 também (0,612 contra 0,623). **Sem evidência** de dependência do tipo de URL, mas não é prova: n = 125 lotes de 114 cartas (103 com 1 lote, 11 com 2), nenhuma carta em comum com o treino, e as predições de `fixed` são médias de 15 modelos (3 sementes x 5 folds), enquanto as de treino são médias de 3 sementes fora da dobra.
  - A CNN ordena 9 acima de 8 (AUC 0,625, IC sem 0,5), embora o alvo de treino seja só "10 contra o resto"; a média do escore sobe com a nota (8: 0,24; 9: 0,35; 10: 0,55). Como o B0 não faz isso, `[H]` a rede usa sinal de condição geral (quinas, branqueamento, superfície) além da centralização. **Não se pode dizer que a CNN aprendeu centralização**, e a nota do slab depende de outros defeitos (limitação 9). Teste que distingue: treinar com a carta mascarada (só o anel de borda contra só o interior). `[pendente]`
  - Ajuste: a perda de treino cai de 0,95 a 0,99 (época 0) para 0,09 a 0,13 (época 19) nas 30 execuções, enquanto o AUC fora da dobra é 0,72: a rede memoriza o treino. Sem conjunto de validação nem ajuste de hiperparâmetros, não sei se o número é subestimado ou não; um ajuste (épocas, taxa, regularização) pode mudá-lo. `[E]` quanto à perda; o resto `[H]`.
  - Comparação com o V3 (D05: B2 0,850 em 10 contra 9; V7 só com a fonte 1,000): aqui B2 dá 0,676 em 10 contra 9. `[P]` o V3 se beneficiava de atalhos de fonte; não é comparação direta (dados, resolução e desenho diferentes).
- **Tempo real:** o log mostra 29 a 37 s por (variante, semente, fold), ou seja 30 execuções em cerca de 15 min de treino, contra a estimativa de 40 min deste diário (cerca de 1,5 s por época, não 3 a 5 s). `[E]`


### D23. Organização da pasta de dados do cluster e dos commits  (30/11)  status: vigente (comandos entregues; execução a confirmar)
- Estado visto na árvore de `~/pokemon` (enviada pelo usuário): o treino do job 27135 deixou `rede2_fanatics_resultados.json`, `rede2_fanatics_predicoes.csv` e `rede2_fanatics_27135.log`. Depois, o recorte (12 imagens) foi visto e os resultados foram lidos e registrados em D22. `[E]`
- Decisão: a raiz de `~/pokemon` mantém o que os scripts leem por **caminho relativo**: `coleta_local/`, `coleta_cluster/` (os caminhos das imagens em `registros.jsonl` e em `medidas_fanatics.csv` são relativos a esta pasta, D18), `medidas_fanatics.csv`, `qa_fanatics/`, `dados_fanatics/` (entrada de `rede2_fanatics.sbatch`), `selecionadas_parte2de2.txt` (lido por `coleta.sbatch`), `dados/`, `data/`, `resultados_roboflow/` (V3 e Rede 1: `rodar_tudo.sbatch` e `rede1_cantos.py` usam `dados/cantos.npz`), `CLAUDE.md`, `card-grading/` e `antigo/`. Passam para subpastas: logs e `resumo_cluster.txt` em `logs/`; pacotes de transferência e as pastas `entrega_*` em `entregas/`; medições auxiliares (jobs 27128, 27131, 27132 e `estatistica_imagens.csv`) em `medicoes_auxiliares/`; saídas da Rede 2 da Fanatics em `resultados_rede2_fanatics/`. Só `mv -n`, nada é apagado.
- Commits (manuais, pelo usuário), em quatro grupos: `coleta/` (`resumo_coleta.py`, `coleta.sbatch` com o `REPO` corrigido), `medida/` (`medir_coleta.py` `20499f45f2de`, `medir_coleta.sbatch`, e `medir_borda.py` `3f78402aec63` se diferir do remoto), `redes/` (os quatro arquivos `*_fanatics*`), `docs/` (este diário e `GUIA_RELATORIO.md`). **Não** commitar as cópias com o modo `salto` (D21): o código da tentativa rejeitada fica só no cluster, em `antigo/pre_pull_30nov/`, e a descrição está em D21.
- Depois do push, o clone do cluster precisa voltar a coincidir com o remoto (`git pull --ff-only`): salvar as cópias locais divergentes em `~/pokemon/antigo/pre_pull_30nov/`, descartar as modificações e remover do clone os arquivos não rastreados que colidem, conferindo os md5 da tabela da seção 4 no fim.
- `README.md` continua desatualizado (descreve só a estimativa de $\tau$, não o objetivo de D02); fica para um commit posterior.

---

## 4. Reprodutibilidade

**Ambientes.** Local: `conda env create -f environment.yml` (`pokemon_tcg`, Python 3.11, opencv-python-headless, scikit-learn, scipy, pandas, `curl_cffi`). Cluster: ambiente `ilumpy`; dentro de job SLURM, ativar com `eval "$(conda shell.bash hook)"; conda activate ilumpy`. Nó que alcança o site: `work7`. 16 CPUs disponíveis, 98 TB livres em `/home`. Versões exatas de pacotes: registrar com `pip freeze` ou `conda env export` antes do relatório. `[pendente]`

**Checksums dos scripts em 30/11/2026** (primeiros 12 caracteres do md5):

| Arquivo | md5 |
| --- | --- |
| `coleta/coleta_leiloes.py` | `3000dfa41cfe` |
| `coleta/filtrar_urls.py` | `5f2fb5417758` |
| `coleta/psa_api.py` | `f2074970b7c7` |
| `coleta/resumo_coleta.py` | `eda232394cfe` |
| `medida/detectar_amarelo.py` | `2bfe432bc36e` |
| `medida/medir_borda.py` | `3f78402aec63` oficial (jobs 27128 a 27130). A cópia com o modo `salto` (`2544dacb08f9`, rejeitado em D21) está no cluster e tem o mesmo comportamento no modo padrão (regressão 27131: diferença 0,0); não deve ir para o commit. |
| `medida/medir_coleta.py` | `20499f45f2de` oficial (jobs 27128 a 27130); a cópia `d045dccddd49` do cluster só acrescenta `--int-modo` (D21, rejeitado) e não deve ir para o commit. Deduplica lotes, ver D16; precisa ficar em `medida/` porque importa `detectar_amarelo` e `medir_borda` da própria pasta) |
| `medida/medir_coleta.sbatch` | `329209af60b4` (mede `coleta_local` e `coleta_cluster` num CSV só) |
| `conferencia/folhas_conferencia.py` | `9e239423d5a6` |
| `conferencia/incorporar_conferencia.py` | `e9cd1b770070` |
| `redes/auditoria.py` | `1af18bbf4d5e` |
| `redes/preparar.py` | `45b9d43698bd` |
| `redes/rede1_cantos.py` | `4c64be019125` |
| `redes/rede2_nota.py` | `d96e6a186e16` (V3, histórico) |
| `redes/preparar_fanatics.py` | `3c6b4b455883` |
| `redes/preparar_fanatics.sbatch` | `ecfecb6625d0` |
| `redes/rede2_fanatics.py` | `d364477c8d6f` |
| `redes/rede2_fanatics.sbatch` | `f7ee45a4d9d7` |

A cópia de `coleta.sbatch` que está no cluster é uma versão anterior à do repositório (tem `source ~/.bashrc`, sem `eval "$(conda shell.bash hook)"`). Atualizar depois que o job atual terminar.

**Comandos do fluxo.**

```bash
# 1. listar (uma vez) e filtrar offline
python ~/projects/card-grading/coleta/coleta_leiloes.py --sitemap https://www.fanaticscollect.com/sitemap.xml --listar --saida teste
python ~/projects/card-grading/coleta/filtrar_urls.py teste/urls.txt --saida teste \
    --notas 10,9,8 --idiomas english --mesma-carta --fatias 2          # semente padrão 0

# 2. coletar (local, parte 1; o cluster usa coleta.sbatch, parte 2)
python ~/projects/card-grading/coleta/coleta_leiloes.py --urls teste/selecionadas_parte1de2.txt \
    --notas 10,9,8 --max 800 --cota 300 --atraso 2 4 --atraso-img 0.5 1 --prefixo lc --saida coleta_local

# 3. medir tudo
python ~/projects/card-grading/medida/medir_coleta.py coleta_local coleta_cluster \
    --saida medidas_fanatics.csv --proc 16 --qa qa_fanatics

# 4. incorporar a conferência humana (na pasta com os 3 arquivos)
python ~/projects/card-grading/conferencia/incorporar_conferencia.py \
    conferencia.xlsx medidas_v3_v2.csv --boot 1000 --v3 conferencia_v3.xlsx
```

**Jobs de medição.** 27128 (só `coleta_cluster`, saídas `medidas_fanatics_cluster.csv` e `qa_fanatics_cluster/`) e 27129 (as duas pastas, saídas `medidas_fanatics.csv`, `qa_fanatics/` e `medir_27129.log`). Ambiente de 27129: `cv2` 5.1.0, `numpy` 2.2.6, `pandas` 3.0.2 (`[E]`, relatório do job). Os dois jobs dão resultados idênticos nas 717 cartas comuns (D19).

**Sementes e aleatoriedade.** `filtrar_urls.py` usa semente 0. `rede1_cantos.py` usa semente 0. `rede2_nota.py` usa `100*s + f` por semente $s$ e fold $f$. O bootstrap de `rede2_nota.py` usa semente 0 por padrão. Os atrasos aleatórios da coleta não têm semente (não afetam o conjunto, só o tempo).

**O que não é reproduzível só com o repositório.** Os tokens assinados das imagens da Fanatics expiram e não são deriváveis. A coleta só se reproduz refazendo as requisições; o conjunto exato fica registrado em `registros.jsonl` de cada pasta, que está fora do git. As planilhas de conferência e as fichas em PDF são dados do projeto e ficam fora do git.

---

## 5. Limitações e ameaças à validade

1. **Mudança de domínio:** scans de slab contra fotos de celular (D02). Magnitude não medida. `[H]`
2. **Sem verdade de referência** para as nossas cartas (1.4).
3. **Atalhos possíveis na Rede 2:** fonte da imagem, rótulo do slab, idioma, identidade da carta. Mitigados por D07 e pelo baseline V7. Na Fanatics, o teste em `fixed` não mostrou dependência do tipo de URL, mas com n = 125 (D22); a moldura do slab na margem do recorte não foi testada como atalho.
4. **Borda interna** ainda é a principal fonte de erro da medida (D10).
5. **Seleção por qualidade** pode enviesar contra cartas descentradas (D13).
6. **Tamanho amostral:** a conferência humana tem 143 cartas; IC de AUC e $\tau$ são largos (D12).
7. **Limiares PSA e TAG** transcritos sem conferência na fonte (seção 2).
8. **Fanatics Collect:** o conjunto é de lotes vendidos em leilão, que pode ter vieses próprios (por exemplo, quais cartas e notas chegam a ser leiloadas). Não foi medido. `[H]`
9. A nota do slab reflete defeitos além da centralização. O modelo do elo mais fraco trata isso como $h$ não observado, o que torna $\tau$ uma estimativa do limiar efetivo, não do limiar publicado.

---

## 6. Guia para o relatório

**Atenção: esta seção é anterior a D19 a D22. O guia atualizado, organizado por seção do relatório, está em `docs/GUIA_RELATORIO.md`.**

Pode-se afirmar: a medida v2 corrige o recuo de cerca de 1 mm dos cantos (D10); 74% das medidas conferidas foram aceitas, com queda em baixa resolução (D11); o $\tau$ do V3 não é identificado (D12).

Não se pode afirmar, até haver evidência nova: que a v2 reduziu os erros da v1 de forma mensurável nas conferências (D11); qualquer valor de $\tau$ (D12); que a Rede 1 supera o método clássico (D04, D14); desempenho em fotos de celular (D02).

---

## 7. Pendências

- [x] Coleta local terminou em 30/11: 750 de 750 URLs registradas, 729 lotes aceitos (nota 10: 244, nota 9: 242, nota 8: 243), prefixo `lc`. 21 URLs foram recusadas pelo próprio coletor (motivos a levantar em `registros.jsonl`). As contagens por nota diferem, então há cartas sem o trio completo 10, 9 e 8: contar quantos trios completos restam.
- [x] Coleta do cluster terminou em 30/11 (prefixo `cl`, job 27122): 724 registros aceitos, dos quais 7 são repetições idênticas; **717 lotes aceitos únicos** de 750 URLs (nota 10: 243, nota 9: 239, nota 8: 235) e 33 recusas (16 sem JSON-LD, 16 treinador/energia, 1 coleção fora do escopo). Local: 729 aceitos únicos (nota 10: 244, nota 9: 242, nota 8: 243), sem repetições. **Total das duas máquinas: 1446 lotes únicos** (nota 10: 487, nota 9: 481, nota 8: 478). Conferido com `resumo_coleta.py` (md5 `eda232394cfe`) no cluster. Trios completos pela chave do filtro: `[pendente]` (rodar `resumo_coleta.py`).
- [ ] Confirmar D16 (identidade pelo título, 436 trios, 384 após a medição) e rodar `coleta/resumo_coleta.py` para listar os grupos em que o filtro misturou variantes.
- [x] Duplicatas do cluster: 7 registros repetidos, sem conflito de id de lote (D16). Falta só rodar o mesmo teste na coleta local (750 registros para 750 URLs, sem repetição esperada).
- [x] Contagem por tipo de URL e nota feita (D20): `fixed` está concentrado na nota 10 (68 contra 38 e 33). Falta checar estatística de imagem (largura, altura, tamanho do arquivo, brilho) por tipo e por nota, e decidir o subconjunto de treino (D20).
- [x] Medição de todos os lotes feita em 30/11 (D19): 1309 de 1446 medidos, 90,5%.
- [x] Modo `salto` validado no cluster e **rejeitado** (D21). Falta uma correção que funcione para a borda interna superior (candidato em D21); até lá, marcar os lotes com borda fora de [2,3; 4,7] mm e fazer análise de sensibilidade antes de recalcular AUC, diferenças intra-carta e $\tau$.
- [x] `preparar_fanatics.sbatch` e `rede2_fanatics.sbatch` rodados (job 27135); `qa_recorte/` visto (12 imagens, D22).
- [x] `rede2_fanatics_resultados.json` lido e registrado em D22 (B2 cerca de 0,72, B0 e B1 cerca de 0,61 a 0,62, `fixed` sem queda).
- [ ] Ablação por máscara (só anel de borda contra só interior) para saber se a CNN usa centralização (D22). Cerca de 8 min por variante, pela medida do log.
- [ ] Ajuste de hiperparâmetros da Rede 2 com validação interna (épocas, taxa, regularização); hoje há sobreajuste claro (D22).
- [ ] Guardar no repositório o código da análise pareada (B2 contra B0, B1) e de recálculo dos AUC a partir das predições.
- [ ] Investigar por que o detector de cantos falha nos 137 lotes (duas imagens olhadas são cartas normais).
- [x] Figuras de QA: vistas 7 de nota 10 e 2 falhas (D21). Falta: ver as figuras de controle de qualidade restantes: (i) uma amostra dos 137 lotes com falha de `cantos`, (ii) os 60 lotes de nota 10 com $\rho_F > 0{,}55$, (iii) uma amostra aleatória. Sem isso, as hipóteses de D19 sobre o limite de 0,55 ficam abertas.
- [ ] Bootstrap por carta para os AUC de $\rho_F$ e para as diferenças intra-carta de D19; guardar o código de análise no repositório.
- [ ] Decidir se a Rede 1 serve para resgatar os 137 lotes sem cantos (só depois da avaliação contra as 143 conferidas).
- [ ] Analisar os resultados do job 27108 (Rede 1) e anotar números em D04.
- [ ] Avaliar a Rede 1 contra as 143 cartas conferidas (D13, D14).
- [ ] Decidir sobre retreino da Rede 1 e sobre a extensão a 8 pontos.
- [ ] Estimar $\tau$ na Fanatics com o modelo da seção 2 e reportar com IC.
- [ ] Definir quais cartas nossas serão fotografadas (WOTC ou modernas) e como se avalia (1.4).
- [ ] Conferir os limiares PSA e TAG na fonte oficial.
- [ ] Limpeza do clone do cluster antes do próximo `git pull`: apagar `coleta/medir_coleta.py` (cópia solta idêntica à de `medida/`), descartar a modificação local de `medida/medir_coleta.py` (`git checkout -- medida/medir_coleta.py`, só depois de o commit do usuário estar no remoto) e apagar as cópias avulsas de `resumo_coleta.py` e `medir_coleta.sbatch`.
- [x] `coleta/coleta.sbatch`: o padrão de `REPO` apontava para `$HOME/card-grading`, mas no cluster o clone fica em `~/pokemon/card-grading`. Corrigido na cópia do repositório (a coleta atual já terminou, então não afetou resultados). Auditoria feita pelo Claude Code do cluster: os arquivos de `antigo/` são cópias idênticas às do clone, exceto `medir_borda.py` (antigo + opções v2, mesmos padrões) e `coleta.sbatch`.
- [ ] Reorganizar `~/pokemon` no cluster e sincronizar o clone de lá com o remoto (D23): comandos entregues em 30/11, confirmar execução e rodar a checagem de md5.
- [ ] Registrar versões exatas dos pacotes (seção 4).
- [ ] Tornar o coletor robusto a queda de rede (`coleta_leiloes.py`): hoje uma exceção de rede na página é só "pulado" e o laço segue sem pausa, e uma exceção ao baixar imagem não é tratada (derruba o processo e deixa arquivo de 0 byte). Proposta: capturar a exceção da imagem, não gravar arquivo vazio, e parar após N falhas seguidas. Aplicar só depois que as coletas terminarem, para não mudar o md5 do script em uso.
- [ ] Atualizar o `README.md`, que ainda descreve só a estimativa de $\tau$ e não o uso final em fotos de celular (D02).

---

## 8. Histórico de erros e correções

- Filtro por sitemap devolveu 114 mil URLs com cartas estrangeiras e slugs fora do escopo. Corrigido com a análise do slug offline (`filtrar_urls.py`).
- Medida v1 com cantos recuados em cerca de 1 mm e borda externa presa. Corrigida na v2 (D10).
- Hipótese errada do assistente de que cartas europeias seriam de nota baixa. Refutada nos dados (D08).
- Afirmação exagerada de bloqueio certo se o cluster fizesse todas as requisições. Corrigida: o gargalo é o servidor de páginas, e o argumento é de taxa, não de certeza (D09).
- `git clone` executado no cluster criou um clone quase vazio em `~/pokemon/card-grading`. Corrigido atualizando o remoto e a branch.
- Cabeçalho `From` com um e-mail de exemplo literal nas duas máquinas. Corrigido reiniciando (D09).
- `rsync` para o host `heisenberg` falhou porque o nome do prompt não era o endereço do ssh. Usar o endereço real de `~/.ssh/config`.
- 30/11: o usuário ativou o modo avião sem querer durante a coleta local. Pela leitura do código (não por observação do que de fato ocorreu), uma falha de rede na página gera "pulado" sem registro, então o lote é retomado depois; uma falha ao baixar imagem encerra o processo e pode deixar um arquivo de 0 byte, também sem registro. Em ambos os casos `registros.jsonl` não é corrompido e a retomada é segura. O que ocorreu na prática: o processo local terminou normalmente (`Concluído`) e `registros.jsonl` ficou com 750 linhas para 750 URLs. Como uma página pulada por falha de rede não gera registro, nenhuma URL foi perdida. `[E]` Não verificado: arquivos de 0 byte em `coleta_local/imagens` e se houve linhas `pulado:` no log.
- Comando com `--boot` sem número, no `incorporar_conferencia.py`. O parâmetro exige um inteiro (padrão 1000).
- Erro padrão do AUC citado inicialmente como 0,06 por engano: era o erro padrão sob a hipótese nula. O valor adequado em $A = 0{,}88$ é cerca de 0,044 (D13).
- 30/11: afirmei antes que os trios "poderiam ser mais" de 1308 lotes, por cartas com mais de um lote por nota. Medido: exatamente 1 lote por carta e nota (D19), então são 1308. E o total "436" era a soma de 219 (local) e 217 (cluster), que se confirma como união porque nenhuma carta está nas duas pastas.
- 30/11: propus o modo `salto` (D21) com base num teste sintético que eu mesmo desenhei, com um gradiente de brilho copiado dos valores reais e sem texto impresso. Na validação com imagens reais (jobs 27131 e 27132) ele errou em lotes que a v2 media certo, pondo a borda sobre o texto da carta. Rejeitado. Lição registrada: um teste sintético que reproduz o defeito conhecido não valida a correção; a validação precisa de imagens reais com a mesma estrutura que a de produção (texto, arte, moldura).
- 30/11: disse que 60 lotes de nota 10 com $\rho_F > 0{,}55$ poderiam ser tolerância da PSA ou erro do detector; as figuras mostraram que ao menos os de maior $\rho_F$ eram erro do detector (D21).
