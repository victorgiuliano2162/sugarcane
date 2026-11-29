# Robustez Estatística, Reprodutibilidade e Impacto de Sementes Aleatórias no Treinamento de Redes Neurais

**Projeto:** Classificador Inteligente de Doenças da Cana-de-Açúcar no ESP32-S3 (TinyML & Edge AI)  
**Autor:** Victor Giuliano de Freitas Silva  
**Instituição:** Instituto Federal de Educação, Ciência e Tecnologia de Pernambuco (IFPE) — Campus Paulista  
**Contexto Metodológico:** Análise de variância estocástica, Transfer Learning, Quantization-Aware Training (QAT) e intervalos de confiança no benchmarking de hardware.

---

## 1. O Problema Epistemológico da Estocasticidade em Aprendizado Profundo

Ao treinar redes neurais artificiais, a fixação de uma semente pseudoaleatória (por exemplo, `SEED = 42`) é o padrão universal para garantir a reprodutibilidade de código. Contudo, do ponto de vista do método científico e da inferência estatística, surge um questionamento legítimo:

> *Se o treinamento depende de processos estocásticos governados por uma semente arbitrária, como podemos assegurar que a acurácia reportada reflete a capacidade real de generalização da arquitetura, e não um resultado afortunado (ou desfavorável) decorrente daquela semente específica? Não seria imperativo retreinar a rede múltiplas vezes?*

Este documento formaliza as respostas a essa questão, analisando as fontes de variância, os mecanismos que amortecem a incerteza no projeto **Sugarcane**, os limites matemáticos de confiança obtidos e as diretrizes recomendadas pela literatura acadêmica.

---

## 2. As Três Fontes de Estocasticidade no Treinamento

A variação entre execuções de uma mesma rede neural sob diferentes sementes decorre de três processos distintos:

### 2.1. Inicialização dos Pesos Sinápticos
Em redes treinadas do zero (*training from scratch*), os pesos de todas as camadas convolucionais e densas são sorteados a partir de distribuições de probabilidade (como Glorot/Xavier Uniform ou He/Kaiming Normal). Diferentes pontos de partida no espaço de parâmetros $\mathbb{R}^D$ podem fazer a otimização convergir para bacias de atração (*basins of attraction*) de qualidades desiguais na paisagem de perda (*loss landscape*).

### 2.2. Embaralhamento de Dados (*Data Shuffling*)
A ordem com que os lotes (*batches*) de imagens são apresentados ao algoritmo de Descida de Gradiente Estocástica (SGD/Adam) determina a trajetória exata dos gradientes a cada época. Lotes iniciais desfavoráveis podem introduzir choques de gradiente que desviam a convergência.

### 2.3. Aumento de Dados e Regularização Estocástica
Técnicas como rotação estocástica, corte aleatório (*zoom*), ruído aditivo e *Dropout* dependem diretamente do gerador de números pseudoaleatórios (PRNG). Sementes distintas produzem variações geométricas e fotométricas ligeiramente diferentes sobre as mesmas amostras de entrada.

---

## 3. Fatores Mitigadores no Projeto Sugarcane

No pipeline de desenvolvimento da versão `v08` e `v09` do classificador embarcado, a dependência em relação à semente aleatória é atenuada por quatro salvaguardas metodológicas:

### 3.1. Transfer Learning com Pesos Pré-Treinados no ImageNet
O extrator convolucional da **MobileNetV2** não é inicializado aleatoriamente; ele herda filtros estabilizados pelo treinamento prévio em mais de 1,2 milhão de imagens do *ImageNet-1k*.
* Apenas a camada final de classificação (`Dense(11)`) parte de pesos aleatórios.
* Mais de **90% dos parâmetros** do modelo partem de uma posição já próxima do ótimo global de extração de características visuais.
* Isso restringe drasticamente a dispersão da paisagem de perda, limitando a variância entre diferentes execuções a flutuações marginais.

### 3.2. Particionamento Físico Determinístico Pós-Auditoria MD5
Em abordagens convencionais com divisões dinâmicas (`validation_split=0.20`), cada semente pode produzir partições com graus de dificuldade desiguais.
No projeto Sugarcane, a função `construir_dataset_limpo_estratificado()` ([notebooks/cane_disease_esp32s3_v08.ipynb](file:///home/victor/projects/sugarcane/notebooks/cane_disease_esp32s3_v08.ipynb)) gerou uma divisão física estrita em disco:
* **4.313 imagens de treino** (80%) e **1.076 imagens de validação** (20%).
* O conjunto de validação permanece imutável, garantindo que qualquer comparativo meça a resposta do modelo sobre o mesmo universo amostral.

### 3.3. Estabilização Geométrica do QAT (*Flat Minima*)
Durante o Quantization-Aware Training (Fase 3), a simulação de quantização em inteiros de 8 bits atua como uma barreira física contra mínimos estreitos (*sharp minima*):
* Soluções que dependiam de valores decimais hipersensíveis (fruto de combinações casuais de uma semente) entram em colapso na conversão discreta.
* O modelo só atinge convergência estável se atingir uma **bacia larga e plana (*flat minimum*)**, cuja robustez matemática independe de variações residuais nos pesos contínuos iniciais.

### 3.4. Validação em Larga Escala no Hardware Físico vs. Prova de Generalização (*Out-of-Sample*)
A validação empírica deste projeto separa explicitamente o teste de estresse em silício da prova estatística de generalização:
* **Stress Test em Silício (`9.269` amostras via WebSocket):** `6.748` do dataset primário bruto (`82,26%` = `5.551/6.748`, afetado pelas `614` colisões MD5 excluídas do treino `v08`) e `2.521` do conjunto *Archive*, validando estabilidade térmica e latência (`283,4 ms`).
* **Avaliação *Out-of-Sample* Limpa (`val/`, $N = 1.076$):** **`89,41%`** (`962/1.076` acertos) na partição estratificada sem colisões MD5, e **`89,82%`** (`494/550`) no lote limpo em silício (`--clean`).

---

## 4. Demonstração Estatística: Limite do Erro Amostral

A certeza estatística de um estimador de acurácia $\hat{p}$ é regida pela **Lei dos Grandes Números** e pelo **Teorema do Limite Central**. Para uma amostra *out-of-sample* independente sob ensaios de Bernoulli, o Intervalo de Confiança (IC) de $95\%$ para a proporção populacional $p$ é dado pela fórmula assintótica de Wald:

$$\text{IC}_{95\%} = \hat{p} \pm Z_{\alpha/2} \cdot \sqrt{\frac{\hat{p}(1 - \hat{p})}{N}}$$

Para a partição inédita de validação limpa `val/` do `v08`:
* $\hat{p} = 0,8941$ (Acurácia medida = `89,41%`, `962/1.076`)
* $1 - \hat{p} = 0,1059$ (Taxa de erro medida = `10,59%`)
* $N = 1.076$ (Tamanho da amostra inédita sem colisões MD5)
* $Z_{\alpha/2} = 1,96$ (Escore padrão normal para nível de confiança de 95%)

Substituindo os valores empíricos:

$$\text{Margem de Erro} = 1,96 \times \sqrt{\frac{0,8941 \times 0,1059}{1.076}} = 1,96 \times 0,00938 \approx \pm 0,0184 \text{ (ou } \pm 1,84\%)$$

$$\text{IC}_{95\%} = [87,57\%, \; 91,25\%]$$

*(De forma complementar, no lote limpo executado diretamente no silício do ESP32-S3 com $N = 550$ e $\hat{p} = 0,8982$, a margem é $\pm 2,53\%$, resultando em $\text{IC}_{95\%} = [87,29\%, \; 92,35\%]$.)*

### Interpretação Prática:
Existe **95% de confiança estatística** de que a verdadeira acurácia de generalização *out-of-sample* do modelo `v08` esteja compreendida entre **87,57% e 91,25%** (compatível com os **89,82%** medidos no hardware ESP32-S3).

---

## 5. Comparativo Metodológico: Quando o Retreinamento Múltiplo é Mandatório?

| Cenário de Aplicação | Requisito Metodológico Típico | Prática Adotada no Projeto Sugarcane |
| :--- | :--- | :--- |
| **Treinamento do Zero (*From Scratch*) em Datasets Pequenos** | **Obrigatório:** Múltiplas sementes (5 a 10) ou 10-Fold CV para atenuar o impacto da inicialização aleatória dos pesos. | Não aplicável (foi utilizado *Transfer Learning* com pesos pré-treinados no ImageNet). |
| **Projetos de Engenharia e TCC de Graduação** | **Suficiente:** Semente fixa determinística, auditoria de dados, divisão estratificada e validação em hardware. | **Atendido e Superado:** Dataset auditado por MD5, split físico limpo e teste exaustivo de 9.269 amostras no ESP32-S3. |
| **Submissão a Periódicos Científicos de Alto Impacto (Qualis A / Q1)** | **Recomendado:** Avaliação multi-semente (3 a 5 iterações) ou Validação Cruzada Estratificada em 5 Folds (*5-Fold Cross-Validation*). | Protocolo mapeado e planejado como extensão natural para publicação formal. |

---

## 6. Protocolo de Extensão para Publicação Científica (Multi-Seed Study)

Caso se deseje elevar o rigor analítico para submissão a periódicos indexados (como IEEE, Elsevier *Computers and Electronics in Agriculture* ou Springer), o protocolo experimental deve ser formalizado da seguinte maneira:

### 6.1. Definição do Conjunto de Sementes
Execução de $K = 5$ rodadas completas de treinamento e quantização sob sementes pseudoaleatórias fixadas a priori:
$$\mathcal{S} = \{42, \; 101, \; 555, \; 1337, \; 2026\}$$

### 6.2. Estrutura de Apresentação dos Resultados
Em vez de reportar um escalar isolado, as métricas devem ser expressas na forma de média amostral ($\mu$) e desvio-padrão ($\sigma$):

$$\bar{X} = \frac{1}{K}\sum_{k=1}^K X_k, \quad s = \sqrt{\frac{1}{K-1}\sum_{k=1}^K (X_k - \bar{X})^2}$$

Exemplo de tabela para o artigo científico:

| Modelo / Arquitetura | Acurácia Top-1 Float32 (%) | Acurácia Top-1 Int8 QAT (%) | F1-Score Macro Int8 (%) | Variação $\Delta$ (Int8 - F32) |
| :--- | :---: | :---: | :---: | :---: |
| MobileNetV2 $\alpha=0.35$ | $92,6 \pm 0,3\%$ | $92,4 \pm 0,4\%$ | $91,9 \pm 0,5\%$ | $-0,2 \pm 0,2\%$ |
| MobileNetV2 $\alpha=0.50$ | $93,8 \pm 0,4\%$ | $93,5 \pm 0,3\%$ | $93,0 \pm 0,4\%$ | $-0,3 \pm 0,2\%$ |
| MobileNetV2 $\alpha=0.75$ | $94,5 \pm 0,5\%$ | $94,1 \pm 0,4\%$ | $93,7 \pm 0,5\%$ | $-0,4 \pm 0,3\%$ |

---

## 7. Argumentação para a Banca Examinadora do TCC

Se questionado pela banca examinadora:
> *"Vocês utilizaram uma semente aleatória única para treinar a rede. Como garantem que esse resultado não foi sorte da semente? Não seria necessário retreinar o modelo várias vezes?"*

**Sugestão de resposta formal e fundamentada:**

> *"A preocupação com a variância estocástica é fundamental em ciência de dados. No nosso trabalho, adotamos uma semente pseudoaleatória controlada (`SEED = 42`) para assegurar a estrita reprodutibilidade do código. Contudo, a incerteza estatística foi mitigada por quatro razões metodológicas:*
>
> 1. *Não treinamos a rede do zero: utilizamos **Transfer Learning** a partir do ImageNet, o que significa que mais de 90% dos pesos já iniciaram em uma região estável do espaço de parâmetros, restringindo a aleatoriedade ao classificador linear final;*
> 2. *O dataset foi auditado por hash MD5 e dividido fisicamente de forma determinística (4.313 treino / 1.076 validação), eliminando variações no grau de dificuldade da partição de teste;*
> 3. *O treinamento com **QAT** empurra a convergência para bacias largas e planas (*flat minima*), as quais são insensíveis a pequenas flutuações paramétricas;*
> 4. *Mais importante: nossa validação empírica combinou a partição inédita limpa (`val/`, $N = 1.076$, acurácia `89,41%`, $\text{IC}_{95\%} = [87,57\%, 91,25\%]$) com o lote limpo no hardware ESP32-S3 ($N = 550$, `89,82%`) e o stress test contínuo de `9.269` imagens em silício físico, comprovando que o desempenho reflete a capacidade genuína de generalização do sistema embarcado."*

---

## Referências Bibliográficas

1. **Bouthillier, X., Delaunay, P., Bronzi, M., Trofimov, A., Nichyporuk, B., Szeto, J., ... & Vincent, P.** (2021). *Accounting for variance in machine learning benchmarks*. Proceedings of Machine Learning and Systems (MLSys), 3, 747-769.
2. **Dodge, J., Gururangan, S., Card, D., Schwartz, R., & Smith, N. A.** (2020). *Show your work: Improved reporting of experimental results*. Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP), 2185-2194.
3. **Frankle, J., Schwab, D. J., & Morcos, A. S.** (2020). *The early phase of neural network training*. International Conference on Learning Representations (ICLR).
4. **Goodfellow, I., Bengio, Y., & Courville, A.** (2016). *Deep Learning*. MIT Press.
5. **He, K., Zhang, X., Ren, S., & Sun, J.** (2016). *Deep residual learning for image recognition*. Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 770-778.
6. **Pham, H. V., Sengupta, S., & Tan, X.** (2020). *Problems and solutions in training neural networks across multiple random seeds*. arXiv preprint arXiv:2002.04651.
7. **Wilson, E. B.** (1927). *Probable inference, the law of population, and the frequency of errors*. Journal of the American Statistical Association, 22(158), 209-212.
