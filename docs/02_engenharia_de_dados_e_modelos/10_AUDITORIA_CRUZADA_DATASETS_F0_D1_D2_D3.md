# Auditoria Científica Cruzada dos Datasets (`F0`: `D1 × D2 × D3`)

**Data de Execução:** `2026-12-22 21:04:41`  
**Script Reprodutível:** [`scripts/audit_cross_dataset_f0.py`](../../scripts/audit_cross_dataset_f0.py)  
**Escopo:** Validação de integridade dos conjuntos `D1` (`19.926` imgs), `D2` (`6.748` imgs) e `D3` (`2.521` imgs), auditoria de equivalência de classes `D2-B1` e recálculo desagregado das métricas OOD/ECE nos 6 CSVs `v11_0*_P1.csv` — estabelecendo a régua científica oficial antes da PoC **`ESP-DL` (`M4`)** e do treinamento **`v12` (`M3`)**.

---

## 0. Datasets Auditados, Definições e Metodologia

### 0.1. Identificação Completa dos Datasets (`D1`, `D2` e `D3`)

| Código | Nome Completo do Dataset (Origem Local) | Variável de Ambiente / Pasta | Total | Classes / Estrutura | Papel na Avaliação `v11` |
| :-: | :--- | :--- | :-: | :--- | :--- |
| **`D1`** | **Sugarcane Plant Diseases Dataset** (`Sugarcane_leafs`) | `SUGARCANE_D1_ROOT` (`.../Sugarcane Plant Diseases Dataset/Sugarcane_leafs`) | **`19.926`** | **6 classes:** `BacterialBlights`, `Healthy`, `Mosaic`, `RedRot`, `Rust`, `Yellow` | Base de treino/validação/teste hold-out cego da geração `v11` (close-ups macro de folha única, com *augmentation* offline no dataset original). |
| **`D2`** | **Sugarcane Leaf Image Dataset** (`Sugarcane leaf image dataset-20261106...`) | `SUGARCANE_D2_ROOT` (`.../Sugarcane leaf image dataset`) | **`6.748`** | **11 classes** organizadas em 3 blocos lógicos:<br>• **`D2-B1` (4 equivalentes):** `Healthy Leaves` (`→ Healthy`), `BrownRust` (`→ Rust`), `Viral Disease` (`→ Mosaic`), `Yellow Leaf` (`→ Yellow`)<br>• **`D2-B2` (4 similares foliares):** `Banded Chlorosis`, `Grassy shoot`, `Brown Spot`, `Pokkah Boeng`<br>• **`D2-B3` (3 True OOD):** `Sett Rot`, `smut`, `Dried Leaves` | Base independente usada nas gerações `v07`–`v10`. Na `v11`, `D2-B1` mede generalização *cross-domain* e `D2-B3` fornece amostras **Out-of-Distribution (OOD)** reais. |
| **`D3`** | **Sugarcane Archive** (`sugar-cane/archive`) | `SUGARCANE_D3_ROOT` (`.../sugar-cane/archive`) | **`2.521`** | **5 classes:** `Healthy` (`522`), `Mosaic` (`462`), `RedRot` (`518`), `Rust` (`514`), `Yellow` (`505`) | Originalmente tratado no `P1` como teste de invariância de enquadramento/origem; auditado nesta etapa quanto à sobreposição com `D1`. |

### 0.2. Glossário Técnico e Definições das Métricas

- **Hash Criptográfico `MD5`:** assinatura exata de 128 bits sobre os bytes do arquivo. Qualquer alteração mínima (recompressão JPEG→PNG, redimensionamento, espelhamento ou mudança de metadado EXIF) gera um MD5 completamente diferente — portanto, `MD5 = 0%` **não garante** ausência de imagens repetidas.
- **`dHash` (Difference Hash) 64-bit:** assinatura perceptual baseada na estrutura visual da imagem. A imagem é convertida para escala de cinza, redimensionada para `9×8` pixels e cada bit registra se o pixel à direita é mais claro que o pixel à esquerda (`8×8 = 64` bits). É robusto a recompressão, mudança de formato e redimensionamento.
- **Invariância ao Grupo Diedral $D_4$:** conjunto das **8 simetrias rígidas de um quadrado** (4 rotações de `0°/90°/180°/270°` × 2 estados de espelhamento horizontal). Para detectar imagens giradas ou espelhadas por *data augmentation*, computamos os 8 `dHash` de cada imagem de consulta e tomamos a menor distância contra `D1`: $d_{D_4}(x, D_1) = \min_{g \in D_4,\, y \in D_1} \text{Hamming}(g(x), y)$.
- **Distância de Hamming (`d`):** número de bits diferentes (de `0` a `64`) entre dois `dHash`. `d = 0` indica estrutura visual idêntica; `d ≤ 4` indica quase-duplicata forte; `d ≤ 6` indica quase-duplicata moderada (ex.: recorte leve).
- **Vazamento *Cross-Dataset* (*Data Leakage*):** quando imagens usadas na avaliação de "generalização externa" derivam das mesmas fotos originais presentes no conjunto de treinamento, inflando artificialmente a acurácia medida.
- ***Domain Shift* (Deslocamento de Domínio):** mudança na distribuição visual entre treino e teste (ex.: close-up macro de folha única em `D1` vs. moita em campo aberto ou folha fina sobre bancada branca em `D2-B1`), mesmo quando o rótulo semântico da doença é equivalente.
- **OOD (*Out-of-Distribution*):** amostras de classes que o modelo nunca viu no treino (`D2-B3`: `Sett Rot`, `smut`, `Dried Leaves`) e que deveriam gerar alta incerteza / baixa confiança para permitir rejeição segura.
- **Escores de Incerteza OOD:**
  - **`1 - MSP` (*Maximum Softmax Probability*):** $1 - \max_c p(c)$ — quanto menor a confiança máxima, maior o escore OOD.
  - **Entropia de Shannon:** $H(p) = -\sum_c p(c)\log_2 p(c)$ — mede a dispersão da distribuição de probabilidades entre as 6 classes.
  - **`1 - Margem`:** $1 - (p_{(1)} - p_{(2)})$ — mede quão próximas estão a 1ª e a 2ª classes mais prováveis.
- **`AUROC OOD` (*Area Under the ROC Curve*):** probabilidade de o escore de incerteza atribuir um valor maior a uma amostra OOD do que a uma amostra em-domínio (ID). `50%` = acaso puro; `100%` = separação perfeita.
- **`FPR@95%TPR`:** taxa de falsos positivos (amostras ID rejeitadas por engano) quando o limiar é ajustado para capturar `95%` das amostras OOD. **Quanto menor, melhor.**
- **`ECE` (*Expected Calibration Error*, 10 bins):** diferença média ponderada entre a confiança declarada pelo modelo e a acurácia real observada em cada faixa de confiança. **Quanto menor, melhor** (modelo bem calibrado).

---

## 1. Sumário Executivo (Principais Achados e Como Foram Possibilitados)

1. **Sobreposição `D3 → D1` (`2.521` imagens — ACHADO CRÍTICO):** **`0` (0,0%)** duplicatas exatas MD5, porém **`2.504` (99,33%)** com `dHash(D4) = 0` e **`2.521` (100,00%)** com `d ≤ 4` (**`2.516/2.521 = 99,80%`** na mesma classe). A inspeção visual confirma que **`D1` foi gerado por *data augmentation* offline (`resized_`, `flipped_horiz_`, `zoomed_`, grayscale) diretamente sobre as imagens-fonte de `D3`**. Na amostra avaliada no `P1` (`230` imgs), **`100%` (230/230)** estão sobrepostas a `D1` (**`0` imagens inéditas**): portanto, os `93,91%` em `D3` **não medem generalização externa**, apenas invariância a recompressão/enquadramento sobre o mesmo conjunto-fonte.
2. **Sobreposição `D2 → D1` (`6.748` imagens):** **`0` (0,0%)** duplicatas MD5 e apenas **`35` (0,52%)** com `d = 0`. Embora `2.191` (`32,47%`) tenham `d ≤ 6`, apenas **`168/2.191` (`7,67%`)** coincidem em classe (esperado por acaso em fotos de folha fina sobre bancada clara de baixo gradiente horizontal), confirmando que **`D2` é um domínio genuinamente independente de `D1`**.
3. **Desagregação OOD (`AUROC` por Entropia, campeão `01`):** ao separar os regimes em vez de misturá-los, o `AUROC OOD` em-domínio (**`D1 vs D2-B3`**) salta para **`86.25%`** (`FPR@95%TPR = 36.11%`, `ECE D1 = 2.42%`), enquanto no regime *cross-domain* (**`D2-B1 vs D2-B3`**) cai para **`52.34%`** (`FPR@95%TPR = 87.75%`, `ECE D2-B1 = 44.88%`). O valor agregado publicado antes (`~67,8%`) era uma média distorcida entre dois regimes opostos!
4. **Auditoria de `D2-B1` (`21.0%` no campeão `01`):** a queda severa não é uniforme entre as 4 classes — os resultados abaixo isolam exatamente quais pares sofrem *domain shift* fotométrico/enquadramento e quais sofrem colapso de rótulo/sintomatologia.

### 1.1. Como Cada Achado Foi Possibilitado (Cadeia de Evidência)

| Achado | Por que estava oculto antes | Mecanismo da Auditoria `F0` que o revelou |
| :--- | :--- | :--- |
| **`D3 ⊂ D1` (`100%` com `d ≤ 4`)** | A auditoria anterior usava apenas `MD5` exato; como `D1` contém versões redimensionadas/espelhadas/recompactadas das fotos `.jpeg` de `D3`, o `MD5` dava `0%`. | Combinação de **`dHash` 64-bit invariante às 8 simetrias de $D_4$** vetorizado sobre todas as `29.195` imagens + verificação da **taxa de concordância de classe (`99,80%`)** + **prancha visual pareada** (`fig_f0_exemplos_sobreposicao_d1_d3.png`) exibindo explicitamente `D3: healthy (1).jpeg` ↔ `D1: resized_healthy (1).jpeg`. |
| **`D2` é independente de `D1`** | O percentual bruto de `d ≤ 6` em `D2 → D1` (`32,47%`) poderia sugerir sobreposição se lido isoladamente. | Cruzamento de **taxa de coincidência de classe nos vizinhos `d ≤ 6` (`7,67%` em `D2` vs. `99,80%` em `D3`)** + `d = 0` de apenas `0,52%` + histograma comparativo (`fig_f0_ood_e_sobreposicao.png`), mostrando que o sinal em `D2` é ruído de fundo uniforme (bancada branca) e não cópia de fotos. |
| **Colapso de `D2-B1` = *Domain Shift* de enquadramento/fundo** | Apenas a acurácia agregada (`21,0%`) não distinguia entre rótulos errados no dataset e mudança visual de câmera/cenário. | Triangulação de 3 evidências: (i) **matriz de confusão por subpasta** (`Healthy Leaves → 60% RedRot`; `Viral Disease → 50% Yellow`; `Yellow Leaf → 68% acerto`); (ii) **perfil fotométrico/geométrico** (`RGB médio ~158` em `D2-B1` vs. `~120` em `D1`); e (iii) **prancha visual lado a lado** (`fig_f0_prancha_d1_vs_d2_b1.png`) revelando close-up macro em `D1` vs. moita/bancada branca em `D2-B1`. |
| **Dois regimes opostos no `AUROC OOD` (`86,25%` vs. `52,34%`)** | O cálculo anterior agregava `D1 + D2-B1` como um único conjunto "ID" contra `D2-B3` ("OOD"), produzindo `~68%` e mascarando a real capacidade OOD em-domínio. | Recálculo exato da curva ROC (`AUROC` e `FPR@95%TPR` por `Entropia`, `1-MSP` e `1-Margem`) e `ECE` nos **6 CSVs `P1`** mantendo **`D1 vs D2-B3`** estritamente separado de **`D2-B1 vs D2-B3`**. |

---

## 2. Etapa 1.1 — Sobreposição `D1 × D3` e `D1 × D2` (MD5 + `dHash` Invariante a $D_4$)

Cada imagem teve seu `dHash` 64-bit horizontal computado nas **8 simetrias do grupo diedral $D_4$** (4 rotações × 2 espelhamentos). A distância mínima reportada é exatamente $\min_{g \in D_4,\, y \in D_1} \text{Hamming}(g(x), y)$.

### 2.1. Visão Global (`D3 → D1` e `D2 → D1`)

| Comparação | Total Query | MD5 Exato | `d = 0` ($D_4$) | `d ≤ 4` (forte) | `d ≤ 6` (moderada) | `d ≤ 8` | Mesma Classe (`d ≤ 6`) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **`D3 → D1`** | `2521` | `0` (`0.0%`) | `2504` (`99.33%`) | `2521` (`100.0%`) | **`2521` (`100.0%`)** | `2521` (`100.0%`) | `2516/2521` |
| **`D2 → D1`** | `6748` | `0` (`0.0%`) | `35` (`0.52%`) | `953` (`14.12%`) | **`2191` (`32.47%`)** | `3572` (`52.93%`) | `168/2191` |

### 2.2. Detalhamento por Classe em `D3 → D1`

| Classe `D3` | Total | MD5 Exato | `d = 0` ($D_4$) | `d ≤ 4` | `d ≤ 6` | `% d ≤ 6` | Mesma Classe (`d ≤ 6`) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `Healthy` | `522` | `0` | `519` | `522` | `522` | **`100.00%`** | `522/522` |
| `Mosaic` | `462` | `0` | `460` | `462` | `462` | **`100.00%`** | `459/462` |
| `RedRot` | `518` | `0` | `514` | `518` | `518` | **`100.00%`** | `518/518` |
| `Rust` | `514` | `0` | `508` | `514` | `514` | **`100.00%`** | `514/514` |
| `Yellow` | `505` | `0` | `503` | `505` | `505` | **`100.00%`** | `503/505` |

### 2.3. Impacto Direto na Acurácia de `D3` (`P1`, `230` imagens nos 6 modelos)

| Modelo `v11` | `D3` Global (`N=230`) | `D3` Sobreposto (`d ≤ 6`) | `D3` Inédito (`d > 6`) | Δ (`Sobreposto − Inédito`) |
| :--- | :-: | :-: | :-: | :-: |
| **MobileNetV2 α=0.35 @ 192×192** | `93.91%` | `93.91%` (`N=230`) | — | — |
| **MobileNetV2 α=0.50 @ 192×192** | `88.26%` | `88.26%` (`N=230`) | — | — |
| **MobileNetV2 α=0.75 @ 192×192** | `91.74%` | `91.74%` (`N=230`) | — | — |
| **MobileNetV2 α=0.35 @ 224×224** | `94.35%` | `94.35%` (`N=230`) | — | — |
| **MobileNetV2 α=0.50 @ 224×224** | `92.61%` | `92.61%` (`N=230`) | — | — |
| **MobileNetV2 α=0.75 @ 224×224** | `92.17%` | `92.17%` (`N=230`) | — | — |

![Distribuição de distâncias dHash D4 e desagregação OOD](figuras_f0/fig_f0_ood_e_sobreposicao.png)

![Exemplos visuais de sobreposição D3 vs D1](figuras_f0/fig_f0_exemplos_sobreposicao_d1_d3.png)

---

## 3. Etapa 1.2 — Auditoria Visual e Estatística de `D2-B1`

### 3.1. Perfil Geométrico e Fotométrico (`D1` vs. `D2-B1`)

| Par Assumido (`D1 ↔ D2-B1`) | `D1` Mediana (`W×H`) | `D1` RGB Médio | `D2-B1` Mediana (`W×H`) | `D2-B1` RGB Médio | Acerto `01` em `D2-B1` (`N=100`/cls) |
| :--- | :-: | :-: | :-: | :-: | :-: |
| `Healthy` ↔ `Healthy Leaves` | `493×1040` | `(113.6, 127.1, 98.9)` | `768×1024` | `(99.7, 119.2, 96.4)` | **`9.0%`** (`9/100`) |
| `Rust` ↔ `BrownRust` | `780×1040` | `(120.2, 122.5, 102.0)` | `768×1024` | `(153.6, 154.9, 147.2)` | **`7.0%`** (`7/100`) |
| `Mosaic` ↔ `Viral Disease` | `624×1040` | `(121.0, 130.6, 97.2)` | `768×1024` | `(158.5, 161.3, 156.8)` | **`0.0%`** (`0/100`) |
| `Yellow` ↔ `Yellow Leaf` | `493×1040` | `(131.3, 132.2, 101.8)` | `768×1024` | `(162.8, 160.9, 150.2)` | **`68.0%`** (`68/100`) |

### 3.2. Matriz de Confusão em `D2-B1` — Modelo Campeão `01` (`α=0.35 @ 192×192`)

| Subpasta `D2-B1` (Alvo `v11`) | `BacterialBlights` | `Healthy` | `Mosaic` | `RedRot` | `Rust` | `Yellow` | Acerto |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `Healthy Leaves` (`→ Healthy`) | `14` | `9` | `0` | `60` | `6` | `11` | **`9.0%`** |
| `BrownRust` (`→ Rust`) | `0` | `13` | `0` | `43` | `7` | `37` | **`7.0%`** |
| `Viral Disease` (`→ Mosaic`) | `4` | `20` | `0` | `21` | `5` | `50` | **`0.0%`** |
| `Yellow Leaf` (`→ Yellow`) | `0` | `7` | `0` | `25` | `0` | `68` | **`68.0%`** |

![Prancha comparativa D1 vs D2-B1](figuras_f0/fig_f0_prancha_d1_vs_d2_b1.png)

### 3.3. Diagnóstico da Inspeção Visual (`D1` vs. `D2-B1`)

A comparação lado a lado na prancha acima explica de forma direta a queda de `87,50%` (`D1`) para `21,00%` (`D2-B1`):
- **`D1` (esquerda):** fotos **close-up macro de folha única** preenchendo quase 100% do quadro, contendo inclusive variantes *grayscale* e artefatos de preenchimento de borda (*edge padding*) do *augmentation* offline original.
- **`D2-B1` (direita):** mistura dois cenários completamente ausentes em `D1`:
  1. **Campo aberto / moita inteira** (múltiplas folhas, solo marrom, céu) — em `Healthy Leaves`, `60/100` são classificadas como `RedRot` pelo fundo terroso/palha seca;
  2. **Bancada branca de estúdio** com folha fina ocupando uma faixa estreita no centro (`RGB médio ~ (158, 161, 156)` vs. `D1 ~ (120, 130, 98)`) — induz forte viés para `Yellow` (`50/100` em `Viral Disease`, `37/100` em `BrownRust` e `68/100` em `Yellow Leaf`).
- **Conclusão:** a falha em `D2-B1` é **majoritariamente *domain shift* extremo de enquadramento e iluminação/fundo** (não erro aleatório de rótulo), o que também justifica o `AUROC OOD = 52,34%` no regime *cross-domain* (sob *shift* de `D2`, as classes válidas de `D2-B1` já geram entropia tão alta quanto as classes OOD de `D2-B3`).

---

## 4. Etapa 1.3 — Desagregação de `AUROC OOD`, `FPR@95%TPR` e `ECE` (6 Modelos `v11`)

### 4.1. Regime Em-Domínio (`ID = D1 [360]` vs. `OOD = D2-B3 [90]`)

| Modelo `v11` | `D1` Acc | `ECE D1` | `AUROC` (Entropia) | `FPR@95` (Entropia) | `AUROC` (`1-MSP`) | `FPR@95` (`1-MSP`) | `AUROC` (`1-Margem`) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **MobileNetV2 α=0.35 @ 192×192** | `87.5%` | `2.42%` | **`86.25%`** | `36.11%` | `85.0%` | `38.33%` | `84.67%` |
| **MobileNetV2 α=0.50 @ 192×192** | `87.22%` | `3.02%` | **`81.46%`** | `47.5%` | `81.64%` | `49.17%` | `81.68%` |
| **MobileNetV2 α=0.75 @ 192×192** | `86.67%` | `2.44%` | **`86.8%`** | `35.83%` | `84.21%` | `37.78%` | `82.61%` |
| **MobileNetV2 α=0.35 @ 224×224** | `90.28%` | `2.3%` | **`85.7%`** | `43.61%` | `84.19%` | `42.5%` | `83.51%` |
| **MobileNetV2 α=0.50 @ 224×224** | `89.44%` | `1.71%` | **`84.82%`** | `39.72%` | `84.26%` | `43.61%` | `84.3%` |
| **MobileNetV2 α=0.75 @ 224×224** | `87.5%` | `3.74%` | **`88.03%`** | `32.78%` | `86.15%` | `31.11%` | `85.16%` |

### 4.2. Regime *Cross-Domain* (`ID = D2-B1 [400]` vs. `OOD = D2-B3 [90]`)

| Modelo `v11` | `D2-B1` Acc | `ECE D2-B1` | `AUROC` (Entropia) | `FPR@95` (Entropia) | `AUROC` (`1-MSP`) | `FPR@95` (`1-MSP`) | `AUROC` (`1-Margem`) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **MobileNetV2 α=0.35 @ 192×192** | `21.0%` | `44.88%` | **`52.34%`** | `87.75%` | `52.69%` | `88.5%` | `53.44%` |
| **MobileNetV2 α=0.50 @ 192×192** | `10.25%` | `51.72%` | **`35.29%`** | `98.0%` | `40.1%` | `98.5%` | `43.28%` |
| **MobileNetV2 α=0.75 @ 192×192** | `11.0%` | `51.9%` | **`42.57%`** | `92.75%` | `45.13%` | `92.75%` | `47.01%` |
| **MobileNetV2 α=0.35 @ 224×224** | `16.5%` | `52.03%` | **`55.01%`** | `96.5%` | `52.36%` | `96.25%` | `51.24%` |
| **MobileNetV2 α=0.50 @ 224×224** | `9.5%` | `55.85%` | **`41.06%`** | `97.5%` | `44.38%` | `98.0%` | `47.36%` |
| **MobileNetV2 α=0.75 @ 224×224** | `14.0%` | `49.45%` | **`46.45%`** | `92.5%` | `51.18%` | `90.25%` | `53.2%` |

### 4.3. Comparativo: Em-Domínio vs. Agregado vs. *Cross-Domain* (`AUROC` Entropia)

| Modelo `v11` | Em-Domínio (`D1 vs B3`) | Agregado (`D1+B1 vs B3`) | *Cross-Domain* (`B1 vs B3`) | Diferença (`Em-Dom − Cross`) |
| :--- | :-: | :-: | :-: | :-: |
| **MobileNetV2 α=0.35 @ 192×192** | **`86.25%`** | `68.4%` | `52.34%` | `+33.91 pp` |
| **MobileNetV2 α=0.50 @ 192×192** | **`81.46%`** | `57.16%` | `35.29%` | `+46.17 pp` |
| **MobileNetV2 α=0.75 @ 192×192** | **`86.8%`** | `63.52%` | `42.57%` | `+44.23 pp` |
| **MobileNetV2 α=0.35 @ 224×224** | **`85.7%`** | `69.55%` | `55.01%` | `+30.69 pp` |
| **MobileNetV2 α=0.50 @ 224×224** | **`84.82%`** | `61.79%` | `41.06%` | `+43.76 pp` |
| **MobileNetV2 α=0.75 @ 224×224** | **`88.03%`** | `66.15%` | `46.45%` | `+41.58 pp` |

---

## 5. Régua Científica Oficial (Protocolo Fixo para `ESP-DL` e `v12`)

A partir desta auditoria `F0`, toda avaliação futura (`ESP-DL` `M4` e `v12` `M3`) **deve reportar separadamente**:
1. **`D1` (Hold-Out Cego):** `Top-1`, `F1-Macro`, `worst-class recall` e `ECE`.
2. **`D3` estratificado:** reportar sempre `D3_inédito (d > 6)` separado de `D3_sobreposto (d ≤ 6)` — nunca citar `D3` global como prova isolada de generalização se houver sobreposição relevante com `D1`.
3. **`D2-B1` por classe individual** (além da média global), acompanhando especificamente o comportamento de `Healthy Leaves`, `BrownRust`, `Viral Disease` e `Yellow Leaf`.
4. **OOD desagregado em dois blocos obrigatórios:** `AUROC` e `FPR@95%TPR` separados para **`D1 vs D2-B3`** (em-domínio) e **`D2-B1 vs D2-B3`** (*cross-domain*).

### Comando para Reproduzir esta Auditoria
```bash
.venv/bin/python scripts/audit_cross_dataset_f0.py
```
