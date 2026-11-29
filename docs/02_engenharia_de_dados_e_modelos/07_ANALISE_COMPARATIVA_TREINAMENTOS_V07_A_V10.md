# Análise Comparativa de Treinamentos e Modelos (`v07` a `v10`)

**Projeto:** Diagnóstico Fitopatológico em Cana-de-Açúcar no ESP32-S3 (TinyML & Edge AI)  
**Hardware Alvo:** ESP32-S3 N16R8 (Xtensa LX7 Dual-Core @ 240 MHz, 16 MB Flash, 8 MB Octal PSRAM, 512 KB SRAM interna, coprocessador vetorial PIE SIMD `esp-nn`)  
**Data da Análise:** 2026-11-28  

---

## 1. Rastreabilidade de Artefatos (Notebooks, Relatórios e Modelos)

| Versão | Notebook de Origem | Relatório de Treinamento | Modelos `.tflite` Gerados | Modelo Exportado (`model_cane_disease.h`) |
| :---: | :--- | :--- | :--- | :--- |
| **`v07`** | [cane_disease_esp32s3_v07.ipynb](file:///home/victor/projects/sugarcane/notebooks/cane_disease_esp32s3_v07.ipynb) | [training_reports_v07.md](file:///home/victor/projects/sugarcane/models/v7/training_reports_v07.md) | [model_cnn_int8.tflite](file:///home/victor/projects/sugarcane/models/v7/model_cnn_int8.tflite), [model_mbnet_int8.tflite](file:///home/victor/projects/sugarcane/models/v7/model_mbnet_int8.tflite) | `model_mbnet_int8.tflite` ([v7/model_cane_disease.h](file:///home/victor/projects/sugarcane/models/v7/model_cane_disease.h)) |
| **`v08`** | [cane_disease_esp32s3_v08.ipynb](file:///home/victor/projects/sugarcane/notebooks/cane_disease_esp32s3_v08.ipynb) | [training_reports_v08.md](file:///home/victor/projects/sugarcane/models/v8/training_reports_v08.md) | [model_cnn_int8.tflite](file:///home/victor/projects/sugarcane/models/v8/model_cnn_int8.tflite), [model_mbnet_int8.tflite](file:///home/victor/projects/sugarcane/models/v8/model_mbnet_int8.tflite) | `model_cnn_int8.tflite` ([v8/model_cane_disease.h](file:///home/victor/projects/sugarcane/models/v8/model_cane_disease.h)) |
| **`v09`** | [cane_disease_esp32s3_v09.ipynb](file:///home/victor/projects/sugarcane/notebooks/cane_disease_esp32s3_v09.ipynb) | [training_reports_v09.md](file:///home/victor/projects/sugarcane/models/v9/training_reports_v09.md) | [model_mbnet_a035_int8.tflite](file:///home/victor/projects/sugarcane/models/v9/model_mbnet_a035_int8.tflite), [model_mbnet_a050_int8.tflite](file:///home/victor/projects/sugarcane/models/v9/model_mbnet_a050_int8.tflite), [model_mbnet_a075_int8.tflite](file:///home/victor/projects/sugarcane/models/v9/model_mbnet_a075_int8.tflite) | `model_mbnet_a035_int8.tflite` ([v9/model_cane_disease.h](file:///home/victor/projects/sugarcane/models/v9/model_cane_disease.h)) |
| **`v10`** | [cane_disease_esp32s3_v10.ipynb](file:///home/victor/projects/sugarcane/notebooks/cane_disease_esp32s3_v10.ipynb) | [training_reports_v10.md](file:///home/victor/projects/sugarcane/models/v10/training_reports_v10.md) | [model_mbnet_a035_r192_int8.tflite](file:///home/victor/projects/sugarcane/models/v10/model_mbnet_a035_r192_int8.tflite), [model_mbnet_a050_r192_int8.tflite](file:///home/victor/projects/sugarcane/models/v10/model_mbnet_a050_r192_int8.tflite), [model_mbnet_a075_r224_int8.tflite](file:///home/victor/projects/sugarcane/models/v10/model_mbnet_a075_r224_int8.tflite) | `model_mbnet_a035_r192_int8.tflite` ([v10/model_cane_disease.h](file:///home/victor/projects/sugarcane/models/v10/model_cane_disease.h)) |

---

## 2. Contexto Metodológico e Mudança de Régua (`v07` vs. `v08+`)

> [!IMPORTANT]
> **Comparabilidade entre versões:** A `v07` foi avaliada sobre o dataset bruto (`6.748` arquivos originais com *split* global 80/20 não estratificado, resultando em `1.349` amostras de validação), o qual continha **747 duplicatas internas** (*data leakage*) e **306 pares de colisões MD5 cruzadas** entre classes distintas (por exemplo, 110 fotos idênticas entre `Pokkah Boeng` e `smut`, e 67 entre `Banded Chlorosis` e `BrownRust`).
>
> A partir da **`v08`**, foi aplicada auditoria criptográfica MD5 determinística (`SEED=42`), restando **`5.389` amostras únicas e limpas** (`4.313` treino / `1.076` validação estratificada em 11 classes). Portanto, `v08`, `v09` e `v10` são diretamente comparáveis ponto a ponto sobre o mesmo conjunto de validação limpo ($N = 1.076$).

---

## 3. Linha Comparativa Global (`v07` $\rightarrow$ `v10`)

### 3.1. Evolução Arquitetural, Pipeline de Dados e Estratégias de Treinamento

| Dimensão | `v07` (Baseline Inicial) | `v08` (Higienização & Paridade HW) | `v09` (Ablação Multi-Escala $\alpha$) | `v10` (Escalonamento Composto + 4 Fases) |
| :--- | :--- | :--- | :--- | :--- |
| **Arquiteturas** | CNN Custom (4 blocos) vs. MobileNetV2 ($\alpha=0.35$) | CNN Custom (4 blocos) vs. MobileNetV2 ($\alpha=0.35$) | MobileNetV2 ($\alpha \in \{0.35, 0.50, 0.75\}$) | MobileNetV2 ($\alpha \in \{0.35, 0.50, 0.75\}$) |
| **Curadoria de Dados** | Bruto (`6.748` arq., `1.349` val sem estratificação) | **Auditoria MD5**: `5.389` limpas (`4.313` treino / `1.076` val estratificado) | Mesmo dataset limpo MD5 (`4.313` / `1.076`) | Mesmo dataset limpo MD5 (`4.313` / `1.076`) |
| **Resolução & Interpolação** | `160×160` (`bilinear`) | `160×160` (`area` = paridade `BoxAvg` ESP32-S3) | `160×160` fixo (`area`) — Grid final $5\times 5$ | **Adaptativa (`area`)**: `192×192` ($6\times 6$) p/ $\alpha=0.35, 0.50$; `224×224` ($7\times 7$) p/ $\alpha=0.75$ |
| **Loss & Pesos de Classe** | `CategoricalCrossentropy` (`smooth=0.05`) + $\sqrt{p}$ | `CategoricalFocalCrossentropy` ($\gamma=2.0, \text{smooth}=0.02$) + $p^{0.75}$ | Focal Loss ($\gamma=2.0$, `smooth` $0.02 \rightarrow 0.06$) + $p^{0.75}$ | Focal Loss ($\gamma=2.0$, `smooth` $0.02 \rightarrow 0.06$) + $p^{0.75}$ |
| **Aumento & Regularização** | Flip, Rot(`0.15`), Zoom(`0.15`), Contrast(`0.15`), Dropout fixo | Rot(`0.05`, `reflect`), Zoom(`-0.08..0.05`, `reflect`), Contrast(`0.12`) | Escalonado por $\alpha$: +Translação, **Ruído Gaussiano**, **MixUp**, **L2** e Dropout ($0.3 \rightarrow 0.5$) | Igual à `v09` + **`SpatialDropout2D` pré-GAP** ($0.05 / 0.12 / 0.20$) |
| **Estágios de Treino** | **3 Fases** (F1 Warmup $\rightarrow$ F2 Full Fine-Tune c/ BN solto $\rightarrow$ QAT) | **3 Fases** (F1 $\rightarrow$ F2 Full c/ **BN congelado** $\rightarrow$ QAT c/ `start_from_epoch=4`) | **3 Fases** (F1 $\rightarrow$ F2 c/ **Freeze Seletivo** $0\%/25\%/45\%$ e BN congelado $\rightarrow$ QAT limpo) | **4 Fases** (F1 $\rightarrow$ F2A Regulado $\rightarrow$ **F2B Clean Cooldown + Unfreeze Profundo** $\rightarrow$ QAT) |

---

### 3.2. Comparativo Consolidado de Desempenho (Float32 vs. TFLite Int8 QAT) e Hardware ESP32-S3

| Versão | Modelo / Variante | Res. | Acc F32 | F1-Macro F32 | **Acc Int8 (QAT)** | **F1-Macro Int8** | Top-2 Int8 | $\Delta$ (Int8 - F32) | Flash `.tflite` | Arena PSRAM | Scratch SRAM | Latência ESP32-S3 | NetScore ($\Omega$) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v07`** | CNN Customizada (4 Blocos) | `160` | 85.47% | 81.58% | **80.95%** | 74.13% | — | `-4.52%` | 1205.92 KB | — | — | — | — |
| **`v07`** | MobileNetV2 ($\alpha=0.35$) | `160` | 89.03% | 85.09% | **88.88%** | 84.49% | — | `-0.15%` | 624.29 KB | — | — | — | — |
| **`v08`** | CNN Customizada (4 Blocos) | `160` | 94.80% | 94.58% | **90.80%** | 89.49% | — | `-4.00%` | 1205.95 KB | — | — | — | — |
| **`v08`** | MobileNetV2 ($\alpha=0.35$) | `160` | 98.33% | 97.74% | **85.13%** | 84.17% | — | `-13.20%` | 624.29 KB | — | — | — | — |
| **`v09`** | MobileNetV2 ($\alpha=0.35$) | `160` | 96.19% | — | **81.97%** | 79.95% | 94.24% | `-14.22%` | 623.9 KB (40.6%) | 616 KB | 23.9 KB | 283 ms (3.53 FPS) | 65.6 dB |
| **`v09`** | MobileNetV2 ($\alpha=0.50$) | `160` | 94.80% | — | **81.69%** | 83.50% | 94.61% | `-13.10%` | 965.3 KB (62.8%) | 683 KB | 27.3 KB | 463 ms (2.16 FPS) | 61.0 dB |
| **`v09`** | MobileNetV2 ($\alpha=0.75$) | `160` | 93.68% | — | **82.06%** | 83.41% | 95.26% | `-11.62%` | 1720.2 KB (112.0%) | 1190 KB | 32.9 KB | 973 ms (1.03 FPS) | 54.9 dB |
| **`v10`** | **MobileNetV2 ($\alpha=0.35$)** | **`192`** | **98.88%** | — | **90.99%** | **89.83%** | **97.30%** | `-7.90%` | **625.9 KB (40.7%)** | **854 KB** | **23.9 KB** | **379 ms (2.64 FPS)** | **65.8 dB** |
| **`v10`** | MobileNetV2 ($\alpha=0.50$) | `192` | 97.68% | — | **85.13%** | 86.71% | 95.72% | `-12.55%` | 967.3 KB (63.0%) | 951 KB | 27.3 KB | 621 ms (1.61 FPS) | 60.2 dB |
| **`v10`** | MobileNetV2 ($\alpha=0.75$) | `224` | 97.68% | — | **90.15%** | **90.68%** | **97.58%** | `-7.53%` | 1722.2 KB (112.1%) | 2259 KB | 32.9 KB | 1740 ms (0.57 FPS) | 53.6 dB |

*(Nota: Métricas de hardware como Arena, Scratch SRAM, Latência e NetScore passaram a ser auditadas sistematicamente nos notebooks a partir da `v09`.)*

---

### 3.3. Evolução do Recall Int8 (%) por Classe / Patologia

| Classe / Patologia | Val (`v07` / `v08+`) | `v07` MbNet $\alpha=0.35$ (`160`) | `v08` CNN (`160`) | `v08` MbNet $\alpha=0.35$ (`160`) | `v09` MbNet $\alpha=0.35$ (`160`) | `v09` MbNet $\alpha=0.50$ (`160`) | `v09` MbNet $\alpha=0.75$ (`160`) | **`v10` MbNet $\alpha=0.35$ (`192`)** | `v10` MbNet $\alpha=0.50$ (`192`) | **`v10` MbNet $\alpha=0.75$ (`224`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Banded Chlorosis** | 76 / 63 | 81.6% | 100.0% | 90.5% | 85.7% | 88.9% | 88.9% | **87.3%** | 93.7% | **98.4%** |
| **Brown Spot** *(majoritária)* | 337 / 282 | 92.9% | 89.7% | 82.3% | 78.7% | 58.2% | 61.7% | **89.4%** | 68.8% | **81.9%** |
| **BrownRust** | 53 / 41 | 79.2% | 73.2% | 95.1% | 95.1% | 92.7% | 95.1% | **95.1%** | 95.1% | **95.1%** |
| **Dried Leaves** | 76 / 50 | 93.4% | 96.0% | 74.0% | 70.0% | 98.0% | 80.0% | **86.0%** | 100.0% | **94.0%** |
| **Grassy shoot** | 80 / 69 | 97.5% | 85.5% | 100.0% | 100.0% | 100.0% | 100.0% | **100.0%** | 100.0% | **98.6%** |
| **Healthy Leaves** | 100 / 83 | 99.0% | 90.4% | 96.4% | 94.0% | 97.6% | 98.8% | **97.6%** | 97.6% | **98.8%** |
| **Pokkah Boeng** | 50 / 37 | 66.0% | 67.6% | 83.8% | 62.2% | 91.9% | 100.0% | **83.8%** | 94.6% | **100.0%** |
| **Sett Rot** | 127 / 130 | 100.0% | 96.9% | 95.4% | 93.1% | 97.7% | 100.0% | **97.7%** | 96.9% | **100.0%** |
| **Viral Disease** | 140 / 109 | 83.6% | 97.2% | 86.2% | 78.9% | 94.5% | 79.8% | **89.9%** | 93.6% | **96.3%** |
| **Yellow Leaf** *(2ª maior)* | 247 / 177 | 90.3% | 94.4% | 71.2% | 73.4% | 71.2% | 76.3% | **85.3%** | 72.9% | **76.3%** |
| **smut** | 63 / 35 | 54.0% | 71.4% | 77.1% | 71.4% | 91.4% | 97.1% | **94.3%** | 91.4% | **97.1%** |

---

## 4. Análise Detalhada por Versão: Estratégias, Forças e Fraquezas

### 4.1. Versão `v07` — Baseline de Quantização Int8 Pura e Grafo Flat

* **Estratégias Escolhidas:**
  1. Movimentação da normalização `[-1.0, 1.0]` para o pipeline `tf.data` (fora do modelo), eliminando nós `DEQUANTIZE`/`QUANTIZE` em `float32` na entrada do `.tflite` (economia de ~307 KB de *Tensor Arena* no ESP32-S3).
  2. Construção da MobileNetV2 em **grafo flat** (`input_tensor=inputs`) para habilitar `tfmot.quantization.keras.quantize_model` em 100% das camadas.
  3. Padrão `Conv2D(use_bias=False) -> BatchNormalization -> ReLU` na CNN Customizada para permitir *BatchNorm Folding*.
  4. `CategoricalCrossentropy(label_smoothing=0.05)` e `class_weight` suave ($\sqrt{p}$).
* **Forças (Vantagens):**
  * **Altíssima resiliência à quantização na MobileNetV2:** Queda de apenas **`-0.15%`** entre Float32 (`89.03%`) e Int8 (`88.88%`). O uso de `CategoricalCrossentropy` padrão com `label_smoothing=0.05` e pesos $\sqrt{p}$ manteve as faixas de ativação bem distribuídas para 8 bits.
  * Estabeleceu a base de exportação C/C++ com alinhamento SIMD (`alignas(16)`) e quantização inteira rápida (`pixel_u8 - 128`).
* **Fraquezas (Desvantagens):**
  * **Dataset contaminado e com *Data Leakage*:** Presença de 747 duplicatas internas e 306 pares de colisões MD5 cruzadas entre pastas distintas, travando o recall Int8 de `smut` em **54.0%** e `Pokkah Boeng` em **66.0%**.
  * **Divergência de interpolação (`bilinear` vs. `BoxAvg`):** O pré-processamento `bilinear` no treinamento divergia do filtro *Box Averaging* da função `JPEGDraw` no ESP32-S3.
  * **Instabilidade da CNN Customizada no QAT:** Sem *warmup* mínimo no QAT (`EarlyStopping` sem `start_from_epoch`) e com BatchNorm solto, a CNN sofreu forte degradação em `Pokkah Boeng` (`82.0% -> 26.0%`, `-56.0%`) e `Grassy shoot` (`67.5% -> 46.2%`, `-21.2%`).

---

### 4.2. Versão `v08` — Auditoria MD5, Paridade `area` e Focal Loss

* **Estratégias Escolhidas:**
  1. **Auditoria MD5 e Split Estratificado:** Remoção de 747 duplicatas e 306 colisões cruzadas (`4.313` treino / `1.076` validação).
  2. **Paridade matemática com o firmware (`interpolation="area"`):** Espelha exatamente o *Box Averaging* do ESP32-S3.
  3. **Data Augmentation preservador de bordas:** Rotação reduzida (`0.15 -> 0.05`) e zoom (`-0.08..0.05`) com `fill_mode="reflect"` para preservar lesões apicais.
  4. **Combinação `CategoricalFocalCrossentropy(gamma=2.0, label_smoothing=0.02)` + pesos agressivos ($p^{0.75}$).**
  5. **Congelamento de `BatchNormalization` na Fase 2** da MobileNetV2 e `start_from_epoch=4` no `EarlyStopping` do QAT.
* **Forças (Vantagens):**
  * **Salto massivo em Float32 e eliminação de confusão estrutural:** A CNN atingiu **`94.80%`** F32 e a MobileNetV2 atingiu **`98.33%`** F32 (`F1-Macro 97.74%`). Em Float32, `smut` e `Pokkah Boeng` subiram para `97.1%` e `100.0%` na MobileNetV2.
  * **Estabilização da CNN Customizada no QAT:** O `start_from_epoch=4` permitiu que a CNN chegasse a **`90.80%` Int8** (`F1-Macro 89.49%`), sendo exportada automaticamente pela regra do notebook (`global_mb_int8 >= global_cnn_int8 - 1.5`).
* **Fraquezas (Desvantagens):**
  * **Queda severa da MobileNetV2 no QAT ($\Delta_{\text{QAT}} = -13.20\%$):** Caiu de `98.33%` F32 para **`85.13%` Int8**.
  * **Super-penalização das classes majoritárias durante o QAT:** A ação conjunta de **Focal Loss ($\gamma=2.0$)** + **pesos $p^{0.75}$** atribuiu pesos baixos a `Brown Spot` (`0.45`) e `Yellow Leaf` (`0.64`) contra pesos altos em `smut` (`2.15`) e `Pokkah Boeng` (`2.06`). Na quantização de 8 bits das camadas estreitas `DepthwiseConv2D` ($\alpha=0.35$), as escalas `FakeQuant` ajustaram-se às minoritárias, derrubando `Brown Spot` em **`-17.0%`** (`99.3% -> 82.3%`) e `Yellow Leaf` em **`-26.0%`** (`97.2% -> 71.2%`). Como ambas somam **42,6% da validação**, o resultado global Int8 foi puxado para baixo.
  * **Seleção de modelo pesado para o hardware:** A vitória da CNN Customizada no critério automático exportou um `.tflite` de **`1.206 KB`** (quase o dobro da MobileNetV2) e sem suporte aos kernels SIMD de `DepthwiseConv2D` da `esp-nn`.

---

### 4.3. Versão `v09` — Ablação Multi-Escala ($\alpha \in \{0.35, 0.50, 0.75\}$) e Co-Design

* **Estratégias Escolhidas:**
  1. Descontinuação formal da CNN Customizada (ineficiência aritmética frente a convoluções separáveis e maior pegada em Flash).
  2. Ablação de largura $\alpha \in \{0.35, 0.50, 0.75\}$ em entrada fixa `160×160` com regularização escalonada por capacidade (MixUp $\beta \in \{0, 0.15, 0.25\}$, Ruído Gaussiano $\sigma \in \{0, 0.015, 0.025\}$, L2, Dropout $0.3 \rightarrow 0.5$ e congelamento parcial do backbone na Fase 2: $0\%, 25\%, 45\%$).
  3. Matriz completa de Co-Design ESP32-S3 (Flash $\le 1.536\text{ KB}$, Scratch SRAM $\le 48\text{ KB}$, Latência, Energia e NetScore $\Omega$) + métricas clínicas/agronômicas (Top-2, Kappa, MCC, ECE).
* **Forças (Vantagens):**
  * **Excelente recall Int8 nas patologias minoritárias em $\alpha=0.50$ e $\alpha=0.75$:** `Pokkah Boeng` e `Sett Rot` atingiram **100.0% Int8** em $\alpha=0.75$, `Grassy shoot` **100.0%** nas três escalas, e `smut` chegou a **91.4%** ($\alpha=0.50$) e **97.1%** ($\alpha=0.75$).
  * **Comprovação física dos limites do ESP32-S3:** Demonstrou que $\alpha=0.75$ (`1.720,2 KB` Flash, `1.190 KB` Arena, `973 ms`) excede a partição LittleFS (`1.536 KB`) e a janela de tempo real.
* **Fraquezas (Desvantagens):**
  * **Paradoxo da Escala e Estagnação Global (`~81.7%–82.1%` Int8):** Em Float32, aumentar $\alpha$ **piorou** a acurácia (`96.19%` $\rightarrow$ `94.80%` $\rightarrow$ `93.68%`), e em Int8 todas as variantes ficaram abaixo da `v08`.
  * **Causas técnicas identificadas:**
    1. *Fome de resolução espacial ($5\times 5$ pré-GAP):* Em `160×160`, o mapa final antes do `GlobalAveragePooling2D` possui apenas $5\times 5 = 25$ células, criando gargalo espacial para redes com 720k–1.39M parâmetros.
    2. *Choque de distribuição pré-QAT:* Nas escalas $\alpha=0.50$ e $0.75$, a Fase 2 treinava com MixUp + ruído Gaussiano + $25\%/45\%$ do backbone congelado; ao entrar na Fase 3 (QAT), MixUp e ruído eram desligados e o backbone inteiro era liberado de uma só vez, gerando desalinhamento severo nas classes majoritárias (`Brown Spot` caiu para **58.2%** em $\alpha=0.50$ e **61.7%** em $\alpha=0.75$).
    3. *Parada precoce em $\alpha=0.35$:* A Fase 2 encerrou na época 30 (contra 50 na `v08`), reduzindo o teto Float32 para `96.19%`.

---

### 4.4. Versão `v10` — Escalonamento Composto Multi-Resolução, `SpatialDropout2D` e 4 Estágios

* **Estratégias Escolhidas:**
  1. **Escalonamento Composto (`compound_adaptativo`):** Elevou $\alpha=0.35$ e $\alpha=0.50$ para **`192×192`** (grid $6\times 6 = 36$ células, $+44\%$ de área) e $\alpha=0.75$ para **`224×224`** (grid $7\times 7 = 49$ células, $+96\%$ de área), mantendo `interpolation="area"`.
  2. **`SpatialDropout2D` pré-GAP (`0.05` / `0.12` / `0.20`):** Regularização espacial 2D no treinamento que é eliminada na conversão TFLite (custo zero em inferência e preservação dos 6 operadores do `MicroMutableOpResolver<6>`).
  3. **Treinamento em 4 Estágios com Fase 2B (*Clean Cooldown* + Descongelamento Progressivo):** Adiciona uma transição limpa em Float32 (`6 a 12 épocas`, LR reduzido, sem MixUp/ruído, reduzindo o congelamento de $30\% \rightarrow 10\%$ em $\alpha=0.50$ e $50\% \rightarrow 25\%$ em $\alpha=0.75$) antes do QAT.
* **Forças (Vantagens):**
  * **Recorde Absoluto do Projeto em Float32 e Int8 QAT:**
    * **$\alpha=0.35$ (`192×192`):** **`98.88%` Float32** e **`90.99%` Int8 QAT** (**`+9.02%`** sobre a `v09` e **`+5.86%`** sobre a `v08`), **Top-2 Int8 `97.30%`**, **F1-Macro `89.83%`**, **Kappa `89.59%`**, **MCC `89.68%`**.
    * **$\alpha=0.75$ (`224×224`):** **`90.15%` Int8 QAT**, maior **F1-Macro Int8 (`90.68%`)**, **Recall Macro `94.23%`** e **Top-2 Int8 `97.58%`**, com `100%` em `Pokkah Boeng` e `Sett Rot`, `98.4%` em `Banded Chlorosis` e `97.1%` em `smut`.
  * **Corte pela metade na perda de quantização:** O *Clean Cooldown* reduziu $\Delta_{\text{QAT}}$ de `-14.22%` (`v09`) para **`-7.90%`** ($\alpha=0.35$) e de `-11.62%` para **`-7.53%`** ($\alpha=0.75$).
  * **Zero custo adicional em Flash e SRAM interna:** O `.tflite` de $\alpha=0.35 @ 192\times 192$ manteve **`625.9 KB`** ($40.7\%$ da Flash) e **`23.9 KB`** de Scratch SRAM (`esp-nn`), com latência estimada de **`379 ms` (2.64 FPS)** e o maior NetScore do projeto (**`65.8 dB`**).
* **Fraquezas (Desvantagens):**
  * **Degradação residual concentrada em `Brown Spot` e `Yellow Leaf`:** A manutenção de `Focal Loss` ($\gamma=2.0$) + `class_weight` ($p^{0.75}$) na Fase 3 (QAT) ainda penaliza as majoritárias durante a calibração Int8 — especialmente em **$\alpha=0.50$ (`192×192`)**, onde `Brown Spot` caiu para `68.8%` ($\Delta = -28.0\%$) e `Yellow Leaf` para `72.9%` ($\Delta = -23.7\%$), limitando a acurácia global de $\alpha=0.50$ a `85.13%` apesar de 9 classes estarem acima de `91.4%`.
  * **Maior consumo de PSRAM (*Tensor Arena*):** Em $\alpha=0.35 @ 192\times 192$, a Arena estimada subiu de `616 KB` (`160×160`) para **`854 KB`**, exigindo atualizar `kTensorArenaSize` no firmware do ESP32-S3 para **`896 KB`** (suportado pelos 8 MB de PSRAM Octal).
  * **ECE elevado (`7.64%` a `9.94%`):** Confiança média nos acertos de `86.0%` para acurácia real de `90.99%` em $\alpha=0.35$ (leve *under-confidence* induzida por Focal Loss + Label Smoothing), exigindo calibração de limiar caso seja usado corte de confiança / detecção OOD.

---

## 5. Trajetória Evolutiva e Oportunidade para Próximo Ciclo (`v11`)

```mermaid
flowchart LR
    V7["v07 (160x160 Bilinear)\nDataset Bruto (c/ Leakage)\nMbNet a=0.35: 88.88% Int8\nSmut: 54.0% | Pokkah: 66.0%"] --> V8["v08 (160x160 Area + MD5)\n5.389 Imgs Limpas + Focal + p^0.75\nMbNet F32: 98.33% -> Int8: 85.13%\nCNN Custom Int8: 90.80% (1.2 MB)"]
    V8 --> V9["v09 (Ablação a=0.35, 0.50, 0.75)\n160x160 Fixo (Grid 5x5) + MixUp\nFome de Resolução + Choque QAT\nMbNet Int8: ~81.7% a 82.1%"]
    V9 --> V10["v10 (Multi-Resolução + 4 Fases)\n192x192 (6x6) / 224x224 (7x7)\nSpatialDropout2D + Clean Cooldown\nMbNet a=0.35 Int8: 90.99% (626 KB)\nMbNet a=0.75 Int8: 90.15% (F1 90.68%)"]
```

> [!TIP]
> **Modelo Recomendado para Produção no ESP32-S3:**
> [model_mbnet_a035_r192_int8.tflite](file:///home/victor/projects/sugarcane/models/v10/model_mbnet_a035_r192_int8.tflite) (`v10`, $\alpha=0.35 @ 192\times 192$) — **90.99% Top-1 Int8**, **97.30% Top-2 Int8**, **89.83% F1-Macro**, **625.9 KB Flash**, **23.9 KB Scratch SRAM** e **~379 ms** de latência estimada (requer `kTensorArenaSize = 896 KB` na PSRAM).
>
> **Alavanca Principal para uma eventual `v11`:**
> O cruzamento `v07` $\rightarrow$ `v10` evidencia que o gap restante de `-7.90%` (`98.88%` F32 $\rightarrow$ `90.99%` Int8) decorre da permanência de `class_weight` ($p^{0.75}$) e `Focal Loss` ($\gamma=2.0$) ativos **durante a Fase 3 (QAT)**. Desacoplar essa ponderação — mantendo Focal Loss + $p^{0.75}$ nas Fases 1, 2A e 2B, mas utilizando `CategoricalCrossentropy` padrão e pesos neutros/suaves ($\sqrt{p}$ ou `1.0`) **exclusivamente na Fase 3 (QAT)** — tende a preservar o recall das minoritárias enquanto recupera a queda de `Brown Spot` e `Yellow Leaf` na quantização Int8.
