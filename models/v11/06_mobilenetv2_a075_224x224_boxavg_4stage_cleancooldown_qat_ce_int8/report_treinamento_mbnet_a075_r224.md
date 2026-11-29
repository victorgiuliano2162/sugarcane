# Relatório de Treinamento — MobileNetV2 (α=0.75 @ 224×224 — Grid 7×7) (`v11`)

**Subpasta / Identificador:** `06_mobilenetv2_a075_224x224_boxavg_4stage_cleancooldown_qat_ce_int8`  
**Data de Geração:** 2026-11-29 13:52:03 | **GPU:** `NVIDIA L4` (`TF32=True`) | **Seed:** `42`  
**Dataset de Origem:** `/content/drive/MyDrive/tcc/datasets/Sugarcane Plant Diseases Dataset.zip` (6 classes)  
**Estratégia:** MobileNetV2 α=0.75 @ 224×224 | BoxAvg (area) | Anti-Leakage D4-dHash + Split 80/10/10 | SpatialDropout2D (0.2) | 4 Estágios (Warmup→FT→CleanCooldown→QAT) | Loss Desacoplada no QAT (CE smooth=0.02, peso neutro)

---

## 1. Contextualização Metodológica Aplicada

- **Curadoria Anti-Leakage (`Opção 3A-1`):** Auditoria MD5 + agrupamento de folhas irmãs via prefixo explícito e `dHash` canônico invariante a $D_4$ (Hamming $\le 2$, trava de grupo $\le 25$). Razão global detectada: **`1.52` imagens/grupo** (`19086` imagens limpas em `12520` grupos únicos). Fator de moderação de Augmentation Online aplicado: **`0.65×`**.
- **Divisão `80/10/10` (`Opção 3B-1`):** `GroupStratifiedSplit` sem vazamento de grupos entre **`15263` Treino**, **`1913` Validação** (usada exclusivamente em `EarlyStopping`, `ReduceLROnPlateau` e `representative_data_gen` do TFLite Int8) e **`1910` Teste Hold-Out Cego**.
- **Desacoplamento da Loss na Fase 3 (QAT):** Fases 1, 2A e 2B treinadas com `CategoricalFocalCrossentropy(gamma=2.0, label_smoothing=0.05)` + `class_weight` ($p^{0.75}$). Na **Fase 3 (QAT Int8)**, a perda foi desacoplada para **`CategoricalCrossentropy(label_smoothing=0.02)` com pesos neutros (`None`)**, evitando a distorção das escalas `FakeQuant` de 8 bits nas camadas `DepthwiseConv2D` observada nas versões `v08–v10`.

---

## 2. Hiperparâmetros e Tempo das 4 Fases

| Estágio | Épocas Executadas | Learning Rate Inicial | Freeze Backbone / BN | MixUp & Ruído | Função de Perda / Pesos | Tempo (min) |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| **Fase 1 (Warmup)** | `11` | `0.001` | `100%` / Congelado | Ativo | Focal ($\gamma=2.0$) + $p^{0.75}$ | `6.61` |
| **Fase 2A (Fine-Tune)** | `32` | `3e-05` | `50%` / Congelado | Ativo (`MixUp=0.2`, `σ=0.013`) | Focal ($\gamma=2.0$) + $p^{0.75}$ | `19.20` |
| **Fase 2B (Clean Cooldown)** | `9` | `1e-05` | `25%` / Congelado | **Desligados** | Focal ($\gamma=2.0$) + $p^{0.75}$ | `4.66` |
| **Fase 3 (QAT Int8)** | `13` | `8e-06` | `0%` / BN Folding | **Desligados** | **CE (`smooth=0.02`) + Neutro** | `20.67` |
| **TOTAL** | **`65`** | — | — | — | — | **`51.31 min`** |

---

## 3. Desempenho Global: Validação (10%) vs. Teste Hold-Out Cego (10%)

| Partição / Formato | Top-1 (%) | Top-2 (%) | F1-Macro (%) | Precisão Macro (%) | Recall Macro (%) | Kappa ($\kappa$) | MCC | Conf. Acertos / Erros | ECE (%) | $\Delta$ (Int8 - F32) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Validação (Float32)** | 93.67% | 97.91% | 93.08% | 93.28% | 93.04% | 92.32% | 92.35% | 76.3% / 45.4% | 19.31% | — |
| **Validação (Int8 QAT)** | **89.07%** | 95.87% | **88.15%** | 89.31% | 88.08% | 86.73% | 86.93% | 93.8% / 56.6% | 1.75% | **`-4.60%`** |
| **Teste Cego (Float32)** | 94.14% | 97.96% | 93.45% | 93.55% | 93.44% | 92.88% | 92.90% | 76.0% / 48.3% | 19.74% | — |
| **Teste Cego (Int8 QAT)** | **89.58%** | **96.86%** | **88.30%** | 89.24% | 88.11% | 87.34% | 87.48% | 93.1% / 61.4% | 1.17% | **`-4.55%`** |

---

## 4. Desempenho por Classe no Teste Hold-Out Cego (`Float32` vs. `Int8 QAT`)

| Índice | Classe / Patologia | Amostras Teste | Recall F32 (%) | Recall Int8 (%) | $\Delta$ Recall | F1 Int8 (%) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `0` | **BacterialBlights** | 480 | 99.0% | **99.6%** | `+0.6%` | 98.3% |
| `1` | **Healthy** | 295 | 95.9% | **94.2%** | `-1.7%` | 84.0% |
| `2` | **Mosaic** | 243 | 86.4% | **73.3%** | `-13.2%` | 79.3% |
| `3` | **RedRot** | 311 | 92.6% | **89.1%** | `-3.5%` | 91.9% |
| `4` | **Rust** | 282 | 96.5% | **93.6%** | `-2.8%` | 91.2% |
| `5` | **Yellow** | 299 | 90.3% | **78.9%** | `-11.4%` | 85.2% |

---

## 5. Auditoria de Co-Design no ESP32-S3 N16R8 (`16 MB Flash` / `8 MB Octal PSRAM`)

- **Arquivo `.tflite`:** `model_mbnet_a075_r224_int8.tflite` (**`1713.70 KB`** — `16.74%` da partição `/storage` de 10 MB)
- **Parâmetros / Complexidade:** `1389.8k` params | **`207.8 MMACs`**
- **Tensor Arena PSRAM Estimada / Recomendada:** `2259 KB` $ightarrow$ **`kTensorArenaSize = 2304 * 1024`**
- **Ocupação Total Estimada na PSRAM de 8 MB** (Modelo + Arena + Double Buffer + BoxAcc): **`4.59 MB`** (`57.4%` de 8 MB)
- **Scratch SRAM Interna (`esp-nn`):** **`32.9 KB`** (Limite 48 KB: `OK`) | `kDualCoreWorkerScratchSize` rec.: **`35 KB`**
- **Operadores TFLite (`66` nós):** `['ADD', 'CONV_2D', 'DELEGATE', 'DEPTHWISE_CONV_2D', 'FULLY_CONNECTED', 'MEAN', 'SOFTMAX']` — Compatível com `MicroMutableOpResolver<6>`: **`SIM`** | Int8 Puro: **`SIM`**
- **Latência / Vazão / Energia Estimadas (ESP32-S3 @ 240 MHz):** **`~1739 ms`** (`0.58 FPS`) | `1252 mJ/inf` | **NetScore ($\Omega$):** **`53.48 dB`**

### Constantes Exatas para Migração no Firmware C++ (se esta rede for escolhida)
```cpp
// src/image_processor.cpp -> TARGET_W = 224; TARGET_H = 224;
// src/main.cpp            -> TENSOR_SIZE = 224 * 224 * 3; // 150528 bytes
// src/main.cpp            -> HEALTHY_CLASS_LABEL = "Healthy";
// src/tflite_classifier.cpp -> NUM_CLASSES = 6; kTensorArenaSize = 2304 * 1024;
// src/tflite_classifier.cpp -> kDualCoreWorkerScratchSize = 35 * 1024;
```
