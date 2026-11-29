# Relatório de Treinamento — MobileNetV2 (α=0.75 @ 192×192 — Grid 6×6) (`v11`)

**Subpasta / Identificador:** `03_mobilenetv2_a075_192x192_boxavg_4stage_cleancooldown_qat_ce_int8`  
**Data de Geração:** 2026-11-29 11:40:23 | **GPU:** `NVIDIA L4` (`TF32=True`) | **Seed:** `42`  
**Dataset de Origem:** `/content/drive/MyDrive/tcc/datasets/Sugarcane Plant Diseases Dataset.zip` (6 classes)  
**Estratégia:** MobileNetV2 α=0.75 @ 192×192 | BoxAvg (area) | Anti-Leakage D4-dHash + Split 80/10/10 | SpatialDropout2D (0.2) | 4 Estágios (Warmup→FT→CleanCooldown→QAT) | Loss Desacoplada no QAT (CE smooth=0.02, peso neutro)

---

## 1. Contextualização Metodológica Aplicada

- **Curadoria Anti-Leakage (`Opção 3A-1`):** Auditoria MD5 + agrupamento de folhas irmãs via prefixo explícito e `dHash` canônico invariante a $D_4$ (Hamming $\le 2$, trava de grupo $\le 25$). Razão global detectada: **`1.52` imagens/grupo** (`19086` imagens limpas em `12520` grupos únicos). Fator de moderação de Augmentation Online aplicado: **`0.65×`**.
- **Divisão `80/10/10` (`Opção 3B-1`):** `GroupStratifiedSplit` sem vazamento de grupos entre **`15263` Treino**, **`1913` Validação** (usada exclusivamente em `EarlyStopping`, `ReduceLROnPlateau` e `representative_data_gen` do TFLite Int8) e **`1910` Teste Hold-Out Cego**.
- **Desacoplamento da Loss na Fase 3 (QAT):** Fases 1, 2A e 2B treinadas com `CategoricalFocalCrossentropy(gamma=2.0, label_smoothing=0.05)` + `class_weight` ($p^{0.75}$). Na **Fase 3 (QAT Int8)**, a perda foi desacoplada para **`CategoricalCrossentropy(label_smoothing=0.02)` com pesos neutros (`None`)**, evitando a distorção das escalas `FakeQuant` de 8 bits nas camadas `DepthwiseConv2D` observada nas versões `v08–v10`.

---

## 2. Hiperparâmetros e Tempo das 4 Fases

| Estágio | Épocas Executadas | Learning Rate Inicial | Freeze Backbone / BN | MixUp & Ruído | Função de Perda / Pesos | Tempo (min) |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| **Fase 1 (Warmup)** | `7` | `0.001` | `100%` / Congelado | Ativo | Focal ($\gamma=2.0$) + $p^{0.75}$ | `3.11` |
| **Fase 2A (Fine-Tune)** | `32` | `3e-05` | `50%` / Congelado | Ativo (`MixUp=0.2`, `σ=0.013`) | Focal ($\gamma=2.0$) + $p^{0.75}$ | `14.16` |
| **Fase 2B (Clean Cooldown)** | `9` | `1e-05` | `25%` / Congelado | **Desligados** | Focal ($\gamma=2.0$) + $p^{0.75}$ | `3.48` |
| **Fase 3 (QAT Int8)** | `13` | `8e-06` | `0%` / BN Folding | **Desligados** | **CE (`smooth=0.02`) + Neutro** | `17.04` |
| **TOTAL** | **`61`** | — | — | — | — | **`37.97 min`** |

---

## 3. Desempenho Global: Validação (10%) vs. Teste Hold-Out Cego (10%)

| Partição / Formato | Top-1 (%) | Top-2 (%) | F1-Macro (%) | Precisão Macro (%) | Recall Macro (%) | Kappa ($\kappa$) | MCC | Conf. Acertos / Erros | ECE (%) | $\Delta$ (Int8 - F32) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Validação (Float32)** | 92.73% | 97.39% | 92.01% | 92.30% | 91.98% | 91.18% | 91.23% | 76.7% / 46.4% | 18.39% | — |
| **Validação (Int8 QAT)** | **88.03%** | 95.09% | **87.00%** | 88.69% | 86.81% | 85.45% | 85.72% | 93.8% / 58.7% | 1.61% | **`-4.70%`** |
| **Teste Cego (Float32)** | 93.56% | 98.12% | 92.83% | 93.03% | 92.81% | 92.18% | 92.22% | 76.4% / 50.7% | 18.89% | — |
| **Teste Cego (Int8 QAT)** | **87.54%** | **96.18%** | **86.02%** | 87.51% | 85.88% | 84.86% | 85.11% | 93.9% / 64.2% | 2.93% | **`-6.02%`** |

---

## 4. Desempenho por Classe no Teste Hold-Out Cego (`Float32` vs. `Int8 QAT`)

| Índice | Classe / Patologia | Amostras Teste | Recall F32 (%) | Recall Int8 (%) | $\Delta$ Recall | F1 Int8 (%) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `0` | **BacterialBlights** | 480 | 99.0% | **99.4%** | `+0.4%` | 98.0% |
| `1` | **Healthy** | 295 | 96.9% | **96.6%** | `-0.3%` | 82.4% |
| `2` | **Mosaic** | 243 | 86.0% | **72.0%** | `-14.0%` | 76.8% |
| `3` | **RedRot** | 311 | 92.3% | **88.4%** | `-3.9%` | 89.1% |
| `4` | **Rust** | 282 | 95.0% | **87.6%** | `-7.4%` | 88.1% |
| `5` | **Yellow** | 299 | 87.6% | **71.2%** | `-16.4%` | 81.8% |

---

## 5. Auditoria de Co-Design no ESP32-S3 N16R8 (`16 MB Flash` / `8 MB Octal PSRAM`)

- **Arquivo `.tflite`:** `model_mbnet_a075_r192_int8.tflite` (**`1713.70 KB`** — `16.74%` da partição `/storage` de 10 MB)
- **Parâmetros / Complexidade:** `1389.8k` params | **`152.7 MMACs`**
- **Tensor Arena PSRAM Estimada / Recomendada:** `1680 KB` $ightarrow$ **`kTensorArenaSize = 1728 * 1024`**
- **Ocupação Total Estimada na PSRAM de 8 MB** (Modelo + Arena + Double Buffer + BoxAcc): **`3.85 MB`** (`48.2%` de 8 MB)
- **Scratch SRAM Interna (`esp-nn`):** **`32.9 KB`** (Limite 48 KB: `OK`) | `kDualCoreWorkerScratchSize` rec.: **`35 KB`**
- **Operadores TFLite (`66` nós):** `['ADD', 'CONV_2D', 'DELEGATE', 'DEPTHWISE_CONV_2D', 'FULLY_CONNECTED', 'MEAN', 'SOFTMAX']` — Compatível com `MicroMutableOpResolver<6>`: **`SIM`** | Int8 Puro: **`SIM`**
- **Latência / Vazão / Energia Estimadas (ESP32-S3 @ 240 MHz):** **`~1315 ms`** (`0.76 FPS`) | `947 mJ/inf` | **NetScore ($\Omega$):** **`54.42 dB`**

### Constantes Exatas para Migração no Firmware C++ (se esta rede for escolhida)
```cpp
// src/image_processor.cpp -> TARGET_W = 192; TARGET_H = 192;
// src/main.cpp            -> TENSOR_SIZE = 192 * 192 * 3; // 110592 bytes
// src/main.cpp            -> HEALTHY_CLASS_LABEL = "Healthy";
// src/tflite_classifier.cpp -> NUM_CLASSES = 6; kTensorArenaSize = 1728 * 1024;
// src/tflite_classifier.cpp -> kDualCoreWorkerScratchSize = 35 * 1024;
```
