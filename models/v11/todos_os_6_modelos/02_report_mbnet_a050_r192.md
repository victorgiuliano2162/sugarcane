# Relatório de Treinamento — MobileNetV2 (α=0.50 @ 192×192 — Grid 6×6) (`v11`)

**Subpasta / Identificador:** `02_mobilenetv2_a050_192x192_boxavg_4stage_cleancooldown_qat_ce_int8`  
**Data de Geração:** 2026-11-29 11:01:11 | **GPU:** `NVIDIA L4` (`TF32=True`) | **Seed:** `42`  
**Dataset de Origem:** `/content/drive/MyDrive/tcc/datasets/Sugarcane Plant Diseases Dataset.zip` (6 classes)  
**Estratégia:** MobileNetV2 α=0.50 @ 192×192 | BoxAvg (area) | Anti-Leakage D4-dHash + Split 80/10/10 | SpatialDropout2D (0.12) | 4 Estágios (Warmup→FT→CleanCooldown→QAT) | Loss Desacoplada no QAT (CE smooth=0.02, peso neutro)

---

## 1. Contextualização Metodológica Aplicada

- **Curadoria Anti-Leakage (`Opção 3A-1`):** Auditoria MD5 + agrupamento de folhas irmãs via prefixo explícito e `dHash` canônico invariante a $D_4$ (Hamming $\le 2$, trava de grupo $\le 25$). Razão global detectada: **`1.52` imagens/grupo** (`19086` imagens limpas em `12520` grupos únicos). Fator de moderação de Augmentation Online aplicado: **`0.65×`**.
- **Divisão `80/10/10` (`Opção 3B-1`):** `GroupStratifiedSplit` sem vazamento de grupos entre **`15263` Treino**, **`1913` Validação** (usada exclusivamente em `EarlyStopping`, `ReduceLROnPlateau` e `representative_data_gen` do TFLite Int8) e **`1910` Teste Hold-Out Cego**.
- **Desacoplamento da Loss na Fase 3 (QAT):** Fases 1, 2A e 2B treinadas com `CategoricalFocalCrossentropy(gamma=2.0, label_smoothing=0.04)` + `class_weight` ($p^{0.75}$). Na **Fase 3 (QAT Int8)**, a perda foi desacoplada para **`CategoricalCrossentropy(label_smoothing=0.02)` com pesos neutros (`None`)**, evitando a distorção das escalas `FakeQuant` de 8 bits nas camadas `DepthwiseConv2D` observada nas versões `v08–v10`.

---

## 2. Hiperparâmetros e Tempo das 4 Fases

| Estágio | Épocas Executadas | Learning Rate Inicial | Freeze Backbone / BN | MixUp & Ruído | Função de Perda / Pesos | Tempo (min) |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| **Fase 1 (Warmup)** | `8` | `0.0012` | `100%` / Congelado | Ativo | Focal ($\gamma=2.0$) + $p^{0.75}$ | `3.47` |
| **Fase 2A (Fine-Tune)** | `29` | `4.5e-05` | `30%` / Congelado | Ativo (`MixUp=0.15`, `σ=0.008`) | Focal ($\gamma=2.0$) + $p^{0.75}$ | `12.63` |
| **Fase 2B (Clean Cooldown)** | `10` | `1.2e-05` | `10%` / Congelado | **Desligados** | Focal ($\gamma=2.0$) + $p^{0.75}$ | `3.80` |
| **Fase 3 (QAT Int8)** | `10` | `1e-05` | `0%` / BN Folding | **Desligados** | **CE (`smooth=0.02`) + Neutro** | `9.78` |
| **TOTAL** | **`57`** | — | — | — | — | **`29.86 min`** |

---

## 3. Desempenho Global: Validação (10%) vs. Teste Hold-Out Cego (10%)

| Partição / Formato | Top-1 (%) | Top-2 (%) | F1-Macro (%) | Precisão Macro (%) | Recall Macro (%) | Kappa ($\kappa$) | MCC | Conf. Acertos / Erros | ECE (%) | $\Delta$ (Int8 - F32) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Validação (Float32)** | 91.53% | 96.60% | 90.69% | 91.10% | 90.70% | 89.73% | 89.80% | 76.5% / 48.8% | 17.39% | — |
| **Validação (Int8 QAT)** | **86.04%** | 95.09% | **84.67%** | 86.54% | 84.46% | 83.05% | 83.42% | 93.1% / 62.5% | 3.07% | **`-5.49%`** |
| **Teste Cego (Float32)** | 92.20% | 97.64% | 91.39% | 91.82% | 91.32% | 90.53% | 90.58% | 77.1% / 48.3% | 17.64% | — |
| **Teste Cego (Int8 QAT)** | **87.70%** | **96.07%** | **86.44%** | 87.98% | 86.24% | 85.06% | 85.33% | 92.8% / 66.3% | 3.16% | **`-4.50%`** |

---

## 4. Desempenho por Classe no Teste Hold-Out Cego (`Float32` vs. `Int8 QAT`)

| Índice | Classe / Patologia | Amostras Teste | Recall F32 (%) | Recall Int8 (%) | $\Delta$ Recall | F1 Int8 (%) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `0` | **BacterialBlights** | 480 | 98.1% | **99.2%** | `+1.0%` | 98.9% |
| `1` | **Healthy** | 295 | 93.9% | **96.9%** | `+3.1%` | 81.2% |
| `2` | **Mosaic** | 243 | 82.3% | **78.2%** | `-4.1%` | 83.2% |
| `3` | **RedRot** | 311 | 92.9% | **87.5%** | `-5.5%` | 87.2% |
| `4` | **Rust** | 282 | 95.0% | **84.8%** | `-10.3%` | 88.0% |
| `5` | **Yellow** | 299 | 85.6% | **70.9%** | `-14.7%` | 80.2% |

---

## 5. Auditoria de Co-Design no ESP32-S3 N16R8 (`16 MB Flash` / `8 MB Octal PSRAM`)

- **Arquivo `.tflite`:** `model_mbnet_a050_r192_int8.tflite` (**`958.83 KB`** — `9.36%` da partição `/storage` de 10 MB)
- **Parâmetros / Complexidade:** `713.9k` params | **`70.4 MMACs`**
- **Tensor Arena PSRAM Estimada / Recomendada:** `951 KB` $ightarrow$ **`kTensorArenaSize = 960 * 1024`**
- **Ocupação Total Estimada na PSRAM de 8 MB** (Modelo + Arena + Double Buffer + BoxAcc): **`2.37 MB`** (`29.6%` de 8 MB)
- **Scratch SRAM Interna (`esp-nn`):** **`27.3 KB`** (Limite 48 KB: `OK`) | `kDualCoreWorkerScratchSize` rec.: **`29 KB`**
- **Operadores TFLite (`66` nós):** `['ADD', 'CONV_2D', 'DELEGATE', 'DEPTHWISE_CONV_2D', 'FULLY_CONNECTED', 'MEAN', 'SOFTMAX']` — Compatível com `MicroMutableOpResolver<6>`: **`SIM`** | Int8 Puro: **`SIM`**
- **Latência / Vazão / Energia Estimadas (ESP32-S3 @ 240 MHz):** **`~620 ms`** (`1.61 FPS`) | `447 mJ/inf` | **NetScore ($\Omega$):** **`60.71 dB`**

### Constantes Exatas para Migração no Firmware C++ (se esta rede for escolhida)
```cpp
// src/image_processor.cpp -> TARGET_W = 192; TARGET_H = 192;
// src/main.cpp            -> TENSOR_SIZE = 192 * 192 * 3; // 110592 bytes
// src/main.cpp            -> HEALTHY_CLASS_LABEL = "Healthy";
// src/tflite_classifier.cpp -> NUM_CLASSES = 6; kTensorArenaSize = 960 * 1024;
// src/tflite_classifier.cpp -> kDualCoreWorkerScratchSize = 29 * 1024;
```
