# Relatório de Treinamento — MobileNetV2 (α=0.35 @ 224×224 — Grid 7×7) (`v11`)

**Subpasta / Identificador:** `04_mobilenetv2_a035_224x224_boxavg_4stage_cleancooldown_qat_ce_int8`  
**Data de Geração:** 2026-11-29 12:17:14 | **GPU:** `NVIDIA L4` (`TF32=True`) | **Seed:** `42`  
**Dataset de Origem:** `/content/drive/MyDrive/tcc/datasets/Sugarcane Plant Diseases Dataset.zip` (6 classes)  
**Estratégia:** MobileNetV2 α=0.35 @ 224×224 | BoxAvg (area) | Anti-Leakage D4-dHash + Split 80/10/10 | SpatialDropout2D (0.05) | 4 Estágios (Warmup→FT→CleanCooldown→QAT) | Loss Desacoplada no QAT (CE smooth=0.02, peso neutro)

---

## 1. Contextualização Metodológica Aplicada

- **Curadoria Anti-Leakage (`Opção 3A-1`):** Auditoria MD5 + agrupamento de folhas irmãs via prefixo explícito e `dHash` canônico invariante a $D_4$ (Hamming $\le 2$, trava de grupo $\le 25$). Razão global detectada: **`1.52` imagens/grupo** (`19086` imagens limpas em `12520` grupos únicos). Fator de moderação de Augmentation Online aplicado: **`0.65×`**.
- **Divisão `80/10/10` (`Opção 3B-1`):** `GroupStratifiedSplit` sem vazamento de grupos entre **`15263` Treino**, **`1913` Validação** (usada exclusivamente em `EarlyStopping`, `ReduceLROnPlateau` e `representative_data_gen` do TFLite Int8) e **`1910` Teste Hold-Out Cego**.
- **Desacoplamento da Loss na Fase 3 (QAT):** Fases 1, 2A e 2B treinadas com `CategoricalFocalCrossentropy(gamma=2.0, label_smoothing=0.02)` + `class_weight` ($p^{0.75}$). Na **Fase 3 (QAT Int8)**, a perda foi desacoplada para **`CategoricalCrossentropy(label_smoothing=0.02)` com pesos neutros (`None`)**, evitando a distorção das escalas `FakeQuant` de 8 bits nas camadas `DepthwiseConv2D` observada nas versões `v08–v10`.

---

## 2. Hiperparâmetros e Tempo das 4 Fases

| Estágio | Épocas Executadas | Learning Rate Inicial | Freeze Backbone / BN | MixUp & Ruído | Função de Perda / Pesos | Tempo (min) |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| **Fase 1 (Warmup)** | `11` | `0.0012` | `100%` / Congelado | Ativo | Focal ($\gamma=2.0$) + $p^{0.75}$ | `4.04` |
| **Fase 2A (Fine-Tune)** | `26` | `6e-05` | `0%` / Congelado | Ativo (`MixUp=0.0`, `σ=0.000`) | Focal ($\gamma=2.0$) + $p^{0.75}$ | `10.42` |
| **Fase 2B (Clean Cooldown)** | `10` | `1.5e-05` | `0%` / Congelado | **Desligados** | Focal ($\gamma=2.0$) + $p^{0.75}$ | `4.12` |
| **Fase 3 (QAT Int8)** | `18` | `1e-05` | `0%` / BN Folding | **Desligados** | **CE (`smooth=0.02`) + Neutro** | `16.91` |
| **TOTAL** | **`65`** | — | — | — | — | **`35.64 min`** |

---

## 3. Desempenho Global: Validação (10%) vs. Teste Hold-Out Cego (10%)

| Partição / Formato | Top-1 (%) | Top-2 (%) | F1-Macro (%) | Precisão Macro (%) | Recall Macro (%) | Kappa ($\kappa$) | MCC | Conf. Acertos / Erros | ECE (%) | $\Delta$ (Int8 - F32) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Validação (Float32)** | 92.84% | 97.23% | 92.15% | 92.20% | 92.35% | 91.32% | 91.36% | 81.4% / 49.5% | 14.09% | — |
| **Validação (Int8 QAT)** | **89.86%** | 96.03% | **88.84%** | 89.18% | 88.85% | 87.69% | 87.76% | 93.4% / 59.6% | 0.94% | **`-2.98%`** |
| **Teste Cego (Float32)** | 94.03% | 98.38% | 93.37% | 93.50% | 93.34% | 92.75% | 92.77% | 80.9% / 50.9% | 14.95% | — |
| **Teste Cego (Int8 QAT)** | **90.16%** | **97.28%** | **88.93%** | 89.66% | 88.76% | 88.04% | 88.14% | 93.5% / 61.2% | 1.49% | **`-3.87%`** |

---

## 4. Desempenho por Classe no Teste Hold-Out Cego (`Float32` vs. `Int8 QAT`)

| Índice | Classe / Patologia | Amostras Teste | Recall F32 (%) | Recall Int8 (%) | $\Delta$ Recall | F1 Int8 (%) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `0` | **BacterialBlights** | 480 | 100.0% | **99.4%** | `-0.6%` | 99.1% |
| `1` | **Healthy** | 295 | 95.3% | **93.9%** | `-1.4%` | 84.8% |
| `2` | **Mosaic** | 243 | 89.3% | **74.5%** | `-14.8%` | 81.2% |
| `3` | **RedRot** | 311 | 91.0% | **90.4%** | `-0.6%` | 90.5% |
| `4` | **Rust** | 282 | 97.5% | **91.5%** | `-6.0%` | 91.0% |
| `5` | **Yellow** | 299 | 87.0% | **82.9%** | `-4.0%` | 87.0% |

---

## 5. Auditoria de Co-Design no ESP32-S3 N16R8 (`16 MB Flash` / `8 MB Octal PSRAM`)

- **Arquivo `.tflite`:** `model_mbnet_a035_r224_int8.tflite` (**`617.44 KB`** — `6.03%` da partição `/storage` de 10 MB)
- **Parâmetros / Complexidade:** `417.9k` params | **`58.0 MMACs`**
- **Tensor Arena PSRAM Estimada / Recomendada:** `1134 KB` $ightarrow$ **`kTensorArenaSize = 1152 * 1024`**
- **Ocupação Total Estimada na PSRAM de 8 MB** (Modelo + Arena + Double Buffer + BoxAcc): **`2.40 MB`** (`30.0%` de 8 MB)
- **Scratch SRAM Interna (`esp-nn`):** **`23.9 KB`** (Limite 48 KB: `OK`) | `kDualCoreWorkerScratchSize` rec.: **`25 KB`**
- **Operadores TFLite (`66` nós):** `['ADD', 'CONV_2D', 'DELEGATE', 'DEPTHWISE_CONV_2D', 'FULLY_CONNECTED', 'MEAN', 'SOFTMAX']` — Compatível com `MicroMutableOpResolver<6>`: **`SIM`** | Int8 Puro: **`SIM`**
- **Latência / Vazão / Energia Estimadas (ESP32-S3 @ 240 MHz):** **`~497 ms`** (`2.01 FPS`) | `358 mJ/inf` | **NetScore ($\Omega$):** **`64.35 dB`**

### Constantes Exatas para Migração no Firmware C++ (se esta rede for escolhida)
```cpp
// src/image_processor.cpp -> TARGET_W = 224; TARGET_H = 224;
// src/main.cpp            -> TENSOR_SIZE = 224 * 224 * 3; // 150528 bytes
// src/main.cpp            -> HEALTHY_CLASS_LABEL = "Healthy";
// src/tflite_classifier.cpp -> NUM_CLASSES = 6; kTensorArenaSize = 1152 * 1024;
// src/tflite_classifier.cpp -> kDualCoreWorkerScratchSize = 25 * 1024;
```
