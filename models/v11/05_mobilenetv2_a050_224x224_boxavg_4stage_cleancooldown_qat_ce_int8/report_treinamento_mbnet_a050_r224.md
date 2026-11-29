# Relatório de Treinamento — MobileNetV2 (α=0.50 @ 224×224 — Grid 7×7) (`v11`)

**Subpasta / Identificador:** `05_mobilenetv2_a050_224x224_boxavg_4stage_cleancooldown_qat_ce_int8`  
**Data de Geração:** 2026-11-29 12:59:25 | **GPU:** `NVIDIA L4` (`TF32=True`) | **Seed:** `42`  
**Dataset de Origem:** `/content/drive/MyDrive/tcc/datasets/Sugarcane Plant Diseases Dataset.zip` (6 classes)  
**Estratégia:** MobileNetV2 α=0.50 @ 224×224 | BoxAvg (area) | Anti-Leakage D4-dHash + Split 80/10/10 | SpatialDropout2D (0.12) | 4 Estágios (Warmup→FT→CleanCooldown→QAT) | Loss Desacoplada no QAT (CE smooth=0.02, peso neutro)

---

## 1. Contextualização Metodológica Aplicada

- **Curadoria Anti-Leakage (`Opção 3A-1`):** Auditoria MD5 + agrupamento de folhas irmãs via prefixo explícito e `dHash` canônico invariante a $D_4$ (Hamming $\le 2$, trava de grupo $\le 25$). Razão global detectada: **`1.52` imagens/grupo** (`19086` imagens limpas em `12520` grupos únicos). Fator de moderação de Augmentation Online aplicado: **`0.65×`**.
- **Divisão `80/10/10` (`Opção 3B-1`):** `GroupStratifiedSplit` sem vazamento de grupos entre **`15263` Treino**, **`1913` Validação** (usada exclusivamente em `EarlyStopping`, `ReduceLROnPlateau` e `representative_data_gen` do TFLite Int8) e **`1910` Teste Hold-Out Cego**.
- **Desacoplamento da Loss na Fase 3 (QAT):** Fases 1, 2A e 2B treinadas com `CategoricalFocalCrossentropy(gamma=2.0, label_smoothing=0.04)` + `class_weight` ($p^{0.75}$). Na **Fase 3 (QAT Int8)**, a perda foi desacoplada para **`CategoricalCrossentropy(label_smoothing=0.02)` com pesos neutros (`None`)**, evitando a distorção das escalas `FakeQuant` de 8 bits nas camadas `DepthwiseConv2D` observada nas versões `v08–v10`.

---

## 2. Hiperparâmetros e Tempo das 4 Fases

| Estágio | Épocas Executadas | Learning Rate Inicial | Freeze Backbone / BN | MixUp & Ruído | Função de Perda / Pesos | Tempo (min) |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| **Fase 1 (Warmup)** | `7` | `0.0012` | `100%` / Congelado | Ativo | Focal ($\gamma=2.0$) + $p^{0.75}$ | `4.10` |
| **Fase 2A (Fine-Tune)** | `35` | `4.5e-05` | `30%` / Congelado | Ativo (`MixUp=0.15`, `σ=0.008`) | Focal ($\gamma=2.0$) + $p^{0.75}$ | `20.47` |
| **Fase 2B (Clean Cooldown)** | `10` | `1.2e-05` | `10%` / Congelado | **Desligados** | Focal ($\gamma=2.0$) + $p^{0.75}$ | `5.08` |
| **Fase 3 (QAT Int8)** | `10` | `1e-05` | `0%` / BN Folding | **Desligados** | **CE (`smooth=0.02`) + Neutro** | `11.15` |
| **TOTAL** | **`62`** | — | — | — | — | **`40.94 min`** |

---

## 3. Desempenho Global: Validação (10%) vs. Teste Hold-Out Cego (10%)

| Partição / Formato | Top-1 (%) | Top-2 (%) | F1-Macro (%) | Precisão Macro (%) | Recall Macro (%) | Kappa ($\kappa$) | MCC | Conf. Acertos / Erros | ECE (%) | $\Delta$ (Int8 - F32) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Validação (Float32)** | 92.58% | 97.23% | 91.87% | 92.02% | 91.98% | 91.00% | 91.04% | 77.4% / 48.4% | 17.44% | — |
| **Validação (Int8 QAT)** | **88.66%** | 96.29% | **87.61%** | 89.43% | 87.30% | 86.22% | 86.54% | 93.8% / 61.8% | 1.99% | **`-3.92%`** |
| **Teste Cego (Float32)** | 93.40% | 98.06% | 92.80% | 92.95% | 92.86% | 92.00% | 92.04% | 77.9% / 48.6% | 17.77% | — |
| **Teste Cego (Int8 QAT)** | **89.69%** | **96.96%** | **88.67%** | 90.18% | 88.43% | 87.48% | 87.73% | 93.8% / 64.5% | 1.92% | **`-3.72%`** |

---

## 4. Desempenho por Classe no Teste Hold-Out Cego (`Float32` vs. `Int8 QAT`)

| Índice | Classe / Patologia | Amostras Teste | Recall F32 (%) | Recall Int8 (%) | $\Delta$ Recall | F1 Int8 (%) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `0` | **BacterialBlights** | 480 | 97.9% | **99.4%** | `+1.5%` | 98.8% |
| `1` | **Healthy** | 295 | 94.2% | **96.6%** | `+2.4%` | 81.5% |
| `2` | **Mosaic** | 243 | 88.9% | **79.8%** | `-9.1%` | 83.8% |
| `3` | **RedRot** | 311 | 91.3% | **89.4%** | `-1.9%` | 92.1% |
| `4` | **Rust** | 282 | 97.2% | **91.1%** | `-6.0%` | 91.9% |
| `5` | **Yellow** | 299 | 87.6% | **74.2%** | `-13.4%` | 83.9% |

---

## 5. Auditoria de Co-Design no ESP32-S3 N16R8 (`16 MB Flash` / `8 MB Octal PSRAM`)

- **Arquivo `.tflite`:** `model_mbnet_a050_r224_int8.tflite` (**`958.83 KB`** — `9.36%` da partição `/storage` de 10 MB)
- **Parâmetros / Complexidade:** `713.9k` params | **`95.9 MMACs`**
- **Tensor Arena PSRAM Estimada / Recomendada:** `1267 KB` $ightarrow$ **`kTensorArenaSize = 1280 * 1024`**
- **Ocupação Total Estimada na PSRAM de 8 MB** (Modelo + Arena + Double Buffer + BoxAcc): **`2.86 MB`** (`35.7%` de 8 MB)
- **Scratch SRAM Interna (`esp-nn`):** **`27.3 KB`** (Limite 48 KB: `OK`) | `kDualCoreWorkerScratchSize` rec.: **`29 KB`**
- **Operadores TFLite (`66` nós):** `['ADD', 'CONV_2D', 'DELEGATE', 'DEPTHWISE_CONV_2D', 'FULLY_CONNECTED', 'MEAN', 'SOFTMAX']` — Compatível com `MicroMutableOpResolver<6>`: **`SIM`** | Int8 Puro: **`SIM`**
- **Latência / Vazão / Energia Estimadas (ESP32-S3 @ 240 MHz):** **`~816 ms`** (`1.23 FPS`) | `588 mJ/inf` | **NetScore ($\Omega$):** **`59.76 dB`**

### Constantes Exatas para Migração no Firmware C++ (se esta rede for escolhida)
```cpp
// src/image_processor.cpp -> TARGET_W = 224; TARGET_H = 224;
// src/main.cpp            -> TENSOR_SIZE = 224 * 224 * 3; // 150528 bytes
// src/main.cpp            -> HEALTHY_CLASS_LABEL = "Healthy";
// src/tflite_classifier.cpp -> NUM_CLASSES = 6; kTensorArenaSize = 1280 * 1024;
// src/tflite_classifier.cpp -> kDualCoreWorkerScratchSize = 29 * 1024;
```
