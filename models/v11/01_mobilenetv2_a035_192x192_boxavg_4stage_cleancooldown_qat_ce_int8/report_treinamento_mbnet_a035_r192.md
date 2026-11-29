# Relatório de Treinamento — MobileNetV2 (α=0.35 @ 192×192 — Grid 6×6) (`v11`)

**Subpasta / Identificador:** `01_mobilenetv2_a035_192x192_boxavg_4stage_cleancooldown_qat_ce_int8`  
**Data de Geração:** 2026-11-29 10:30:12 | **GPU:** `NVIDIA L4` (`TF32=True`) | **Seed:** `42`  
**Dataset de Origem:** `/content/drive/MyDrive/tcc/datasets/Sugarcane Plant Diseases Dataset.zip` (6 classes)  
**Estratégia:** MobileNetV2 α=0.35 @ 192×192 | BoxAvg (area) | Anti-Leakage D4-dHash + Split 80/10/10 | SpatialDropout2D (0.05) | 4 Estágios (Warmup→FT→CleanCooldown→QAT) | Loss Desacoplada no QAT (CE smooth=0.02, peso neutro)

---

## 1. Contextualização Metodológica Aplicada

- **Curadoria Anti-Leakage (`Opção 3A-1`):** Auditoria MD5 + agrupamento de folhas irmãs via prefixo explícito e `dHash` canônico invariante a $D_4$ (Hamming $\le 2$, trava de grupo $\le 25$). Razão global detectada: **`1.52` imagens/grupo** (`19086` imagens limpas em `12520` grupos únicos). Fator de moderação de Augmentation Online aplicado: **`0.65×`**.
- **Divisão `80/10/10` (`Opção 3B-1`):** `GroupStratifiedSplit` sem vazamento de grupos entre **`15263` Treino**, **`1913` Validação** (usada exclusivamente em `EarlyStopping`, `ReduceLROnPlateau` e `representative_data_gen` do TFLite Int8) e **`1910` Teste Hold-Out Cego**.
- **Desacoplamento da Loss na Fase 3 (QAT):** Fases 1, 2A e 2B treinadas com `CategoricalFocalCrossentropy(gamma=2.0, label_smoothing=0.02)` + `class_weight` ($p^{0.75}$). Na **Fase 3 (QAT Int8)**, a perda foi desacoplada para **`CategoricalCrossentropy(label_smoothing=0.02)` com pesos neutros (`None`)**, evitando a distorção das escalas `FakeQuant` de 8 bits nas camadas `DepthwiseConv2D` observada nas versões `v08–v10`.

---

## 2. Hiperparâmetros e Tempo das 4 Fases

| Estágio | Épocas Executadas | Learning Rate Inicial | Freeze Backbone / BN | MixUp & Ruído | Função de Perda / Pesos | Tempo (min) |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| **Fase 1 (Warmup)** | `11` | `0.0012` | `100%` / Congelado | Ativo | Focal ($\gamma=2.0$) + $p^{0.75}$ | `3.10` |
| **Fase 2A (Fine-Tune)** | `35` | `6e-05` | `0%` / Congelado | Ativo (`MixUp=0.0`, `σ=0.000`) | Focal ($\gamma=2.0$) + $p^{0.75}$ | `10.66` |
| **Fase 2B (Clean Cooldown)** | `10` | `1.5e-05` | `0%` / Congelado | **Desligados** | Focal ($\gamma=2.0$) + $p^{0.75}$ | `3.17` |
| **Fase 3 (QAT Int8)** | `15` | `1e-05` | `0%` / BN Folding | **Desligados** | **CE (`smooth=0.02`) + Neutro** | `12.10` |
| **TOTAL** | **`71`** | — | — | — | — | **`29.21 min`** |

---

## 3. Desempenho Global: Validação (10%) vs. Teste Hold-Out Cego (10%)

| Partição / Formato | Top-1 (%) | Top-2 (%) | F1-Macro (%) | Precisão Macro (%) | Recall Macro (%) | Kappa ($\kappa$) | MCC | Conf. Acertos / Erros | ECE (%) | $\Delta$ (Int8 - F32) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Validação (Float32)** | 91.58% | 97.33% | 90.80% | 91.04% | 90.84% | 89.79% | 89.84% | 80.5% / 51.4% | 13.53% | — |
| **Validação (Int8 QAT)** | **89.07%** | 95.71% | **87.96%** | 88.34% | 87.97% | 86.74% | 86.81% | 93.6% / 59.9% | 1.15% | **`-2.51%`** |
| **Teste Cego (Float32)** | 93.04% | 97.75% | 92.28% | 92.56% | 92.22% | 91.55% | 91.58% | 80.6% / 50.6% | 14.54% | — |
| **Teste Cego (Int8 QAT)** | **89.90%** | **96.70%** | **88.77%** | 89.18% | 88.67% | 87.73% | 87.78% | 93.6% / 61.3% | 1.20% | **`-3.14%`** |

---

## 4. Desempenho por Classe no Teste Hold-Out Cego (`Float32` vs. `Int8 QAT`)

| Índice | Classe / Patologia | Amostras Teste | Recall F32 (%) | Recall Int8 (%) | $\Delta$ Recall | F1 Int8 (%) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `0` | **BacterialBlights** | 480 | 98.5% | **98.8%** | `+0.2%` | 98.1% |
| `1` | **Healthy** | 295 | 95.3% | **93.6%** | `-1.7%` | 87.5% |
| `2` | **Mosaic** | 243 | 83.1% | **77.8%** | `-5.3%` | 82.5% |
| `3` | **RedRot** | 311 | 91.3% | **86.2%** | `-5.1%` | 88.3% |
| `4` | **Rust** | 282 | 96.8% | **91.5%** | `-5.3%` | 88.7% |
| `5` | **Yellow** | 299 | 88.3% | **84.3%** | `-4.0%` | 87.5% |

---

## 5. Auditoria de Co-Design no ESP32-S3 N16R8 (`16 MB Flash` / `8 MB Octal PSRAM`)

- **Arquivo `.tflite`:** `model_mbnet_a035_r192_int8.tflite` (**`617.44 KB`** — `6.03%` da partição `/storage` de 10 MB)
- **Parâmetros / Complexidade:** `417.9k` params | **`42.6 MMACs`**
- **Tensor Arena PSRAM Estimada / Recomendada:** `854 KB` $ightarrow$ **`kTensorArenaSize = 896 * 1024`**
- **Ocupação Total Estimada na PSRAM de 8 MB** (Modelo + Arena + Double Buffer + BoxAcc): **`1.97 MB`** (`24.6%` de 8 MB)
- **Scratch SRAM Interna (`esp-nn`):** **`23.9 KB`** (Limite 48 KB: `OK`) | `kDualCoreWorkerScratchSize` rec.: **`25 KB`**
- **Operadores TFLite (`66` nós):** `['ADD', 'CONV_2D', 'DELEGATE', 'DEPTHWISE_CONV_2D', 'FULLY_CONNECTED', 'MEAN', 'SOFTMAX']` — Compatível com `MicroMutableOpResolver<6>`: **`SIM`** | Int8 Puro: **`SIM`**
- **Latência / Vazão / Energia Estimadas (ESP32-S3 @ 240 MHz):** **`~378 ms`** (`2.64 FPS`) | `273 mJ/inf` | **NetScore ($\Omega$):** **`65.64 dB`**

### Constantes Exatas para Migração no Firmware C++ (se esta rede for escolhida)
```cpp
// src/image_processor.cpp -> TARGET_W = 192; TARGET_H = 192;
// src/main.cpp            -> TENSOR_SIZE = 192 * 192 * 3; // 110592 bytes
// src/main.cpp            -> HEALTHY_CLASS_LABEL = "Healthy";
// src/tflite_classifier.cpp -> NUM_CLASSES = 6; kTensorArenaSize = 896 * 1024;
// src/tflite_classifier.cpp -> kDualCoreWorkerScratchSize = 25 * 1024;
```
