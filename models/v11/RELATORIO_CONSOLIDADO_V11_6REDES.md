# Relatório Consolidado de Treinamento — Notebook `v11` (6 Redes: `3α × 2 Resoluções`)

**Data de Geração:** 2026-11-29 14:00:25  
**Ambiente:** TensorFlow `2.21.0` (Legacy Keras 2 + `tfmot`) | **GPU:** `NVIDIA L4` (`TF32=True`) | **Seed:** `42`  
**Hardware Alvo:** ESP32-S3 N16R8 (`16 MB Flash` / `10 MB /storage` / `8 MB Octal PSRAM` / `48 KB Scratch SRAM`)  
**Dataset de Origem:** `/content/drive/MyDrive/tcc/datasets/Sugarcane Plant Diseases Dataset.zip` | **Classes (6):** `['BacterialBlights', 'Healthy', 'Mosaic', 'RedRot', 'Rust', 'Yellow']`  
**Tempo Total Acumulado (6 Redes):** **`224.9 min`**

---

## 1. Resumo da Auditoria Anti-Leakage (`3A-1`) e Split `80/10/10` (`3B-1`)

- **Arquivos Brutos Auditados:** `19926` | **Ilegíveis:** `0`
- **Hashes MD5 Únicos:** `19086` | **Colisões MD5 entre classes removidas:** `0`
- **Amostras Limpas Totais:** **`19086`** agrupadas em **`12520` grupos únicos** (razão média **`1.52` imgs/grupo**).
- **Particionamento por Grupo (`0% leakage`):** **`15263` Treino (80%)** / **`1913` Validação (10%)** / **`1910` Teste Hold-Out Cego (10%)**.
- **Moderação de Augmentation Online:** `0.65×` (`pre_augmentacao_detectada=True`).
- **Desacoplamento da Loss na Fase 3 (QAT):** Fases 1, 2A e 2B com `Focal Loss (γ=2.0)` + `p^0.75`; Fase 3 (QAT) com `CategoricalCrossentropy(label_smoothing=0.02)` + pesos neutros (`None`).

---

## 2. Comparativo Global no Teste Hold-Out Cego (`10%`) — Float32 vs. TFLite Int8 QAT

| # | Rede / Variante | Res. | Acc F32 | **Acc Int8 (Teste)** | $\Delta$ (Int8 - F32) | Top-2 Int8 | **F1-Macro Int8** | Kappa ($\kappa$) | MCC | ECE Int8 | Val Int8 | Tempo |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | `MobileNetV2 α=0.35` | `192×192` | 93.04% | **89.90%** | `-3.14%` | 96.70% | **88.77%** | 87.73% | 87.78% | 1.20% | 89.07% | 29.2m |
| 2 | `MobileNetV2 α=0.50` | `192×192` | 92.20% | **87.70%** | `-4.50%` | 96.07% | **86.44%** | 85.06% | 85.33% | 3.16% | 86.04% | 29.9m |
| 3 | `MobileNetV2 α=0.75` | `192×192` | 93.56% | **87.54%** | `-6.02%` | 96.18% | **86.02%** | 84.86% | 85.11% | 2.93% | 88.03% | 38.0m |
| 4 | `MobileNetV2 α=0.35` | `224×224` | 94.03% | **90.16%** | `-3.87%` | 97.28% | **88.93%** | 88.04% | 88.14% | 1.49% | 89.86% | 35.6m |
| 5 | `MobileNetV2 α=0.50` | `224×224` | 93.40% | **89.69%** | `-3.72%` | 96.96% | **88.67%** | 87.48% | 87.73% | 1.92% | 88.66% | 40.9m |
| 6 | `MobileNetV2 α=0.75` | `224×224` | 94.14% | **89.58%** | `-4.55%` | 96.86% | **88.30%** | 87.34% | 87.48% | 1.17% | 89.07% | 51.3m |

---

## 3. Recall Int8 (%) por Classe no Teste Hold-Out Cego

| Classe / Patologia | Teste | `α=0.35 @192` | `α=0.50 @192` | `α=0.75 @192` | `α=0.35 @224` | `α=0.50 @224` | `α=0.75 @224` |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **BacterialBlights** | 480 | 98.8% | 99.2% | 99.4% | 99.4% | 99.4% | 99.6% |
| **Healthy** | 295 | 93.6% | 96.9% | 96.6% | 93.9% | 96.6% | 94.2% |
| **Mosaic** | 243 | 77.8% | 78.2% | 72.0% | 74.5% | 79.8% | 73.3% |
| **RedRot** | 311 | 86.2% | 87.5% | 88.4% | 90.4% | 89.4% | 89.1% |
| **Rust** | 282 | 91.5% | 84.8% | 87.6% | 91.5% | 91.1% | 93.6% |
| **Yellow** | 299 | 84.3% | 70.9% | 71.2% | 82.9% | 74.2% | 78.9% |

---

## 4. Matriz de Co-Design Hardware/Software — ESP32-S3 N16R8 (`16 MB Flash` / `8 MB PSRAM`)

| Rede | Res. | Params | MMACs | Flash `.tflite` (% de 10 MB) | Arena Rec. | PSRAM Total (% de 8 MB) | Scratch SRAM | Latência Est. | Energia | NetScore ($\Omega$) | Ops C++ |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `α=0.35` | `192` | 417.9k | 42.6M | 617.4 KB (6.0%) | `896 KB` | 1.97 MB (24.6%) | 23.9 KB | **~378 ms** (2.64 FPS) | 273 mJ | **65.6 dB** | Sim |
| `α=0.50` | `192` | 713.9k | 70.4M | 958.8 KB (9.4%) | `960 KB` | 2.37 MB (29.6%) | 27.3 KB | **~620 ms** (1.61 FPS) | 447 mJ | **60.7 dB** | Sim |
| `α=0.75` | `192` | 1389.8k | 152.7M | 1713.7 KB (16.7%) | `1728 KB` | 3.85 MB (48.2%) | 32.9 KB | **~1315 ms** (0.76 FPS) | 947 mJ | **54.4 dB** | Sim |
| `α=0.35` | `224` | 417.9k | 58.0M | 617.4 KB (6.0%) | `1152 KB` | 2.40 MB (30.0%) | 23.9 KB | **~497 ms** (2.01 FPS) | 358 mJ | **64.4 dB** | Sim |
| `α=0.50` | `224` | 713.9k | 95.9M | 958.8 KB (9.4%) | `1280 KB` | 2.86 MB (35.7%) | 27.3 KB | **~816 ms** (1.23 FPS) | 588 mJ | **59.8 dB** | Sim |
| `α=0.75` | `224` | 1389.8k | 207.8M | 1713.7 KB (16.7%) | `2304 KB` | 4.59 MB (57.4%) | 32.9 KB | **~1739 ms** (0.58 FPS) | 1252 mJ | **53.5 dB** | Sim |

---

## 5. Destaques Comparativos de Engenharia (Decisão Pareto N16R8)

### 🏆 Destaque Tempo Real Embarcado (`<= 550 ms` no silício real): `MobileNetV2 (α=0.35 @ 192×192 — Grid 6×6)`
- **Subpasta:** `01_mobilenetv2_a035_192x192_boxavg_4stage_cleancooldown_qat_ce_int8`
- **Teste Cego Int8 (Colab):** Top-1 `89.90%` | F1-Macro `88.77%` | Top-2 `96.70%` | ECE `1.20%`
- **Hardware N16R8 (silício real `P1`):** Flash `617.4 KB` | Arena `642 KB` | Inferência **`404.8 ± 1.0 ms`** (`544.3 ms` ciclo) | `D2-B1 = 21.00%` | `AUROC OOD = 67.85%`
- *(Nota: na saída original do notebook, o modelo `04` (`α=0.35 @ 224×224`) havia sido copiado para `CAMPEAO_TEMPO_REAL_int8.tflite` por causa da estimativa teórica `~497 ms <= 550 ms`. Após a medição em silício real mostrar `552.4 ms` no `04` contra `404.8 ms` no `01`, o alias `CAMPEAO_TEMPO_REAL_int8.tflite` e `.h` foi atualizado para o modelo `01` em `2026-12-18`.)*

### 🏆 Destaque Acurácia Absoluta N16R8 (16 MB Flash / 8 MB PSRAM): `MobileNetV2 (α=0.35 @ 224×224 — Grid 7×7)`
- **Subpasta:** `04_mobilenetv2_a035_224x224_boxavg_4stage_cleancooldown_qat_ce_int8`
- **Teste Cego Int8:** Top-1 **`90.16%`** | F1-Macro **`88.93%`** | Top-2 **`97.28%`** | ECE **`1.49%`**
- **Hardware N16R8:** Flash `617.4 KB` | Arena `1152 KB` | PSRAM Total `2.40/8.0 MB` | Latência `~497 ms` (`2.01 FPS`)

---

## 6. Inventário Completo de TODOS os 6 Modelos Salvos no Google Drive

- **Pasta centralizada com todos os 6 `.tflite`, 6 `.h` e 6 `.md`:** `todos_os_6_modelos/`

- **[1/6] `01_mobilenetv2_a035_192x192_boxavg_4stage_cleancooldown_qat_ce_int8/`** (`617.4 KB`) — salvo na subpasta individual e consolidado em `todos_os_6_modelos/01_model_mbnet_a035_r192_int8.tflite` + `01_model_mbnet_a035_r192_cane_disease.h` + `01_report_mbnet_a035_r192.md`.
- **[2/6] `02_mobilenetv2_a050_192x192_boxavg_4stage_cleancooldown_qat_ce_int8/`** (`958.8 KB`) — salvo na subpasta individual e consolidado em `todos_os_6_modelos/02_model_mbnet_a050_r192_int8.tflite` + `02_model_mbnet_a050_r192_cane_disease.h` + `02_report_mbnet_a050_r192.md`.
- **[3/6] `03_mobilenetv2_a075_192x192_boxavg_4stage_cleancooldown_qat_ce_int8/`** (`1713.7 KB`) — salvo na subpasta individual e consolidado em `todos_os_6_modelos/03_model_mbnet_a075_r192_int8.tflite` + `03_model_mbnet_a075_r192_cane_disease.h` + `03_report_mbnet_a075_r192.md`.
- **[4/6] `04_mobilenetv2_a035_224x224_boxavg_4stage_cleancooldown_qat_ce_int8/`** (`617.4 KB`) — salvo na subpasta individual e consolidado em `todos_os_6_modelos/04_model_mbnet_a035_r224_int8.tflite` + `04_model_mbnet_a035_r224_cane_disease.h` + `04_report_mbnet_a035_r224.md`.
- **[5/6] `05_mobilenetv2_a050_224x224_boxavg_4stage_cleancooldown_qat_ce_int8/`** (`958.8 KB`) — salvo na subpasta individual e consolidado em `todos_os_6_modelos/05_model_mbnet_a050_r224_int8.tflite` + `05_model_mbnet_a050_r224_cane_disease.h` + `05_report_mbnet_a050_r224.md`.
- **[6/6] `06_mobilenetv2_a075_224x224_boxavg_4stage_cleancooldown_qat_ce_int8/`** (`1713.7 KB`) — salvo na subpasta individual e consolidado em `todos_os_6_modelos/06_model_mbnet_a075_r224_int8.tflite` + `06_model_mbnet_a075_r224_cane_disease.h` + `06_report_mbnet_a075_r224.md`.
