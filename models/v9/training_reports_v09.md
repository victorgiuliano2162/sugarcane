# Relatório Consolidado de Treinamento — Notebook v09 (`training_reports_v09.md`)

**Data de Geração:** 2026-11-28 01:16:00  
**Framework:** TensorFlow `2.21.0` (Legacy Keras 2 + `tfmot`) | **GPU Ativa:** `True` | **Seed:** `42`  
**Entrada:** `160x160x3` (`interpolation='area'`) | **Batch Size:** `32` | **Classes:** `11`  
**Dataset de Origem:** `/content/drive/MyDrive/tcc/datasets/Sugarcane leaf image dataset`

---

## 1. Resumo da Curadoria MD5 (Split Estratificado 80/20)

- **Amostras de Treino Limpas:** `4313`
- **Amostras de Validação Limpas:** `1076`

---

## 2. Configuração e Duração do Treinamento por Escala ($\alpha$)

| Recorte ($\alpha$) | Dropout / L2 / Smooth | Ruído / MixUp | Freeze Fase 2 | Épocas Executadas (F1 / F2 / QAT) | Tempo Total |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0.35` | `0.3` / `1e-05` / `0.02` | `0.0` / `0.0` | `0%` | 15 / 30 / 13 | **9.1 min** |
| `0.50` | `0.4` / `5e-05` / `0.04` | `0.015` / `0.15` | `25%` | 14 / 48 / 13 | **12.1 min** |
| `0.75` | `0.5` / `0.00015` / `0.06` | `0.025` / `0.25` | `45%` | 13 / 45 / 11 | **12.1 min** |

---

## 3. Desempenho Global: Float32 vs. TFLite Int8 (QAT)

| Modelo | Top-1 F32 | Top-1 Int8 | $\Delta$ (Int8 - F32) | Top-2 Int8 | F1-Macro Int8 | Kappa ($\kappa$) | MCC | Conf. Acertos / Erros | ECE Int8 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MobileNetV2 $\alpha=0.35$** | 96.19% | **81.97%** | `-14.22%` | 94.24% | 79.95% | 79.30% | 79.60% | 84.5% / 62.0% | 2.10% |
| **MobileNetV2 $\alpha=0.50$** | 94.80% | **81.69%** | `-13.10%` | 94.61% | 83.50% | 79.25% | 79.91% | 83.7% / 59.9% | 2.70% |
| **MobileNetV2 $\alpha=0.75$** | 93.68% | **82.06%** | `-11.62%` | 95.26% | 83.41% | 79.65% | 80.28% | 77.6% / 54.2% | 8.68% |

---

## 4. Recall (%) por Patologia / Classe

| Classe / Patologia | Val | $\alpha=0.35$ F32 | $\alpha=0.35$ Int8 | $\Delta_{0.35}$ | $\alpha=0.50$ F32 | $\alpha=0.50$ Int8 | $\Delta_{0.50}$ | $\alpha=0.75$ F32 | $\alpha=0.75$ Int8 | $\Delta_{0.75}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Banded Chlorosis** | 63 | 95.2% | 85.7% | -9.5% | 98.4% | 88.9% | -9.5% | 96.8% | 88.9% | -7.9% |
| **Brown Spot** | 282 | 96.1% | 78.7% | -17.4% | 87.6% | 58.2% | -29.4% | 89.4% | 61.7% | -27.7% |
| **BrownRust** | 41 | 92.7% | 95.1% | +2.4% | 95.1% | 92.7% | -2.4% | 82.9% | 95.1% | +12.2% |
| **Dried Leaves** | 50 | 98.0% | 70.0% | -28.0% | 98.0% | 98.0% | +0.0% | 94.0% | 80.0% | -14.0% |
| **Grassy shoot** | 69 | 98.6% | 100.0% | +1.4% | 100.0% | 100.0% | +0.0% | 100.0% | 100.0% | +0.0% |
| **Healthy Leaves** | 83 | 98.8% | 94.0% | -4.8% | 98.8% | 97.6% | -1.2% | 100.0% | 98.8% | -1.2% |
| **Pokkah Boeng** | 37 | 97.3% | 62.2% | -35.1% | 100.0% | 91.9% | -8.1% | 100.0% | 100.0% | +0.0% |
| **Sett Rot** | 130 | 100.0% | 93.1% | -6.9% | 100.0% | 97.7% | -2.3% | 100.0% | 100.0% | +0.0% |
| **Viral Disease** | 109 | 90.8% | 78.9% | -11.9% | 94.5% | 94.5% | +0.0% | 85.3% | 79.8% | -5.5% |
| **Yellow Leaf** | 177 | 94.9% | 73.4% | -21.5% | 94.9% | 71.2% | -23.7% | 94.9% | 76.3% | -18.6% |
| **smut** | 35 | 97.1% | 71.4% | -25.7% | 97.1% | 91.4% | -5.7% | 97.1% | 97.1% | +0.0% |

---

## 5. Matriz de Co-Design ESP32-S3 e Seleção Final

| Modelo (Int8 QAT) | Params | MMACs | Flash `.tflite` | Arena Est. | Scratch SRAM `esp-nn` | Latência Est. | Energia | NetScore ($\Omega$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `MobileNetV2 α=0.35` | 424.3k | 29.6M | 623.9 KB (40.6%) | 616 KB | 23.9 KB (OK) | 283 ms (3.53 FPS) | 204 mJ | 65.6 dB |
| `MobileNetV2 α=0.50` | 720.3k | 48.9M | 965.3 KB (62.8%) | 683 KB | 27.3 KB (OK) | 463 ms (2.16 FPS) | 333 mJ | 61.0 dB |
| `MobileNetV2 α=0.75` | 1396.2k | 106.0M | 1720.2 KB (112.0%) | 1190 KB | 32.9 KB (OK) | 973 ms (1.03 FPS) | 700 mJ | 54.9 dB |

- **Modelo Selecionado:** `MobileNetV2 α=0.35` (`model_mbnet_a035_int8.tflite`)
- **Header Gerado:** `model_cane_disease.h` (`623.89 KB`)
- **Input Quantization:** `scale=0.00784314`, `zero_point=0`
- **Output Quantization:** `scale=0.00390625`, `zero_point=-128`
