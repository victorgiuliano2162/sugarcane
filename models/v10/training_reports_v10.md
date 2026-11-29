# Relatório Consolidado de Treinamento — Notebook v10 (`training_reports_v10.md`)

**Data de Geração:** 2026-11-28 00:23:37  
**Framework:** TensorFlow `2.21.0` (Legacy Keras 2 + `tfmot`) | **GPU Ativa:** `True` | **Seed:** `42`  
**Modo de Experimento:** `compound_adaptativo` | **Batch Size:** `32` | **Classes:** `11`  
**Dataset de Origem:** `/content/drive/MyDrive/tcc/datasets/Sugarcane leaf image dataset`

---

## 1. Resumo da Auditoria MD5 e Split Estratificado (80/20)

- **Arquivos Brutos Auditados:** `6748`
- **Hashes MD5 Únicos:** `5695`
- **Pares com Colisão Cruzada Removidos:** `306`
- **Amostras Limpas Totais:** `5389` (`4313` treino / `1076` validação)

---

## 2. Estratégia Multi-Resolução, Regularização e Tempo de Treinamento (4 Estágios)

| Recorte ($\alpha$) | Resolução / Grid | SpatialDrop / Drop / L2 | Freeze (F2A $\rightarrow$ F2B) | Fases (F1 / F2A / F2B / QAT) | Tempo Total |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0.35` | `192x192` (`6x6`) | `0.05` / `0.3` / `1e-05` | `0%` $\rightarrow$ `0%` | 15 / 40 / 6 / 13 ép. (1.4+4.4+0.8+5.2m) | **11.9 min** |
| `0.50` | `192x192` (`6x6`) | `0.12` / `0.4` / `5e-05` | `30%` $\rightarrow$ `10%` | 15 / 40 / 10 / 12 ép. (2.0+5.4+1.4+5.6m) | **14.5 min** |
| `0.75` | `224x224` (`7x7`) | `0.2` / `0.5` / `0.00015` | `50%` $\rightarrow$ `25%` | 13 / 35 / 12 / 11 ép. (2.5+6.5+2.1+7.5m) | **18.7 min** |

---

## 3. Resultados Globais: Float32 vs. TFLite Int8 (QAT)

| Recorte | Top-1 F32 | Top-1 Int8 | $\Delta$ (Int8 - F32) | Top-2 Int8 | F1-Macro Int8 | Precisão / Recall Macro | Kappa ($\kappa$) | MCC | Conf. Acertos / Erros | ECE Int8 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MobileNetV2 $\alpha=0.35$ (`192x192`)** | 98.88% | **90.99%** | `-7.90%` | 97.30% | 89.83% | 89.56% / 91.49% | 89.59% | 89.68% | 86.0% / 56.7% | 7.64% |
| **MobileNetV2 $\alpha=0.50$ (`192x192`)** | 97.68% | **85.13%** | `-12.55%` | 95.72% | 86.71% | 84.77% / 91.32% | 83.06% | 83.48% | 84.6% / 56.2% | 5.58% |
| **MobileNetV2 $\alpha=0.75$ (`224x224`)** | 97.68% | **90.15%** | `-7.53%` | 97.58% | 90.68% | 88.56% / 94.23% | 88.69% | 88.90% | 82.9% / 57.1% | 9.94% |

---

## 4. Recall (%) por Patologia / Classe (Float32 vs. Int8 QAT)

| Classe / Patologia | Val | $\alpha=0.35$ F32 | $\alpha=0.35$ Int8 | $\Delta_{0.35}$ | $\alpha=0.50$ F32 | $\alpha=0.50$ Int8 | $\Delta_{0.50}$ | $\alpha=0.75$ F32 | $\alpha=0.75$ Int8 | $\Delta_{0.75}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Banded Chlorosis** | 63 | 100.0% | 87.3% | -12.7% | 96.8% | 93.7% | -3.2% | 100.0% | 98.4% | -1.6% |
| **Brown Spot** | 282 | 99.3% | 89.4% | -9.9% | 96.8% | 68.8% | -28.0% | 98.9% | 81.9% | -17.0% |
| **BrownRust** | 41 | 95.1% | 95.1% | +0.0% | 95.1% | 95.1% | +0.0% | 97.6% | 95.1% | -2.4% |
| **Dried Leaves** | 50 | 100.0% | 86.0% | -14.0% | 100.0% | 100.0% | +0.0% | 96.0% | 94.0% | -2.0% |
| **Grassy shoot** | 69 | 100.0% | 100.0% | +0.0% | 100.0% | 100.0% | +0.0% | 100.0% | 98.6% | -1.4% |
| **Healthy Leaves** | 83 | 100.0% | 97.6% | -2.4% | 98.8% | 97.6% | -1.2% | 100.0% | 98.8% | -1.2% |
| **Pokkah Boeng** | 37 | 100.0% | 83.8% | -16.2% | 100.0% | 94.6% | -5.4% | 100.0% | 100.0% | +0.0% |
| **Sett Rot** | 130 | 100.0% | 97.7% | -2.3% | 100.0% | 96.9% | -3.1% | 100.0% | 100.0% | +0.0% |
| **Viral Disease** | 109 | 96.3% | 89.9% | -6.4% | 97.2% | 93.6% | -3.7% | 91.7% | 96.3% | +4.6% |
| **Yellow Leaf** | 177 | 98.3% | 85.3% | -13.0% | 96.6% | 72.9% | -23.7% | 94.9% | 76.3% | -18.6% |
| **smut** | 35 | 97.1% | 94.3% | -2.9% | 94.3% | 91.4% | -2.9% | 97.1% | 97.1% | +0.0% |

---

## 5. Matriz de Co-Design Hardware/Software no ESP32-S3 N8R16

| Modelo (Int8 QAT) | Resolução | Params | MMACs | Flash `.tflite` | Arena PSRAM Est. | Scratch SRAM `esp-nn` | Latência ESP32-S3 Est. | Energia | NetScore ($\Omega$) | Ops C++ OK? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `MobileNetV2 α=0.35` | `192x192` | 424.3k | 42.6M | 625.9 KB (40.7%) | 854 KB | 23.9 KB (OK) | 379 ms (2.64 FPS) | 273 mJ | 65.8 dB | Sim |
| `MobileNetV2 α=0.50` | `192x192` | 720.3k | 70.4M | 967.3 KB (63.0%) | 951 KB | 27.3 KB (OK) | 621 ms (1.61 FPS) | 447 mJ | 60.2 dB | Sim |
| `MobileNetV2 α=0.75` | `224x224` | 1396.2k | 207.8M | 1722.2 KB (112.1%) | 2259 KB | 32.9 KB (OK) | 1740 ms (0.57 FPS) | 1253 mJ | 53.6 dB | Sim |

---

## 6. Decisão Pareto e Metadados do Header C/C++ Exportado

- **Modelo Selecionado:** `MobileNetV2 α=0.35` (`model_mbnet_a035_r192_int8.tflite`)
- **Header Gerado:** `model_cane_disease.h` (`625.89 KB` | `MODEL_INPUT_WIDTH=192`, `MODEL_INPUT_HEIGHT=192`)
- **Arena PSRAM Recomendada:** `896 KB`
- **Input Quantization:** `scale=0.00784314`, `zero_point=0`
- **Output Quantization:** `scale=0.00390625`, `zero_point=-128`
