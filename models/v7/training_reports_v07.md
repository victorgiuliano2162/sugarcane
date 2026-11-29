# Relatório Consolidado de Treinamento — Notebook v07 (`training_reports_v07.md`)

**Data de Geração:** 2026-11-28 20:23:42  
**Framework:** TensorFlow `2.21.0` (Legacy Keras + `tfmot`) | **GPU Ativa:** `True` | **Seed:** `42`  
**Entrada:** `160x160x3` (`bilinear`) | **Batch Size:** `32` | **Classes:** `11`  
**Dataset de Origem:** `/content/drive/MyDrive/tcc/datasets/Sugarcane leaf image dataset`

---

## 1. Distribuição e Pesos de Classe ($\sqrt{p}$)

| Classe | Treino Est. (80%) | Val (20%) | Peso Aplicado |
| :--- | :---: | :---: | :---: |
| **Banded Chlorosis** | 376 | 76 | `1.14` |
| **Brown Spot** | 1377 | 337 | `0.60` |
| **BrownRust** | 251 | 53 | `1.40` |
| **Dried Leaves** | 274 | 76 | `1.34` |
| **Grassy shoot** | 276 | 80 | `1.33` |
| **Healthy Leaves** | 344 | 100 | `1.19` |
| **Pokkah Boeng** | 237 | 50 | `1.44` |
| **Sett Rot** | 521 | 127 | `0.97` |
| **Viral Disease** | 530 | 140 | `0.96` |
| **Yellow Leaf** | 955 | 247 | `0.72` |
| **smut** | 252 | 63 | `1.39` |

---

## 2. Comparativo Global: CNN Customizada vs. MobileNetV2 ($\alpha=0.35$)

| Arquitetura | Épocas (F1 / F2 / QAT) | Acc F32 | F1-Macro F32 | Acc Int8 (QAT) | F1-Macro Int8 | $\Delta$ (Int8 - F32) | Tamanho `.tflite` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CNN Customizada (4 Blocos)** | `43 / - / 14` | 85.47% | 81.58% | **80.95%** | 74.13% | `-4.52%` | `1205.92 KB` |
| **MobileNetV2 ($\alpha=0.35$)** | `15 / 50 / 15` | 89.03% | 85.09% | **88.88%** | 84.49% | `-0.15%` | `624.29 KB` |

---

## 3. Desempenho por Classe (Recall % Float32 vs. Int8 QAT)

| Classe | Val | CNN F32 | CNN Int8 | $\Delta_{\text{CNN}}$ | MbNet F32 | MbNet Int8 | $\Delta_{\text{MbNet}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Banded Chlorosis** | 76 | 75.0% | 90.8% | +15.8% | 78.9% | 81.6% | +2.6% |
| **Brown Spot** | 337 | 89.6% | 88.7% | -0.9% | 92.9% | 92.9% | +0.0% |
| **BrownRust** | 53 | 94.3% | 73.6% | -20.8% | 79.2% | 79.2% | +0.0% |
| **Dried Leaves** | 76 | 94.7% | 92.1% | -2.6% | 94.7% | 93.4% | -1.3% |
| **Grassy shoot** | 80 | 67.5% | 46.2% | -21.2% | 98.8% | 97.5% | -1.2% |
| **Healthy Leaves** | 100 | 98.0% | 97.0% | -1.0% | 100.0% | 99.0% | -1.0% |
| **Pokkah Boeng** | 50 | 82.0% | 26.0% | -56.0% | 78.0% | 66.0% | -12.0% |
| **Sett Rot** | 127 | 100.0% | 96.9% | -3.1% | 100.0% | 100.0% | +0.0% |
| **Viral Disease** | 140 | 77.1% | 60.7% | -16.4% | 82.9% | 83.6% | +0.7% |
| **Yellow Leaf** | 247 | 85.4% | 92.7% | +7.3% | 88.3% | 90.3% | +2.0% |
| **smut** | 63 | 52.4% | 49.2% | -3.2% | 55.6% | 54.0% | -1.6% |

---

## 4. Exportação C/C++ para o ESP32-S3

- **Modelo Selecionado:** `model_mbnet_int8.tflite` (`624.29 KB`)
- **Header Gerado:** `model_cane_disease.h`
- **Input Quantization:** `scale=0.00784314`, `zero_point=0`
- **Output Quantization:** `scale=0.00390625`, `zero_point=-128`
