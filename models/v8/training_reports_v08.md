# Relatório Consolidado de Treinamento — Notebook v08 (`training_reports_v08.md`)

**Data de Geração:** 2026-11-28 19:32:01  
**Framework:** TensorFlow `2.21.0` (Legacy Keras + `tfmot`) | **GPU Ativa:** `True` | **Seed:** `42`  
**Entrada:** `160x160x3` (`interpolation='area'`) | **Batch Size:** `32` | **Classes:** `11`  
**Dataset de Origem:** `/content/drive/MyDrive/tcc/datasets/Sugarcane leaf image dataset`

---

## 1. Curadoria MD5 e Balanceamento de Classes

- **Total de Amostras de Treino (Limpas):** `4313`
- **Total de Amostras de Validação (Limpas):** `1076`

| Classe | Treino Limpo | Val Limpo | Peso Aplicado ($p^{0.75}$) |
| :--- | :---: | :---: | :---: |
| **Banded Chlorosis** | 250 | 63 | `1.40` |
| **Brown Spot** | 1129 | 282 | `0.45` |
| **BrownRust** | 166 | 41 | `1.91` |
| **Dried Leaves** | 200 | 50 | `1.66` |
| **Grassy shoot** | 277 | 69 | `1.30` |
| **Healthy Leaves** | 334 | 83 | `1.13` |
| **Pokkah Boeng** | 150 | 37 | `2.06` |
| **Sett Rot** | 522 | 130 | `0.81` |
| **Viral Disease** | 436 | 109 | `0.92` |
| **Yellow Leaf** | 708 | 177 | `0.64` |
| **smut** | 141 | 35 | `2.15` |

---

## 2. Comparativo Global: CNN Customizada vs. MobileNetV2 ($\alpha=0.35$)

| Arquitetura | Épocas (F1 / F2 / QAT) | Acc F32 | F1-Macro F32 | Acc Int8 (QAT) | F1-Macro Int8 | $\Delta$ (Int8 - F32) | Tamanho `.tflite` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CNN Customizada (4 Blocos)** | `67 / - / 15` | 94.80% | 94.58% | **90.80%** | 89.49% | `-4.00%` | `1205.95 KB` |
| **MobileNetV2 ($\alpha=0.35$)** | `15 / 50 / 12` | 98.33% | 97.74% | **85.13%** | 84.17% | `-13.20%` | `624.29 KB` |

---

## 3. Desempenho por Classe (Recall % Float32 vs. Int8 QAT)

| Classe | Val | CNN F32 | CNN Int8 | $\Delta_{\text{CNN}}$ | MbNet F32 | MbNet Int8 | $\Delta_{\text{MbNet}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Banded Chlorosis** | 63 | 100.0% | 100.0% | +0.0% | 96.8% | 90.5% | -6.3% |
| **Brown Spot** | 282 | 92.9% | 89.7% | -3.2% | 99.3% | 82.3% | -17.0% |
| **BrownRust** | 41 | 97.6% | 73.2% | -24.4% | 92.7% | 95.1% | +2.4% |
| **Dried Leaves** | 50 | 100.0% | 96.0% | -4.0% | 100.0% | 74.0% | -26.0% |
| **Grassy shoot** | 69 | 89.9% | 85.5% | -4.3% | 100.0% | 100.0% | +0.0% |
| **Healthy Leaves** | 83 | 95.2% | 90.4% | -4.8% | 100.0% | 96.4% | -3.6% |
| **Pokkah Boeng** | 37 | 94.6% | 67.6% | -27.0% | 100.0% | 83.8% | -16.2% |
| **Sett Rot** | 130 | 98.5% | 96.9% | -1.5% | 100.0% | 95.4% | -4.6% |
| **Viral Disease** | 109 | 97.2% | 97.2% | +0.0% | 95.4% | 86.2% | -9.2% |
| **Yellow Leaf** | 177 | 92.1% | 94.4% | +2.3% | 97.2% | 71.2% | -26.0% |
| **smut** | 35 | 91.4% | 71.4% | -20.0% | 97.1% | 77.1% | -20.0% |

---

## 4. Exportação C/C++ para o ESP32-S3

- **Modelo Selecionado:** `model_cnn_int8.tflite` (`1205.95 KB`)
- **Header Gerado:** `model_cane_disease.h`
- **Input Quantization:** `scale=0.00784314`, `zero_point=0`
- **Output Quantization:** `scale=0.00390625`, `zero_point=-128`
