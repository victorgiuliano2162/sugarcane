# Protocolo Científico de Mesclagem, Curadoria Anti-Leakage e Referências — Geração `v13` (`D1 + D2-B1`, 6 classes)

**Data:** `2026-12-24`  
**Objetivo:** Superar o colapso *lab-to-field* observado na `v11` (`TFLite Micro`, `D2-B1 = 21,00%`) e na `v12` (`ESP-DL Full_INT16`, `D2-B1 = 8,00%–11,25%`), mantendo a taxonomia de **6 classes**, os runtimes `ESP-DL Full_INT16` validados em silício (`01_a035_r160` e `02_a035_r192`) e rigor estatístico livre de *data leakage*.

---

## 1. Descarte de `D3` e Diagnóstico das Fontes

Na auditoria cruzada `F0` ([`10_AUDITORIA_CRUZADA_DATASETS_F0_D1_D2_D3.md`](10_AUDITORIA_CRUZADA_DATASETS_F0_D1_D2_D3.md), `29.195` imagens), comprovou-se que:

- **`D3` (`/home/victor/Documents/sugar-cane/archive`, `2.521` imgs) ⊂ `D1`:** `100%` de sobreposição em `dHash D4 ≤ 4` (`99,33%` em `d = 0`, `99,80%` mesma classe). `D1` foi gerado por *augmentation* offline sobre `D3`. Portanto, **`D3` é descartado do pool de treino e de avaliação externa** — incluí-lo não adiciona diversidade visual e infla artificialmente a acurácia por vazamento (Kapoor & Narayanan, 2023).
- **`D1` (`Sugarcane_leafs`, `19.926` imgs):** base principal com 6 classes (enquadramento macro de folha única).
- **`D2` (`Sugarcane leaf image dataset`, `6.748` imgs):** fonte independente com fotos de campo e bancada (`0,52%` em `d = 0` com `D1`), contendo 4 classes compatíveis com `D1` (`D2-B1`) e 7 subpastas sem equivalente em `D1` (`D2-B2/B3`).

---

## 2. Mapeamento Taxonômico Exato (`D1 × D2`)

| Classe alvo (`v13`, 6 classes) | Pasta em `D1` | Pasta em `D2` | Qtd. bruta `D2` | Papel na `v13` |
| :--- | :--- | :--- | ---: | :--- |
| `BacterialBlights` | `BacterialBlights` | *(sem equivalente)* | `0` | Somente `D1` ⚠️ |
| `RedRot` | `RedRot` | *(sem equivalente)* | `0` | Somente `D1` ⚠️ |
| `Healthy` | `Healthy` | `Healthy Leaves` | `430` | Mesclado (`D1 + D2-B1`) |
| `Rust` | `Rust` | `Diseases/BrownRust` | `314` | Mesclado (`D1 + D2-B1`) |
| `Mosaic` | `Mosaic` | `Diseases/Viral Disease` | `663` | Mesclado (`D1 + D2-B1`) |
| `Yellow` | `Yellow` | `Diseases/Yellow Leaf` | `1.194` | Mesclado (`D1 + D2-B1`) |
| **Subtotal `D2-B1`** | — | — | **`2.601`** | **Incorporado ao pool `train/val/test`** |
| *(OOD / fora das 6 classes)* | — | `Diseases/Banded Chlorosis` | `471` | 100% isolado em `ood_test` |
| *(OOD / fora das 6 classes)* | — | `Diseases/Brown Spot` | `1.722` | 100% isolado em `ood_test` |
| *(OOD / fora das 6 classes)* | — | `Diseases/Grassy shoot` | `346` | 100% isolado em `ood_test` |
| *(OOD / fora das 6 classes)* | — | `Diseases/Pokkah Boeng` | `297` | 100% isolado em `ood_test` |
| *(OOD / fora das 6 classes)* | — | `Diseases/Sett Rot` | `652` | 100% isolado em `ood_test` |
| *(OOD / fora das 6 classes)* | — | `Diseases/smut` | `316` | 100% isolado em `ood_test` |
| *(OOD / fora das 6 classes)* | — | `Dried Leaves` | `343` | 100% isolado em `ood_test` |
| **Subtotal `D2-B2/B3` (OOD)** | — | — | **`4.147`** | **Nunca visto no treino** |
| **Total `D2`** | — | — | **`6.748`** | — |

> **⚠️ Alerta de viés de domínio (*Shortcut Learning*):** `BacterialBlights` e `RedRot` **não possuem correspondência em `D2-B1`**. Sem mitigação, a rede pode aprender o atalho espúrio *"fundo de campo/bancada de `D2` ⇒ nunca é `BacterialBlights` nem `RedRot`"* (Geirhos et al., 2020; Torralba & Efros, 2011). Esse risco é explicitamente mitigado na Etapa C e auditado na Etapa D.

---

## 3. Protocolo em 4 Etapas (`scripts/prepare_dataset_v13.py`)

### Etapa A — Deduplicação Exata e Perceptual **antes** do Split
1. **Camada 1 (`MD5` exato):** elimina cópias bit-a-bit intra e inter-dataset (com prioridade determinística pela ordem alfabética `(origem, classe, caminho)`).
2. **Camada 2 (`dHash` 64-bit, Hamming `≤ 2`, `max_cluster_size = 25`):** calcula o *difference hash* `8×8` em escala de cinza (após `exif_transpose`), utiliza *multi-index hashing* em 5 bandas (`13+13+13+13+12 = 64` bits) e agrupa quase-duplicatas em componentes conexos via *Union-Find* com teto de tamanho `25` (evitando *transitive chaining* espúrio observado em `H ≤ 4`, consistente com o parâmetro da `v12`).
3. **Verificação cruzada OOD:** qualquer imagem de `D2-B2/B3` com `MD5` idêntico ou `dHash ≤ 2` em relação a `D1 + D2-B1` é reportada e excluída do `ood_test` para garantir independência estrita.

### Etapa B — Split Estratificado por `(classe, origem)` Respeitando Clusters (`80/10/10`, `SEED=42`)
- **Unidade indivisível de particionamento = cluster `dHash`:** todos os membros de um mesmo cluster caem obrigatoriamente no mesmo split (`train`, `val` ou `test`).
- **Estratificação conjunta `(classe, origem)`:** cada par `(classe, D1)` e `(classe, D2)` é dividido em `80% train / 10% val / 10% test` (quando o cluster abrange ambas as origens, a estratificação segue a origem minoritária ou majoritária de forma determinística).
- **Augmentação exclusivamente após o split**, aplicada somente durante o carregamento de `train`.

### Etapa C — Treinamento Balanceado e *Domain Randomization* (`PyTorch`)
- **`WeightedRandomSampler` por `(classe, origem)`:** evita que `D1` (`~19k` imgs) domine `D2-B1` (`~2,6k` imgs) e equilibra simultaneamente a frequência das 6 classes.
- **Augmentação forte de aparência (somente em `train`):** `RandomResizedCrop`, `RandomHorizontalFlip`, `RandomVerticalFlip`, `RandomRotation`, `ColorJitter` (brilho, contraste, saturação, matiz) e `GaussianBlur` ocasional, forçando invariância a fundo, iluminação e escala.
- **Quantização `ESP-DL Full_INT16`:** calibrada (`calib_algorithm="kl"`) com amostra estratificada de `train` contendo **`D1` e `D2-B1`**.

### Etapa D — Avaliação Desagregada e Detecção OOD
Cada modelo `v13` (`01_a035_r160` e `02_a035_r192`) é avaliado separadamente em:
- **`D1_test`** (*in-domain* macro): Top-1, F1-Macro, pior classe, ECE.
- **`D2_B1_test`** (campo/bancada independente, nunca visto): Top-1, F1-Macro, recall por classe, ECE.
- **`Combined_test`** (`D1_test + D2_B1_test`): desempenho agregado.
- **`OOD` (`D2-B2/B3`):** `AUROC` e `FPR@95%TPR` por **entropia de Shannon** e **MSP** (`1 - max(p)`) seguindo Hendrycks & Gimpel (2017), além do **ECE** seguindo Guo et al. (2017).

---

## 4. Referências Científicas Verificadas

### 4.1 *Domain Shift* e Generalização *Lab-to-Field* em Fitopatologia
1. **Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016).** *Using Deep Learning for Image-Based Plant Disease Detection.* **Frontiers in Plant Science**, 7, 1419. DOI: [10.3389/fpls.2016.01419](https://doi.org/10.3389/fpls.2016.01419) — Demonstrou queda drástica (~99% → ~31%) de modelos treinados em imagens controladas (*PlantVillage*) quando testados em fotos de campo de outra origem.
2. **Barbedo, J. G. A. (2018).** *Factors influencing the use of deep learning for plant disease recognition.* **Biosystems Engineering**, 172, 84–91. DOI: [10.1016/j.biosystemseng.2018.05.013](https://doi.org/10.1016/j.biosystemseng.2018.05.013) — Identifica diversidade limitada de captura, fundo complexo, iluminação e similaridade entre sintomas como os principais gargalos para uso em campo.
3. **Ferentinos, K. P. (2018).** *Deep learning models for plant disease detection and diagnosis.* **Computers and Electronics in Agriculture**, 145, 311–318. DOI: [10.1016/j.compag.2018.01.009](https://doi.org/10.1016/j.compag.2018.01.009) — Quantifica a degradação laboratório → campo e comprova melhora substancial ao incorporar imagens reais de campo ao treinamento.
4. **Singh, D., Jain, N., Jain, P., Kayal, P., Kumawat, S., & Batra, N. (2020).** *PlantDoc: A Dataset for Visual Plant Disease Detection.* **ACM IKDD CoDS & COMAD**, pp. 249–253. DOI: [10.1145/3371158.3371196](https://doi.org/10.1145/3371158.3371196) — Demonstra que incluir imagens *in-the-wild* reduz viés de fundo e aumenta a robustez real.

### 4.2 Datasets de Doenças em Cana-de-Açúcar
5. **Thite, S., Suryawanshi, Y., Patil, K., & Chumchu, P. (2024).** *Sugarcane leaf dataset: A dataset for disease detection and classification for machine learning applications.* **Data in Brief**, 53, 110268. DOI: [10.1016/j.dib.2024.110268](https://doi.org/10.1016/j.dib.2024.110268) — Referência para datasets públicos de folhas de cana-de-açúcar sob múltiplas condições de campo e doenças adicionais.

### 4.3 *Data Leakage*, Deduplicação e Reprodutibilidade
6. **Kapoor, S., & Narayanan, A. (2023).** *Leakage and the reproducibility crisis in machine-learning-based science.* **Patterns**, 4(9), 100804. DOI: [10.1016/j.patter.2023.100804](https://doi.org/10.1016/j.patter.2023.100804) — Taxonomia formal de *data leakage* (duplicatas/quase-duplicatas entre treino e teste, pré-processamento e *augmentation* antes do split), embasando o descarte de `D3` e a clusterização `MD5 + dHash` pré-split.

### 4.4 Viés de Dataset e *Shortcut Learning*
7. **Torralba, A., & Efros, A. A. (2011).** *Unbiased Look at Dataset Bias.* **IEEE CVPR 2011**, pp. 1521–1528. DOI: [10.1109/CVPR.2011.5995347](https://doi.org/10.1109/CVPR.2011.5995347) — Demonstra o viés inerente a cada fonte de dados e fundamenta a avaliação *cross-dataset* desagregada.
8. **Geirhos, R., Jacobsen, J.-H., Michaelis, C., Zemel, R., Brendel, W., Bethge, M., & Wichmann, F. A. (2020).** *Shortcut learning in deep neural networks.* **Nature Machine Intelligence**, 2(11), 665–673. DOI: [10.1038/s42256-020-00257-z](https://doi.org/10.1038/s42256-020-00257-z) — Fundamenta os cuidados com atalhos espúrios de fundo/domínio (`BacterialBlights`/`RedRot` presentes apenas em `D1`).

### 4.5 Detecção OOD e Calibração de Incerteza
9. **Hendrycks, D., & Gimpel, K. (2017).** *A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks.* **ICLR 2017**. DOI: [10.48550/arXiv.1610.02136](https://doi.org/10.48550/arXiv.1610.02136) — Protocolo padrão de avaliação OOD (`AUROC`, `FPR@95%TPR`, `MSP`) aplicado a `D2-B2/B3`.
10. **Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017).** *On Calibration of Modern Neural Networks.* **ICML 2017** (PMLR, Vol. 70, pp. 1321–1330). DOI: [10.48550/arXiv.1706.04599](https://doi.org/10.48550/arXiv.1706.04599) — Fundamenta o uso de `ECE` (*Expected Calibration Error*) na validação da confiança predita.

---

## 5. Bloco BibTeX (Pronto para o TCC)

```bibtex
@article{mohanty2016plantvillage,
  author  = {Mohanty, Sharada P. and Hughes, David P. and Salath{\'e}, Marcel},
  title   = {Using Deep Learning for Image-Based Plant Disease Detection},
  journal = {Frontiers in Plant Science},
  volume  = {7},
  pages   = {1419},
  year    = {2016},
  doi     = {10.3389/fpls.2016.01419}
}

@article{barbedo2018factors,
  author  = {Barbedo, Jayme Garcia Arnal},
  title   = {Factors influencing the use of deep learning for plant disease recognition},
  journal = {Biosystems Engineering},
  volume  = {172},
  pages   = {84--91},
  year    = {2018},
  doi     = {10.1016/j.biosystemseng.2018.05.013}
}

@article{ferentinos2018deep,
  author  = {Ferentinos, Konstantinos P.},
  title   = {Deep learning models for plant disease detection and diagnosis},
  journal = {Computers and Electronics in Agriculture},
  volume  = {145},
  pages   = {311--318},
  year    = {2018},
  doi     = {10.1016/j.compag.2018.01.009}
}

@inproceedings{singh2020plantdoc,
  author    = {Singh, Davinder and Jain, Naman and Jain, Pranjali and Kayal, Pratik and Kumawat, Sudhakar and Batra, Nipun},
  title     = {{PlantDoc}: A Dataset for Visual Plant Disease Detection},
  booktitle = {Proceedings of the 7th ACM IKDD CoDS and 25th COMAD},
  pages     = {249--253},
  year      = {2020},
  doi       = {10.1145/3371158.3371196}
}

@article{thite2024sugarcane,
  author  = {Thite, Sandip and Suryawanshi, Yogesh and Patil, Kailas and Chumchu, Prawit},
  title   = {Sugarcane leaf dataset: A dataset for disease detection and classification for machine learning applications},
  journal = {Data in Brief},
  volume  = {53},
  pages   = {110268},
  year    = {2024},
  doi     = {10.1016/j.dib.2024.110268}
}

@article{kapoor2023leakage,
  author  = {Kapoor, Sayash and Narayanan, Arvind},
  title   = {Leakage and the reproducibility crisis in machine-learning-based science},
  journal = {Patterns},
  volume  = {4},
  number  = {9},
  pages   = {100804},
  year    = {2023},
  doi     = {10.1016/j.patter.2023.100804}
}

@inproceedings{torralba2011unbiased,
  author    = {Torralba, Antonio and Efros, Alexei A.},
  title     = {Unbiased Look at Dataset Bias},
  booktitle = {IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {1521--1528},
  year      = {2011},
  doi       = {10.1109/CVPR.2011.5995347}
}

@article{geirhos2020shortcut,
  author  = {Geirhos, Robert and Jacobsen, J{\"o}rn-Henrik and Michaelis, Claudio and Zemel, Richard and Brendel, Wieland and Bethge, Matthias and Wichmann, Felix A.},
  title   = {Shortcut learning in deep neural networks},
  journal = {Nature Machine Intelligence},
  volume  = {2},
  number  = {11},
  pages   = {665--673},
  year    = {2020},
  doi     = {10.1038/s42256-020-00257-z}
}

@inproceedings{hendrycks2017baseline,
  author    = {Hendrycks, Dan and Gimpel, Kevin},
  title     = {A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2017},
  doi       = {10.48550/arXiv.1610.02136}
}

@inproceedings{guo2017calibration,
  author    = {Guo, Chuan and Pleiss, Geoff and Sun, Yu and Weinberger, Kilian Q.},
  title     = {On Calibration of Modern Neural Networks},
  booktitle = {Proceedings of the 34th International Conference on Machine Learning (ICML)},
  volume    = {70},
  pages     = {1321--1330},
  year      = {2017},
  doi       = {10.48550/arXiv.1706.04599}
}
```
