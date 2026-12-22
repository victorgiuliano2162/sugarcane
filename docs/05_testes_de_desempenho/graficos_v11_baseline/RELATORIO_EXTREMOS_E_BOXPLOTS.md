# Análise por Classe (Boxplots) e Melhores/Piores Casos — `v11_01_a035_r192_P1` (D1)

Relatório gerado automaticamente por `scripts/plot_class_distributions_and_extremes.py` (protocolo **M3.4 / M12**).

## 1. Estatísticas Robustas por Classe (além da Média)

| Classe | N | Recall | Erros (`conf ≥ 0,80`) | `Min (P0)` | `P5` | `Q1` | `Mediana` | `Média` | `P95` | `Max` | `IQR` | `Decode P50 / Max` |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `BacterialBlights` | 60 | **90.00%** | 6 (0) | 0.1094 | 0.2732 | 0.8291 | **0.9628** | 0.8440 | 0.9961 | 0.9961 | 0.1592 | 72 / 91 ms |
| `Healthy` | 60 | **95.00%** | 3 (0) | 0.1133 | 0.7104 | 0.9580 | **0.9864** | 0.9294 | 0.9961 | 0.9961 | 0.0381 | 156 / 251 ms |
| `Mosaic` | 60 | **76.67%** | 14 (8) | 0.0078 | 0.0543 | 0.4297 | **0.8691** | 0.6919 | 0.9961 | 0.9961 | 0.5450 | 100 / 177 ms |
| `RedRot` | 60 | **91.67%** | 5 (0) | 0.1992 | 0.3238 | 0.7392 | **0.9550** | 0.8328 | 0.9961 | 0.9961 | 0.2530 | 156 / 388 ms |
| `Rust` | 60 | **91.67%** | 5 (0) | 0.2383 | 0.4521 | 0.9599 | **0.9961** | 0.9033 | 0.9961 | 0.9961 | 0.0362 | 96 / 339 ms |
| `Yellow` | 60 | **80.00%** | 12 (4) | 0.0078 | 0.0625 | 0.7627 | **0.9707** | 0.7829 | 0.9961 | 0.9961 | 0.2334 | 152 / 196 ms |

- **Melhor classe (D1):** `Healthy` (`Recall = 95.00%`, `P5 = 0.7104`)
- **Pior classe (D1):** `Mosaic` (`Recall = 76.67%`, `P5 = 0.0543`, `Erros conf≥0,80 = 8`)

## 2. Top-10 Piores Casos — Erros Mais Confiantes (`v11_01_a035_r192_P1`, D1)

| # | Classe Real | Predita | `p(y_true)` | Margem | Confiança | Entropia | Arquivo |
| :-: | :--- | :--- | :-: | :-: | :-: | :-: | :--- |
| 1 | `Yellow` | `Healthy` | 0.0156 | **-0.9571** | 0.9727 | 0.2309 | `zoomed_yellow (203).jpeg` |
| 2 | `Mosaic` | `Rust` | 0.0273 | **-0.9297** | 0.9570 | 0.2837 | `zoomed_mosaic (278).jpeg` |
| 3 | `Mosaic` | `Yellow` | 0.0078 | **-0.9102** | 0.9180 | 0.5724 | `rotated_mosaic (141).jpeg` |
| 4 | `Yellow` | `Rust` | 0.0625 | **-0.8711** | 0.9336 | 0.3738 | `zoomed_yellow (140).jpeg` |
| 5 | `Yellow` | `Rust` | 0.0625 | **-0.8594** | 0.9219 | 0.4518 | `rotated_yellow (364).jpeg` |
| 6 | `Mosaic` | `Healthy` | 0.0547 | **-0.8242** | 0.8789 | 0.6953 | `rotated_mosaic (170).jpeg` |
| 7 | `Mosaic` | `Healthy` | 0.0820 | **-0.8164** | 0.8984 | 0.5722 | `flipped_horiz_mosaic (106).jpeg` |
| 8 | `Yellow` | `Healthy` | 0.0977 | **-0.8007** | 0.8984 | 0.4629 | `zoomed_yellow (3).jpeg` |
| 9 | `Mosaic` | `Rust` | 0.0469 | **-0.7851** | 0.8320 | 0.9550 | `rotated_mosaic (437).jpeg` |
| 10 | `Mosaic` | `Healthy` | 0.1094 | **-0.7773** | 0.8867 | 0.5343 | `cropped_mosaic (451).jpeg` |

## 3. Top-10 Piores Picos de Latência On-Chip (`v11_01_a035_r192_P1`, D1)

| # | Classe | `Decode (ms)` | `Inferência (ms)` | `Total On-Chip (ms)` | Arquivo |
| :-: | :--- | :-: | :-: | :-: | :--- |
| 1 | `RedRot` | **388** | 405 | **793** | `flipped_vert_redrot (278).jpeg` |
| 2 | `RedRot` | **383** | 405 | **788** | `flipped_horiz_redrot (262).jpeg` |
| 3 | `RedRot` | **365** | 405 | **770** | `rotated_redrot (267).jpeg` |
| 4 | `RedRot` | **363** | 405 | **768** | `rotated_redrot (268).jpeg` |
| 5 | `Rust` | **339** | 405 | **744** | `rotated_rust (125).jpeg` |
| 6 | `Rust` | **329** | 405 | **734** | `flipped_horiz_rust (123).jpeg` |
| 7 | `RedRot` | **327** | 406 | **733** | `flipped_vert_redrot (279).jpeg` |
| 8 | `Rust` | **299** | 404 | **703** | `cropped_rust (154).jpeg` |
| 9 | `Healthy` | **251** | 406 | **657** | `cropped_healthy (183).jpeg` |
| 10 | `RedRot` | **252** | 405 | **657** | `flipped_vert_redrot (146).jpeg` |

## 4. Comparativo Multi-Modelo: Média Macro vs. Pior Classe (D1)

| Modelo | Média Macro Recall | Pior Classe (`Worst-Class`) | `P5` Global `p(y_true)` | Erros `conf ≥ 0,80` | Ciclo On-Chip `P50 / P95 / Max` |
| :--- | :-: | :-: | :-: | :-: | :-: |
| `v11_01_a035_r192_P1` | 87.50% | **`Mosaic` (76.67%)** | 0.1211 | 12 | 523 / 632 / 793 ms |
| `v11_02_a050_r192_P1` | 87.22% | **`Mosaic` (71.67%)** | 0.1016 | 14 | 644 / 752 / 914 ms |
| `v11_03_a075_r192_P1` | 86.67% | **`Mosaic` (68.33%)** | 0.1248 | 10 | 1074 / 1182 / 1344 ms |
| `v11_04_a035_r224_P1` | 90.28% | **`Yellow` (80.00%)** | 0.2144 | 5 | 720 / 812 / 950 ms |
| `v11_05_a050_r224_P1` | 89.44% | **`Yellow` (73.33%)** | 0.1719 | 8 | 885 / 977 / 1112 ms |
| `v11_06_a075_r224_P1` | 87.50% | **`Yellow` (75.00%)** | 0.1482 | 7 | 1472 / 1563 / 1697 ms |

## 5. Figuras Geradas

- `01_boxplots_prob_e_margem_v11_01_a035_r192_P1.png`
- `02_boxplots_entropia_e_regimes_v11_01_a035_r192_P1.png`
- `03_boxplots_latencia_por_classe_v11_01_a035_r192_P1.png`
- `04_melhores_e_piores_casos_v11_01_a035_r192_P1.png`
- `05_comparativo_modelos_pior_classe_e_boxplots_D1.png`
