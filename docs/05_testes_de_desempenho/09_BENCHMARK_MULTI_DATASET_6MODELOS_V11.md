# Relatório Consolidado e Unificado — Benchmark Multi-Dataset em Silício Real (`v11`, Perfil `P1`)

**Data da Bateria:** `2026-11-29 19:54:57`  
**Dispositivo Físico:** Espressif ESP32-S3 N16R8 (`192.168.1.94`) — Xtensa LX7 Dual-Core @ 240 MHz, 512 KB SRAM Interna, 8 MB Octal PSRAM @ 80 MHz DDR, 16 MB Flash (LittleFS `/storage` 10 MB)  
**Volume Avaliado:** `1.200` imagens/modelo × `6` modelos = **`7.200` inferências reais em silício**  
**Taxonomia `v11` (6 classes):** `BacterialBlights`, `Healthy`, `Mosaic`, `RedRot`, `Rust`, `Yellow`  
**Documentos Relacionados:** [Plano da Bateria P1](file:///home/victor/projects/sugarcane/docs/05_testes_de_desempenho/07_PLANO_BATERIA_MULTI_DATASET_6MODELOS_V11.md) · [Paridade PC ↔ Silício](file:///home/victor/projects/sugarcane/docs/05_testes_de_desempenho/08_PARIDADE_SILICIO_PC_VS_ESP32S3_V11.md) · [Avaliação Crítica v11](file:///home/victor/projects/sugarcane/docs/02_engenharia_de_dados_e_modelos/09_AVALIACAO_ESTRATEGIA_V11_E_OPORTUNIDADES_DE_MELHORIA.md) · [Script Executor](file:///home/victor/projects/sugarcane/model_inference_tests/run_evaluation_v11_multi_dataset.py)

> [!NOTE]
> Este documento unifica o resumo executivo da bateria multi-dataset e **preserva na íntegra** todo o conteúdo dos 6 relatórios individuais (`v11_report_01_a035_r192_P1` a `v11_report_06_a075_r224_P1`), organizando os resultados por dimensão analítica para facilitar comparação, leitura e apresentação.

---

## 1. Contexto Experimental

### 1.1. Configuração de Hardware e Firmware
* **Arquitetura Avaliada:** Grade fatorial `3 × 2` da **MobileNetV2 Int8 (QAT)** variando multiplicador de largura $\alpha \in \{0{,}35,\; 0{,}50,\; 0{,}75\}$ e resolução de entrada $R \in \{192\times192,\; 224\times224\}$.
* **Execução On-Chip:** TensorFlow Lite Micro com kernels Assembly PIE 128-bit (`esp-nn`), paralelismo *Dual-Core Fork-Join*, pré-alocação de *scratch buffers* em SRAM interna (`52 KB` Core 1 + `50 KB` Core 0 worker) e *Tensor Arena* em PSRAM (`2.432 KB` reservados).
* **Troca Dinâmica (*Hot-Swap*):** Todos os 6 binários `.tflite` foram carregados em `/storage/v11/` e alternados via comando WebSocket `select_model`, garantindo condições térmicas e de rede idênticas entre modelos.

### 1.2. Composição dos Datasets no Perfil `P1` (`1.200` imagens/modelo)

| Bloco | Origem / Dataset | Amostras (`P1`) | Papel Analítico na Bateria |
| :--- | :--- | :---: | :--- |
| **`D1` (Teste Cego)** | `Sugarcane Plant Diseases Dataset` (6 classes, *hold-out* `SEED=42`, sem vazamento de grupo) | `360` (`60`/classe) | **Desempenho real em domínio nativo** (Top-1, F1-Macro, calibração ECE). |
| **`D2-B1` (*Cross-Domain*)** | `Sugarcane leaf image dataset` — 4 classes equivalentes (`Healthy Leaves`, `BrownRust`, `Viral Disease`, `Yellow Leaf`) | `400` (`100`/classe) | **Generalização sob mudança de domínio** (câmeras, iluminação e autores independentes). |
| **`D2-B2` (Similaridade)** | `Sugarcane leaf image dataset` — 4 classes foliares sem equivalência exata (`Banded Chlorosis`, `Grassy shoot`, `Brown Spot`, `Pokkah Boeng`) | `120` (`30`/classe) | Análise de afinidade sintomatológica e entropia (registrado nos CSVs brutos). |
| **`D2-B3` (True OOD)** | `Sugarcane leaf image dataset` — 3 classes fora de domínio estrito (`Sett Rot`, `smut`, `Dried Leaves`) | `90` (`30`/classe) | **Rejeição de mundo aberto (OOD):** AUROC de separação e confiança média em amostras fora de domínio. |
| **`D3` (`Archive`)** | `sugar-cane/archive` — 5 classes idênticas sem recorte (`Healthy`, `Mosaic`, `RedRot`, `Rust`, `Yellow`) | `230` (`46`/classe) | **Invariância de enquadramento e escala** (imagem inteira vs. recortes de `D1`). |

---

## 2. Quadro Resumo Consolidado (Visão Executiva)

| # | Modelo `v11` | Res. | D1 Top-1 | D1 F1 | D1 ECE | D2-B1 Cross | D3 Archive | AUROC OOD | Inf. (ms) | Dec. (ms) | Arena | SRAM Mín | Temp Máx |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **01** | **MobileNetV2 α=0.35 @ 192×192** | `192` | 87.50% | 87.56% | 2.42% | **21.00%** | 93.91% | **67.85%** | **404.8 ± 1.0** | **139.5** | **642 KB** | 54.2 KB | 46.3°C |
| **02** | **MobileNetV2 α=0.50 @ 192×192** | `192` | 87.22% | 87.23% | 3.02% | 10.25% | 88.26% | 59.80% | 526.2 ± 1.0 | 139.6 | 659 KB | 54.2 KB | 46.3°C |
| **03** | **MobileNetV2 α=0.75 @ 192×192** | `192` | 86.67% | 86.65% | 2.44% | 11.00% | 91.74% | 63.64% | 955.9 ± 0.8 | 139.6 | 1231 KB | 54.2 KB | 46.3°C |
| **04** | **MobileNetV2 α=0.35 @ 224×224** | `224` | **90.28%** | **90.34%** | 2.30% | 16.50% | **94.35%** | 67.47% | 552.4 ± 2.7 | 243.5 | 838 KB | 54.2 KB | 46.3°C |
| **05** | **MobileNetV2 α=0.50 @ 224×224** | `224` | 89.44% | 89.63% | **2.26%** | 9.50% | 92.61% | 63.29% | 716.8 ± 0.9 | 243.5 | 867 KB | 54.2 KB | 46.3°C |
| **06** | **MobileNetV2 α=0.75 @ 224×224** | `224` | 87.50% | 87.48% | 3.74% | 14.00% | 92.17% | 67.67% | 1303.2 ± 1.0 | 243.5 | 1617 KB | 54.2 KB | 46.3°C |

---

## 3. Análise Coordenada por Dimensão

### 3.1. Qualidade Preditiva por Domínio (`D1`, `D2-B1`, `D3`)

| Modelo `v11` | D1 Top-1 | D1 F1-Macro | D2-B1 Top-1 (4cls) | D2-B1 F1-Macro | D3 Top-1 (5cls) | D3 F1-Macro |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| **01 · α=0.35 @ 192×192** | 87.50% | 87.56% | **21.00%** | **18.77%** | 93.91% | 93.90% |
| **02 · α=0.50 @ 192×192** | 87.22% | 87.23% | 10.25% | 13.36% | 88.26% | 88.55% |
| **03 · α=0.75 @ 192×192** | 86.67% | 86.65% | 11.00% | 9.85% | 91.74% | 91.75% |
| **04 · α=0.35 @ 224×224** | **90.28%** | **90.34%** | 16.50% | 16.50% | **94.35%** | **94.51%** |
| **05 · α=0.50 @ 224×224** | 89.44% | 89.63% | 9.50% | 12.78% | 92.61% | 92.81% |
| **06 · α=0.75 @ 224×224** | 87.50% | 87.48% | 14.00% | 14.23% | 92.17% | 92.13% |

* **Efeito da Resolução (`192` → `224`):** Elevar a resolução espacial trouxe ganho consistente em `D1` para todos os valores de $\alpha$ (`+2,78 pp` em $\alpha=0{,}35$, `+2,22 pp` em $\alpha=0{,}50$ e `+0,83 pp` em $\alpha=0{,}75$).
* **Efeito da Largura ($\alpha$):** Em ambas as resoluções, **`α=0.35` superou `α=0.50` e `α=0.75`** tanto no domínio nativo (`D1`) quanto em *cross-domain* (`D2-B1`) e no `Archive` (`D3`). Mais parâmetros não melhoraram a generalização e ainda ampliaram a perda de quantização Int8.
* **Comportamento em `D2-B1` vs. `D3`:** A queda severa em `D2-B1` (`9,50%–21,00%`) evidencia *domain shift* forte (iluminação/fundo/câmera distintos e possíveis divergências taxonômicas), enquanto `D3` (`88,26%–94,35%`) reflete a proximidade de origem com `D1` e boa invariância de enquadramento.

---

### 3.2. Calibração Probabilística e Robustez OOD (`D1` vs. `D2-B3`)

| Modelo `v11` | D1 ECE (%) ↓ | AUROC OOD (`D2-B3`) ↑ | Conf. Média em OOD (`D2-B3`) ↓ |
| :--- | :-: | :-: | :-: |
| **01 · α=0.35 @ 192×192** | 2.42% | **67.85%** | 63.72% |
| **02 · α=0.50 @ 192×192** | 3.02% | 59.80% | 68.73% |
| **03 · α=0.75 @ 192×192** | 2.44% | 63.64% | 65.00% |
| **04 · α=0.35 @ 224×224** | 2.30% | 67.47% | 67.16% |
| **05 · α=0.50 @ 224×224** | **2.26%** | 63.29% | 69.03% |
| **06 · α=0.75 @ 224×224** | 3.74% | 67.67% | **62.54%** |

* **Calibração em Domínio (`ECE`):** Todos os modelos compactos mantiveram `ECE` baixo em `D1` (`2,26%–3,02%`), com exceção de `α=0.75 @ 224` (`3,74%`).
* **Superconfiança em OOD:** Mesmo em amostras fora de domínio estrito (`D2-B3`: toletes, carvão, palha seca), todas as redes emitiram confiança média elevada (`62,54%–69,03%`), reforçando a necessidade de mecanismos dedicados de rejeição OOD/calibração para operação em campo aberto.

---

### 3.3. Desempenho de Silício, Memória e Estabilidade Térmica

| Modelo `v11` | Inferência (`± σ`) | Decodificação JPEG | Ciclo On-Chip (`Inf + Dec`) | Vazão Teórica (`FPS`) | Tensor Arena (PSRAM) | SRAM Mín. Livre | Worker SRAM Interna | Temp. Máx. |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **01 · α=0.35 @ 192×192** | **404.8 ± 1.0 ms** | **139.5 ms** | **544.3 ms** | **1.84 FPS** | **642 KB** | 54.2 KB | `True` ✅ | 46.3°C |
| **02 · α=0.50 @ 192×192** | 526.2 ± 1.0 ms | 139.6 ms | 665.8 ms | 1.50 FPS | 659 KB | 54.2 KB | `True` ✅ | 46.3°C |
| **03 · α=0.75 @ 192×192** | 955.9 ± 0.8 ms | 139.6 ms | 1095.5 ms | 0.91 FPS | 1231 KB | 54.2 KB | `True` ✅ | 46.3°C |
| **04 · α=0.35 @ 224×224** | 552.4 ± 2.7 ms | 243.5 ms | 795.9 ms | 1.26 FPS | 838 KB | 54.2 KB | `True` ✅ | 46.3°C |
| **05 · α=0.50 @ 224×224** | 716.8 ± 0.9 ms | 243.5 ms | 960.3 ms | 1.04 FPS | 867 KB | 54.2 KB | `True` ✅ | 46.3°C |
| **06 · α=0.75 @ 224×224** | 1303.2 ± 1.0 ms | 243.5 ms | 1546.7 ms | 0.65 FPS | 1617 KB | 54.2 KB | `True` ✅ | 46.3°C |

* **Determinismo Temporal:** O desvio-padrão da inferência ficou entre `0,8 ms` e `2,7 ms` em toda a bateria de `7.200` execuções, comprovando ausência de contenção crítica de barramento ou *throttling* térmico (teto estável em `46,3°C`).
* **100% em SRAM Interna:** Graças à pré-alocação de `52 KB + 50 KB`, **todas as 6 redes** executaram o *worker* do `esp-nn` integralmente em SRAM interna (`Worker SRAM Interna = True`), preservando margem constante de `54,2 KB` de SRAM interna livre mínima.
* **Custo de Decodificação por Resolução:** A passagem de `192×192` para `224×224` adicionou `+104,0 ms` fixos na etapa de decodificação JPEG + BoxAvg (`139,5 ms` → `243,5 ms`).

---

## 4. Fronteira de Pareto e Síntese para Decisão

```mermaid
xychart-beta
    title "Latência de Inferência (ms) por Modelo v11 no ESP32-S3"
    x-axis ["01 a035@192", "02 a050@192", "04 a035@224", "05 a050@224", "03 a075@192", "06 a075@224"]
    y-axis "Inferência Média (ms)" 0 --> 1400
    bar [404.8, 526.2, 552.4, 716.8, 955.9, 1303.2]
```

| Perfil Operacional | Modelo Recomendado | Justificativa Técnica |
| :--- | :--- | :--- |
| **Campeão de Tempo Real / Eficiência** | **`01` — MobileNetV2 α=0.35 @ 192×192** | Menor latência (`404,8 ms` inf / `544,3 ms` ciclo), menor Arena (`642 KB`), melhor *cross-domain* (`21,00%`) e melhor AUROC OOD (`67,85%`). |
| **Campeão de Acurácia em Domínio** | **`04` — MobileNetV2 α=0.35 @ 224×224** | Maior Top-1 (`90,28%`) e F1-Macro (`90,34%`) em `D1`, maior `D3` (`94,35%`), mantendo Arena compacta (`838 KB`) e inferência em `552,4 ms`. |
| **Modelos Dominados no Pareto** | **`02`, `03`, `05`, `06` (`α ∈ {0.50, 0.75}`)** | Aumentam latência em até `3,2×` e Arena em até `2,5×` sem superar as variantes `α=0.35` em acurácia ou robustez. |

---

## 5. Fichas Individuais Preservadas na Íntegra (`v11_report_01` a `v11_report_06`)

### 5.1. Benchmark Individual ESP32-S3 — MobileNetV2 α=0.35 @ 192×192 (`P1`)
* **Arquivo CSV:** [v11_01_a035_r192_P1.csv](file:///home/victor/projects/sugarcane/docs/05_testes_de_desempenho/dados/v11_01_a035_r192_P1.csv)
* **D1 (Teste Cego):** Top-1 `87.50%` | F1-Macro `87.56%` | ECE `2.42%`
* **D2-B1 (Cross-Domain 4cls):** Top-1 `21.00%` | F1-Macro `18.77%`
* **D3 (Archive 5cls):** Top-1 `93.91%` | F1-Macro `93.90%`
* **OOD (D2-B3):** AUROC `67.85%` | Conf. Média OOD `63.72%`
* **Latência & Memória:** Inf `404.8±1.0 ms` | Dec `139.5 ms` | Arena `642 KB` | SRAM Mín Livre `54.2 KB` | Worker SRAM Interna `True`

### 5.2. Benchmark Individual ESP32-S3 — MobileNetV2 α=0.50 @ 192×192 (`P1`)
* **Arquivo CSV:** [v11_02_a050_r192_P1.csv](file:///home/victor/projects/sugarcane/docs/05_testes_de_desempenho/dados/v11_02_a050_r192_P1.csv)
* **D1 (Teste Cego):** Top-1 `87.22%` | F1-Macro `87.23%` | ECE `3.02%`
* **D2-B1 (Cross-Domain 4cls):** Top-1 `10.25%` | F1-Macro `13.36%`
* **D3 (Archive 5cls):** Top-1 `88.26%` | F1-Macro `88.55%`
* **OOD (D2-B3):** AUROC `59.80%` | Conf. Média OOD `68.73%`
* **Latência & Memória:** Inf `526.2±1.0 ms` | Dec `139.6 ms` | Arena `659 KB` | SRAM Mín Livre `54.2 KB` | Worker SRAM Interna `True`

### 5.3. Benchmark Individual ESP32-S3 — MobileNetV2 α=0.75 @ 192×192 (`P1`)
* **Arquivo CSV:** [v11_03_a075_r192_P1.csv](file:///home/victor/projects/sugarcane/docs/05_testes_de_desempenho/dados/v11_03_a075_r192_P1.csv)
* **D1 (Teste Cego):** Top-1 `86.67%` | F1-Macro `86.65%` | ECE `2.44%`
* **D2-B1 (Cross-Domain 4cls):** Top-1 `11.00%` | F1-Macro `9.85%`
* **D3 (Archive 5cls):** Top-1 `91.74%` | F1-Macro `91.75%`
* **OOD (D2-B3):** AUROC `63.64%` | Conf. Média OOD `65.00%`
* **Latência & Memória:** Inf `955.9±0.8 ms` | Dec `139.6 ms` | Arena `1231 KB` | SRAM Mín Livre `54.2 KB` | Worker SRAM Interna `True`

### 5.4. Benchmark Individual ESP32-S3 — MobileNetV2 α=0.35 @ 224×224 (`P1`)
* **Arquivo CSV:** [v11_04_a035_r224_P1.csv](file:///home/victor/projects/sugarcane/docs/05_testes_de_desempenho/dados/v11_04_a035_r224_P1.csv)
* **D1 (Teste Cego):** Top-1 `90.28%` | F1-Macro `90.34%` | ECE `2.30%`
* **D2-B1 (Cross-Domain 4cls):** Top-1 `16.50%` | F1-Macro `16.50%`
* **D3 (Archive 5cls):** Top-1 `94.35%` | F1-Macro `94.51%`
* **OOD (D2-B3):** AUROC `67.47%` | Conf. Média OOD `67.16%`
* **Latência & Memória:** Inf `552.4±2.7 ms` | Dec `243.5 ms` | Arena `838 KB` | SRAM Mín Livre `54.2 KB` | Worker SRAM Interna `True`

### 5.5. Benchmark Individual ESP32-S3 — MobileNetV2 α=0.50 @ 224×224 (`P1`)
* **Arquivo CSV:** [v11_05_a050_r224_P1.csv](file:///home/victor/projects/sugarcane/docs/05_testes_de_desempenho/dados/v11_05_a050_r224_P1.csv)
* **D1 (Teste Cego):** Top-1 `89.44%` | F1-Macro `89.63%` | ECE `2.26%`
* **D2-B1 (Cross-Domain 4cls):** Top-1 `9.50%` | F1-Macro `12.78%`
* **D3 (Archive 5cls):** Top-1 `92.61%` | F1-Macro `92.81%`
* **OOD (D2-B3):** AUROC `63.29%` | Conf. Média OOD `69.03%`
* **Latência & Memória:** Inf `716.8±0.9 ms` | Dec `243.5 ms` | Arena `867 KB` | SRAM Mín Livre `54.2 KB` | Worker SRAM Interna `True`

### 5.6. Benchmark Individual ESP32-S3 — MobileNetV2 α=0.75 @ 224×224 (`P1`)
* **Arquivo CSV:** [v11_06_a075_r224_P1.csv](file:///home/victor/projects/sugarcane/docs/05_testes_de_desempenho/dados/v11_06_a075_r224_P1.csv)
* **D1 (Teste Cego):** Top-1 `87.50%` | F1-Macro `87.48%` | ECE `3.74%`
* **D2-B1 (Cross-Domain 4cls):** Top-1 `14.00%` | F1-Macro `14.23%`
* **D3 (Archive 5cls):** Top-1 `92.17%` | F1-Macro `92.13%`
* **OOD (D2-B3):** AUROC `67.67%` | Conf. Média OOD `62.54%`
* **Latência & Memória:** Inf `1303.2±1.0 ms` | Dec `243.5 ms` | Arena `1617 KB` | SRAM Mín Livre `54.2 KB` | Worker SRAM Interna `True`
