# Plano da Bateria de Testes Multi-Dataset em Hardware Real — 6 Modelos `v11` no ESP32-S3 N16R8

**Status:** 🟡 **Aguardando Validação do Usuário** (antes do *flash* de `/storage` e início da execução)  
**Data:** 2026-11-29  
**Dispositivo Físico:** Espressif ESP32-S3 N16R8 conectado em `/dev/ttyUSB0` (Xtensa LX7 Dual-Core @ 240 MHz, 512 KB SRAM Interna, 8 MB Octal PSRAM @ 80 MHz DDR, 16 MB Flash / partição `/storage` LittleFS de 10 MB)  
**Modelos Avaliados:** Todos os **6 modelos Int8 QAT da `v11`** (`{α=0.35, 0.50, 0.75} × {192×192, 224×224}`, 6 classes: `BacterialBlights`, `Healthy`, `Mosaic`, `RedRot`, `Rust`, `Yellow`)  

---

## 1. Análise Crítica da Estratégia de Avaliação Anterior (`Testes 1 a 8`)

A revisão de [00_INDICE_E_CRONOLOGIA_DE_BENCHMARKS.md](file:///home/victor/projects/sugarcane/docs/05_testes_de_desempenho/00_INDICE_E_CRONOLOGIA_DE_BENCHMARKS.md), [05_BENCHMARK_EXAUSTIVO_DATASET_COMPLETO_9269.md](file:///home/victor/projects/sugarcane/docs/05_testes_de_desempenho/05_BENCHMARK_EXAUSTIVO_DATASET_COMPLETO_9269.md) e dos scripts em `model_inference_tests/` revelou **4 pontos fortes a preservar** e **4 lacunas críticas que esta nova bateria resolve**:

| O que funcionou bem (Preservar ✅) | Lacunas anteriores corrigidas nesta bateria (🔧) |
| :--- | :--- |
| • **Envio Sequencial Stop-and-Wait sobre WebSocket Persistente** com reconexão automática e 5 retentativas ([run_evaluation_all_dataset.py](file:///home/victor/projects/sugarcane/model_inference_tests/run_evaluation_all_dataset.py)). | • **Falta de telemetria de memória por modelo:** Os scripts antigos não registravam `arena_used_bytes`, `sram_scratch_bytes`, `worker_scratch_bytes`, `psram_free_bytes`, `sram_min_free_bytes` nem temperatura do silício por inferência. Agora o firmware retorna todos esses campos no JSON de resposta! |
| • **Modo `--resume` em CSV** salvando linha a linha para sobreviver a quedas de Wi-Fi em baterias longas. | • **Avaliação misturava amostras de treino com validação/duplicatas:** No Teste 7 (`9.269` fotos), as `6.748` imagens de `D2` misturavam `train/`, `val/` e duplicatas MD5. Agora o dataset nativo `D1` será avaliado **estritamente sobre o Teste Hold-Out Cego (`SEED=42`, nunca visto)**! |
| • **Rastreamento de `decode_ms`, `infer_ms`, `total_dev_ms`, `incremental_ms` e `rtt_ms`** + probabilidades completas em JSON. | • **Troca manual de modelo exigia regravar Flash/LittleFS a cada modelo:** Com todos os 6 `.tflite` dentro de `/storage/v11/` (`~7,5 MB` de `10 MB`) e o comando autenticado `select_model` via WebSocket, o script troca entre os 6 modelos automaticamente em `< 50 ms`! |
| • **Mapeamento explícito entre subpastas externas e classes do modelo** (colunas `correto_direto` e `correto_mapeado`). | • **Separação rigorosa entre Identidade, Similaridade e OOD:** Agora classificamos cada subpasta externa em **Identidade Direta**, **Similaridade Sintomatológica** ou **Fora de Domínio Estrito (OOD)**, calculando **ECE**, **Entropia de Shannon $H(p)$** e **AUROC de Rejeição OOD**. |

---

## 2. Inventário dos 3 Datasets Locais Auditados e Matriz Taxonômica

A auditoria em `/home/victor/Documents` identificou **3 datasets ativos de cana-de-açúcar** (total de `29.195` imagens brutas):

### 2.1. `D1` — `Sugarcane Plant Diseases Dataset` (Domínio Nativo `v11`, 6 Classes)
* **Caminho:** `/home/victor/Documents/datasets/Sugarcane Plant Diseases Dataset/Sugarcane_leafs`
* **Volume:** `19.926` brutas $\rightarrow$ `19.086` únicas MD5 $\rightarrow$ **`1.910` imagens do Teste Hold-Out Cego (`SEED=42`)** reconstruídas com o mesmo protocolo determinístico da `v11`:
  * `BacterialBlights` (`480`), `Healthy` (`295`), `Mosaic` (`243`), `RedRot` (`311`), `Rust` (`282`), `Yellow` (`299`).
* **Propósito:** Medir a **acurácia real no silício** vs. Python TFLite (paridade `JPEGDraw BoxAvg` + `esp-nn` Dual-Core) sem nenhum vazamento de treino.

### 2.2. `D2` — `Sugarcane leaf image dataset` (Dataset Primário `v07–v10`, 11 Classes — 100% *Cross-Domain* Independente)
* **Caminho:** `/home/victor/Documents/datasets/Sugarcane leaf image dataset-20261106T004142Z-1-001/Sugarcane leaf image dataset`
* **Volume:** `6.748` brutas $\rightarrow$ **`5.389` limpas pós-auditoria MD5** (0% de fotos em comum com `D1` — câmeras, iluminação e autores totalmente independentes!).
* **Mapeamento Taxonômico Rigoroso em 3 Blocos:**

| Bloco | Subpasta em `D2` | Limpas MD5 | Relação com `v11` (`6 classes`) | Classe Esperada / Papel Analítico |
| :---: | :--- | :---: | :--- | :--- |
| **B1 — Identidade / Equivalência Direta (*Cross-Domain*)** | `Healthy Leaves` | `415` | **Identidade Botânica Exata** | `Healthy` |
| **B1 — Identidade / Equivalência Direta (*Cross-Domain*)** | `BrownRust` | `205` | **Identidade Patológica Direta** (Ferrugem) | `Rust` |
| **B1 — Identidade / Equivalência Direta (*Cross-Domain*)** | `Viral Disease` | `545` | **Equivalência Viral Direta** (Complexo Mosaico) | `Mosaic` |
| **B1 — Identidade / Equivalência Direta (*Cross-Domain*)** | `Yellow Leaf` | `885` | **Identidade Patológica Direta** (SCYLV) | `Yellow` |
| **B2 — Similaridade Sintomatológica Foliar** | `Banded Chlorosis` | `315` | Clorose foliar em faixas (sem classe exata) | Matriz de Afinidade ($4\times 6$) + Entropia $H(p)$ |
| **B2 — Similaridade Sintomatológica Foliar** | `Grassy shoot` | `345` | Clorose / fitoplasma (sem classe exata) | Matriz de Afinidade ($4\times 6$) + Entropia $H(p)$ |
| **B2 — Similaridade Sintomatológica Foliar** | `Brown Spot` | `1.410` | Lesões necróticas foliares fúngicas | Matriz de Afinidade ($4\times 6$) + Entropia $H(p)$ |
| **B2 — Similaridade Sintomatológica Foliar** | `Pokkah Boeng` | `185` | Necrose/deformação foliar fúngica | Matriz de Afinidade ($4\times 6$) + Entropia $H(p)$ |
| **B3 — Fora de Domínio Estrito (*True OOD*)** | `Sett Rot` | `650` | **Órgão diferente** (toletes/colmos cortados) | Teste de Rejeição OOD (`max_prob`, Entropia, AUROC) |
| **B3 — Fora de Domínio Estrito (*True OOD*)** | `smut` | `175` | **Estrutura distinta** (chicote de carvão) | Teste de Rejeição OOD (`max_prob`, Entropia, AUROC) |
| **B3 — Fora de Domínio Estrito (*True OOD*)** | `Dried Leaves` | `250` | **Senescência** (palha seca sem patógeno) | Teste de Rejeição OOD (`max_prob`, Entropia, AUROC) |

### 2.3. `D3` — `sugar-cane/archive` (Dataset Base Original Não-Recortado, 5 Classes — Identidade 1:1)
* **Caminho:** `/home/victor/Documents/sugar-cane/archive`
* **Volume:** `2.521` imagens (`Healthy`: 522, `Mosaic`: 462, `RedRot`: 518, `Rust`: 514, `Yellow`: 505) — **Identidade taxonômica 1:1** com 5 das 6 classes da `v11`.
* **Achado Científico Crítico (Transparência Metodológica):** A inspeção de prefixos demonstrou que `D1` foi gerado a partir dos IDs `(1)..(N)` de `D3` via 6 transformações offline (`cropped_`, `flipped_horiz_`, `flipped_vert_`, `resized_`, `rotated_`, `zoomed_`). Portanto, na bateria de testes, `D3` mede **invariância de enquadramento e escala** (foto original inteira sem recorte vs. recorte `cropped_`), priorizando amostras cujas derivadas caíram fora do treino ou reportando explicitamente a separação entre **IDs Hold-Out puros** e **invariância global de enquadramento**.

---

## 3. Ajuste de *Tile-Batching* na SRAM Interna (`esp-nn`) por Modelo (Etapa de Pré-Condicionamento)

Como cada modelo possui dimensões diferentes (`α ∈ {0.35, 0.50, 0.75} × {192, 224}`), a inspeção direta do driver C `esp-nn` revelou que o pico de *tile-batching* em SRAM varia conforme a tabela abaixo:

| # | Modelo `v11` (`/storage/v11/...`) | Res. | Flash `.tflite` | `Arena` Est. (PSRAM) | Pico `Conv1x1` SRAM | Pico `DW3x3` 3-Linhas SRAM (Core 1 / Core 0) | Ajuste SRAM Aplicado no Firmware | Latência Est. / Frame |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :--- | :-: |
| **01** | `01_model_mbnet_a035_r192_int8.tflite` | `192` | `617 KB` | `896 KB` | `23,9 KB` | `28,9 KB` / `27,6 KB` | `52 KB` + `50 KB` ✅ *(100% SRAM)* | ~`378 ms` |
| **02** | `02_model_mbnet_a050_r192_int8.tflite` | `192` | `959 KB` | `960 KB` | `27,3 KB` | `28,9 KB` / `27,6 KB` | `52 KB` + `50 KB` ✅ *(100% SRAM)* | ~`620 ms` |
| **03** | `03_model_mbnet_a075_r192_int8.tflite` | `192` | `1.714 KB` | `1.728 KB` | `32,9 KB` | `42,6 KB` / `41,4 KB` | `52 KB` + `50 KB` ✅ *(100% SRAM)* | ~`1.315 ms` |
| **04** | `04_model_mbnet_a035_r224_int8.tflite` | `224` | `617 KB` | `1.152 KB` | `23,9 KB` | `33,4 KB` / `32,1 KB` | `52 KB` + `50 KB` ✅ *(100% SRAM)* | ~`497 ms` |
| **05** | `05_model_mbnet_a050_r224_int8.tflite` | `224` | `959 KB` | `1.280 KB` | `27,3 KB` | `33,4 KB` / `32,1 KB` | `52 KB` + `50 KB` ✅ *(100% SRAM)* | ~`816 ms` |
| **06** | `06_model_mbnet_a075_r224_int8.tflite` | `224` | `1.714 KB` | `2.304 KB` | `32,9 KB` | **`49,4 KB` / `48,1 KB`** | `52 KB` + `50 KB` ✅ *(resolveu gargalo de 48 KB!)* | ~`1.739 ms` |

* **Ganho prático:** Com `52 KB` (Core 1) + `50 KB` (Core 0 worker) pré-alocados no boot e `kTensorArenaSize = 2.432 KB` na PSRAM de 8 MB, **todos os 6 modelos rodam sem recompilar firmware** e sem queda silenciosa de *tiles* para a PSRAM externa, reportando ainda a **`arena_used_bytes` exata** de cada rede via `interpreter->arena_used_bytes()`.

---

## 4. Opções de Volume Amostral para Validação (Repetido nos 6 Modelos)

Considerando o tempo médio somado de **1 imagem percorrendo os 6 modelos no silício (~`6,43 s/imagem` incluindo decodificação + inferência + RTT WebSocket)**, proponho **3 perfis de volume** para você escolher:

| Bloco / Dataset | **Perfil P1 *(Recomendado)***<br/>`1.200 imgs/modelo` | **Perfil P2 *(Rápido)***<br/>`500 imgs/modelo` | **Perfil P3 *(Exaustivo)***<br/>`4.680 imgs/modelo` |
| :--- | :---: | :---: | :---: |
| **`D1` (`v11` Teste Hold-Out Cego — 6 classes)** | **`360`** (`60`/classe) | `180` (`30`/classe) | `1.910` (100% do Teste Cego) |
| **`D2-B1` (Primário — 4 Classes Equivalentes *Cross-Domain*)** | **`400`** (`100`/classe) | `160` (`40`/classe) | `2.050` (100% das 4 limpas) |
| **`D2-B2` (Primário — 4 Classes Similares Sintomáticas)** | **`120`** (`30`/classe) | `40` (`10`/classe) | `240` (`60`/classe) |
| **`D2-B3` (Primário — 3 Classes OOD / Mundo Aberto)** | **`90`** (`30`/classe) | `30` (`10`/classe) | `180` (`60`/classe) |
| **`D3` (`Archive` — 5 Classes Idênticas Sem Recorte)** | **`230`** (`46`/classe) | `90` (`18`/classe) | `300` (`60`/classe) |
| **Total por Modelo** | **`1.200` imagens** | **`500` imagens** | **`4.680` imagens** |
| **Total Acumulado nas 6 Redes** | **`7.200` inferências** | **`3.000` inferências** | **`28.080` inferências** |
| **Tempo Total Estimado no ESP32-S3 (6 Redes)** | **~`2h 08min`** | **~`53 min`** | **~`8h 20min`** *(overnight)* |

---

## 5. Métricas Monitoradas e Artefatos Gerados Automaticamente

Para **cada uma das 6 redes** (e consolidado em um relatório comparativo final):
1. **Desempenho Temporal & Térmico no Silício:** `decode_ms` (média, mediana, p95), `inferencia_ms` (média, mediana, $\sigma$, p95), `total_dev_ms`, `incremental_ms`, `rtt_ms`, **Throughput (FPS)** e **Temperatura do Chip (°C)** (via telemetria WS).
2. **Consumo Real de Memória por Modelo:** `model_bytes` (Flash/PSRAM), **`arena_used_bytes` real** (`interpreter->arena_used_bytes()`), `sram_scratch_bytes`, `worker_scratch_bytes`, `psram_free_bytes`, `sram_free_bytes` e **`sram_min_free_bytes`** (marca d'água mínima de SRAM interna durante a bateria).
3. **Qualidade das Respostas & Classificação (por Bloco `D1`, `D2-B1`, `D2-B2`, `D2-B3`, `D3`):**
   * **Top-1**, **Top-2**, **F1-Macro**, **Precisão Macro**, **Recall Macro**, **Kappa ($\kappa$)**, **MCC** e **Matriz de Confusão** (`6×6` em `D1`, `4×6` em `D2-B1`, `4×6` de afinidade em `D2-B2`, `3×6` OOD em `D2-B3`, `5×6` em `D3`);
   * **Qualidade Probabilística:** Confiança média nos acertos vs. erros, **ECE (%)**, **Entropia de Shannon $H(p)$** e **AUROC de Rejeição OOD** (`D1`/`D2-B1` vs. `D2-B3`).
4. **Arquivos Persistidos:**
   * 6 CSVs individuais com `--resume` automático em `docs/05_testes_de_desempenho/dados/v11_0X_*.csv`;
   * 6 relatórios individuais `.md` + 1 relatório executivo consolidado `docs/05_testes_de_desempenho/08_BENCHMARK_MULTI_DATASET_6MODELOS_V11.md`.

---

## 6. Fluxo de Execução Automatizado (após sua validação)

1. **Gravação Única no ESP32-S3 (`/dev/ttyUSB0`):** `pio run -t upload` + `pio run -t uploadfs` (grava o firmware `v11` e todos os 6 modelos em `/storage/v11/` de uma só vez).
2. **Orquestrador Python (`model_inference_tests/run_evaluation_v11_multi_dataset.py`):**
   * Reconstrói o manifesto determinístico (`SEED=42`) garantindo 0% de vazamento em `D1` e `D2`;
   * Para cada modelo `01` $\rightarrow$ `06`: envia `{"cmd":"select_model","model":"v11/...","auth_token":"sugarcane"}` via WebSocket, confirma via `/api/status` a resolução (`192`/`224`) e memória real alocada, executa 3 inferências de *warmup*, roda todas as imagens do perfil escolhido com `--resume`, e gera o relatório individual + comparativo consolidado das 6 redes!
