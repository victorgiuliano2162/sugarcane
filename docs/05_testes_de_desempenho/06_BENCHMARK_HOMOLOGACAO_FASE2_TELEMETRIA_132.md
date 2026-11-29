# Relatório de Homologação da Fase 2: SPA Vue.js 3, Telemetria 1 Hz e `s_ws_mutex` (132 Amostras Limpas)

**Data da Avaliação:** 08/11/2026 16:35:12  
**Dispositivo Alvo:** ESP32-S3 (Dual-Core Xtensa LX7 @ 240 MHz, 512 KB SRAM Interna, 8 MB Octal PSRAM @ 80 MHz DDR)  
**Modelo Avaliado:** `data/model_mbnet_int8.tflite` (**MobileNetV2 $\alpha=0,35$ Int8 `v08`**, MD5: `95abc002c2e9c49175c9f5cc69a1a909`, 160x160x3, 11 classes)  
**Otimizações e Recursos Avaliados:**
1. `preferred_scratch_buffer` de **48 KB** + **25 KB** Dual-Core `Fork-Join` (`esp-nn`) na SRAM Interna.
2. Octal PSRAM a **80 MHz DDR**, compilação **`-O2`** e `CONFIG_NN_SKIP_NUDGE=y`.
3. `BoxAccumulator` de **8 bytes (`200 KB`)** + Decodificação `JPEGDraw` Modo 7 (`IDCT 1/4–1/2`, RGB8888 + LUTs em SRAM).
4. **SPA Vue.js 3 embarcada** (`GET /`), **telemetria assíncrona a 1 Hz** e serialização via **`s_ws_mutex`**.

**Dataset de Teste:** **132 imagens limpas balanceadas** (`11 classes × 12 primeiras amostras` via `--clean --samples 12`, idênticas ao subconjunto correspondente do Teste 6; 14 delas ausentes nas `550 brutas` dos Testes 1 e 2)  

---

## 1. Quadro Comparativo Consolidado (Baseline, Fase 1 e Fase 2)

| Métrica de Desempenho | Teste 1 (`550 brutas, v07`) | Teste 6 (`550 limpas, v08 Fase 1`) | Teste 8 (`132 limpas, v08 Fase 2`) | Impacto vs Teste 6 (Fase 1) | Ganho vs Teste 1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Tempo Médio de Inferência** | `626.6 ms` | `283.4 ms` | **`284.4 ms`** | **`+1.0 ms (+0.35%)`** | **`+54.6%`** |
| **Mediana da Inferência** | ~`625 ms` | `283.0 ms` | **`284.0 ms`** | `+1.0 ms` | - |
| **Tempo Médio Decodificação JPEG** | `814.0 ms` | `102.7 ms` | **`96.3 ms`** | `-6.4 ms` | `+88.2%` |
| **Cadência Média entre Imagens** | `1581.0 ms` | `564.7 ms` | **`769.2 ms`** | `+204.5 ms` *(telemetria 1 Hz)* | `+51.3%` |
| **Tempo Total do Lote** | `871.51 s` (`N=550`) | `310.83 s` (`N=550`) | **`101.60 s` (`N=132`, `1.69 min`)** | `N/A (N=132 vs N=550)` | `N/A (N=132 vs N=550)` |
| **Vazão Média (Throughput)** | `0.63 img/s` | `1.77 img/s` | **`1.30 img/s`** | `0.73x` | **`2.06x`** |
| **Acurácia Global no ESP32** | `82.55%` (`454/550` brutas) | `89.82%` (`494/550` limpas) | **`78.03%` (`103/132` limpas)** | **`132/132 (100% match)`** *(ver nota)* | *Datasets distintos* |
| **Confiança Média das Predições** | `81.4%` | `84.83%` | **`79.82%`** | - | - |

> **Nota de Validação Cruzada (`132/132 = 100%`):** Comparando imagem a imagem contra as mesmas 132 amostras executadas no Teste 6 (`04_psram80mhz_v08_limpo_550.csv`), **todas as 132 predições foram idênticas (`100,00%`)**. A taxa global de `78,03%` reflete exclusivamente a concentração de amostras difíceis nos 12 primeiros arquivos alfabéticos de `Dried Leaves` (`3/12 = 25%`) e `Healthy Leaves` (`3/12 = 25%`), comprovando que a Fase 2 não introduziu regressão numérica nem overhead relevante de inferência (`+0,35%`).

---

## 2. Desempenho Detalhado por Classe

| Classe | Amostras | Acertos | Acurácia (%) | Confiança Média | Cadência Média | Tempo Médio Inf. | Tempo Médio Dec. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Banded Chlorosis** | 12 | 9 | **75.0%** | 86.5% | 610.3 ms | 284.4 ms | 73.1 ms |
| **Brown Spot** | 12 | 12 | **100.0%** | 90.9% | 635.3 ms | 284.2 ms | 75.5 ms |
| **BrownRust** | 12 | 12 | **100.0%** | 94.3% | 635.2 ms | 284.4 ms | 75.8 ms |
| **Dried Leaves** | 12 | 3 | **25.0%** | 76.7% | 615.7 ms | 284.4 ms | 75.7 ms |
| **Grassy shoot** | 12 | 12 | **100.0%** | 91.1% | 1402.4 ms | 284.6 ms | 158.6 ms |
| **Healthy Leaves** | 12 | 3 | **25.0%** | 78.7% | 569.2 ms | 284.5 ms | 122.2 ms |
| **Pokkah Boeng** | 12 | 12 | **100.0%** | 63.7% | 1023.5 ms | 284.0 ms | 115.2 ms |
| **Sett Rot** | 12 | 12 | **100.0%** | 89.2% | 1066.6 ms | 284.5 ms | 126.6 ms |
| **Viral Disease** | 12 | 10 | **83.3%** | 80.3% | 627.3 ms | 284.4 ms | 76.8 ms |
| **Yellow Leaf** | 12 | 10 | **83.3%** | 77.9% | 655.8 ms | 284.2 ms | 78.1 ms |
| **smut** | 12 | 8 | **66.7%** | 48.8% | 619.7 ms | 284.4 ms | 82.1 ms |
| **TOTAL / MÉDIA** | **132** | **103** | **78.03%** | **79.8%** | **769.2 ms** | **284.4 ms** | **96.3 ms** |

---

## 3. Matriz de Confusão no Microcontrolador

| Classe Real \ Predição | Banded Chlorosis | Brown Spot | BrownRust | Dried Leaves | Grassy shoot | Healthy Leaves | Pokkah Boeng | Sett Rot | Viral Disease | Yellow Leaf | smut |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Banded Chlorosis** | **9** | - | `3` | - | - | - | - | - | - | - | - |
| **Brown Spot** | - | **12** | - | - | - | - | - | - | - | - | - |
| **BrownRust** | - | - | **12** | - | - | - | - | - | - | - | - |
| **Dried Leaves** | `9` | - | - | **3** | - | - | - | - | - | - | - |
| **Grassy shoot** | - | - | - | - | **12** | - | - | - | - | - | - |
| **Healthy Leaves** | - | - | - | - | - | **3** | - | - | `9` | - | - |
| **Pokkah Boeng** | - | - | - | - | - | - | **12** | - | - | - | - |
| **Sett Rot** | - | - | - | - | - | - | - | **12** | - | - | - |
| **Viral Disease** | - | `1` | `1` | - | - | - | - | - | **10** | - | - |
| **Yellow Leaf** | `2` | - | - | - | - | - | - | - | - | **10** | - |
| **smut** | - | - | - | - | - | - | - | - | `4` | - | **8** |

---

## 4. Análise Técnica dos Resultados e Conclusão

1. **Estabilidade da Inferência sob Telemetria 1 Hz e SPA Vue.js 3 (`+0,35%`):**
   - Com o servidor HTTP da SPA Vue.js 3 ativo, broadcast de telemetria a 1 Hz e proteção de concorrência via `s_ws_mutex`, a inferência neural permaneceu em **`284.4 ms`** (apenas `+1,0 ms` frente aos `283,4 ms` do Teste 6 na Fase 1).

2. **Eficiência do Paralelismo Fork-Join Multi-Core no esp-nn:**
   - O Core 0 assume cooperativamente metade das fatias de tensores das camadas convolucionais pesadas e conexões residuais (`ADD`/`MUL`), mantendo a estabilidade de cache e garantindo consistência matemática bit-a-bit.

3. **Concordância Exata (`132/132`) com o Teste 6 (Fase 1):**
   - A acurácia global de **`78.03%` (`103/132`)** reproduziu **`100,00%` (`132/132`)** das predições do Teste 6 para o mesmo subconjunto `--clean --samples 12`, confirmando integridade determinística após a ativação da telemetria assíncrona.

4. **Registro de Rastreabilidade:** Dados brutos exportados em [`06_homologacao_fase2_telemetria_132.csv`](file:///home/victor/projects/sugarcane/docs/05_testes_de_desempenho/dados/06_homologacao_fase2_telemetria_132.csv).
