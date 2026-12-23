 # Plano de Execução e Validação — Aceleração de Inferência `v11` no ESP32-S3 N16R8

**Data de Criação:** `2026-12-05`  
**Hardware Alvo:** Espressif ESP32-S3 N16R8 (Xtensa LX7 Dual-Core @ 240 MHz, 512 KB SRAM Interna, 8 MB Octal PSRAM @ 80 MHz DDR, 16 MB Flash / LittleFS 10 MB)  
**Modelo Campeão de Referência:** `MobileNetV2 α=0.35 @ 192×192` (`v11`, 6 classes — `01_model_mbnet_a035_r192_int8.tflite`)  
**Documentos Relacionados:** [Benchmark Multi-Dataset v11](../05_testes_de_desempenho/09_BENCHMARK_MULTI_DATASET_6MODELOS_V11.md) · [Paridade PC ↔ Silício v11](../05_testes_de_desempenho/08_PARIDADE_SILICIO_PC_VS_ESP32S3_V11.md) · [Avaliação Estratégica v11 / Roadmap v12](../02_engenharia_de_dados_e_modelos/09_AVALIACAO_ESTRATEGIA_V11_E_OPORTUNIDADES_DE_MELHORIA.md) · [Otimização SRAM e Fork-Join esp-nn](01_OTIMIZACAO_SRAM_E_FORK_JOIN_DUAL_CORE_ESP_NN.md)

---

## 1. Contexto, Diagnóstico e Decisões Arquiteturais Recentes

### 1.1. Linha de Base Consolidada do Modelo Campeão (`α=0.35 @ 192×192`)

Após a bateria multi-dataset de `7.200` inferências em silício ([09_BENCHMARK_MULTI_DATASET_6MODELOS_V11.md](../05_testes_de_desempenho/09_BENCHMARK_MULTI_DATASET_6MODELOS_V11.md)), o modelo **`MobileNetV2 α=0.35 @ 192×192`** consolidou-se como o **campeão de eficiência operacional (Fronteira de Pareto)** para o ESP32-S3 N16R8:

| Métrica | Valor Medido (Baseline Núcleos Fixados) | Origem |
| :--- | :---: | :--- |
| **Inferência Neural Média** | **`404,8 ± 1,0 ms`** (`405,6 ms` na amostra de 60 imgs) | Benchmark `P1` / Paridade |
| **Decodificação JPEG + BoxAvg** | **`139,5 ms`** (`157,7 ms` na amostra de 60 imgs) | Benchmark `P1` / Paridade |
| **Ciclo On-Chip (`Inf + Dec`)** | **`544,3 ms` (`1,84 FPS`)** | Benchmark `P1` |
| **Qualidade Preditiva (`D1` / `D3`)** | `D1 Top-1 = 87,50%` · `D1 F1 = 87,56%` · `D1 ECE = 2,42%` · `D3 = 93,91%` | Benchmark `P1` |
| **Robustez (`D2-B1` / `AUROC OOD`)** | `D2-B1 = 21,00%` (melhor das 6 redes) · `AUROC OOD = 67,85%` (melhor) | Benchmark `P1` |
| **Paridade PC ↔ ESP32-S3** | **`95,00%`** (`57/60`), `MAE = 0,0179` | Paridade `08` |
| **Memória (Flash / Arena / SRAM)** | Flash `617,4 KB` · Arena PSRAM `642 KB` · Scratch SRAM `52 + 50 KB` (`interna=True`) · SRAM Mín. Livre `~54–55 KB` | `/api/status` & `P1` |
| **Estabilidade Térmica** | Teto estável em **`46,3°C`** | Benchmark `P1` |

---

### 1.2. Evidência Empírica: Por que Núcleos Fixados Vencem SMP Sem Pino no ESP32-S3

Em `2026-12-05`, foi executada uma rodada experimental completa migrando **100% das tasks** (`inference_task`, `decode_task`, `telemetry_task`, `gps_task`, `httpd` e `esp_nn_worker` via linker wrap `-Wl,--wrap=esp_nn_dual_core_*`) para `tskNO_AFFINITY` e medindo os 6 modelos `v11` nas mesmas 60 imagens estratificadas:

| Modelo `v11` | Match PC↔ESP32 | Inf. Fixado (`29/11`) | Inf. SMP Livre (`05/12`) | Δ Inferência | Dec. Fixado | Dec. SMP Livre |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **α=0.35 @ 192×192** | `95,00%` *(idêntico)* | `405,6 ms` | `454,3 ms` | **`+48,7 ms` (+12,0%)** | `157,7 ms` | `157,2 ms` |
| **α=0.50 @ 192×192** | `98,33%` *(idêntico)* | `526,5 ms` | `594,6 ms` | **`+68,1 ms` (+12,9%)** | `157,8 ms` | `157,2 ms` |
| **α=0.75 @ 192×192** | `95,00%` *(idêntico)* | `955,8 ms` | `1068,7 ms` | **`+112,9 ms` (+11,8%)** | `157,6 ms` | `157,2 ms` |
| **α=0.35 @ 224×224** | `95,00%` *(idêntico)* | `552,3 ms` | `619,5 ms` | **`+67,2 ms` (+12,2%)** | `199,3 ms` | `198,6 ms` |
| **α=0.50 @ 224×224** | `95,00%` *(idêntico)* | `716,9 ms` | `812,1 ms` | **`+95,2 ms` (+13,3%)** | `199,2 ms` | `198,5 ms` |
| **α=0.75 @ 224×224** | `98,33%` *(idêntico)* | `1303,0 ms` | `1455,3 ms` | **`+152,3 ms` (+11,7%)** | `199,3 ms` | `198,5 ms` |

**Conclusão Arquitetural Registrada:**
* Sem afinidade fixa, `inference_task` pode ser escalonada no Core 0 (junto ao driver Wi-Fi/lwIP) e disputar núcleo com `esp_nn_worker` (prioridade `configMAX_PRIORITIES - 2 = 23`), adicionando **`+11,7%` a `+13,3%`** de sobrecarga sistemática.
* **Decisão mantida:** preservar a afinidade fixa (`inference_task` no **Core 1** prio `5` + `esp_nn_worker` nativo no **Core 0**; `decode_task` no **Core 0** prio `5`; `httpd` no **Core 0** prio `2`; `gps_task` e `telemetry_task` no **Core 0** prio `1`).

---

### 1.3. Melhorias de Engenharia Já Incorporadas e Mantidas

1. **Telemetria Oportunista ([src/main.cpp](../../src/main.cpp)):**
   * Prioridade reduzida para **`1`** (logo acima da `IDLE`), intervalo ampliado de `1 s` para **`5 s`** (`kTelemetryIntervalMs = 5000`).
   * Execução condicionada à ociosidade do pipeline: pula broadcast se não houver clientes WebSocket, se `s_benchmark_mode` ou `s_pipeline_busy` estiverem ativos, ou se `inference_queue` / `decoded_queue` tiverem itens pendentes.
   * **Efeito:** nulo durante `benchmark_mode`, porém reduz ~80% do tráfego WebSocket ocioso e elimina contenção no `s_ws_mutex` / `httpd` durante operação real com o Dashboard aberto.
2. **Escaneamento e Provisionamento Wi-Fi via Web ([wifi_setup.cpp](../../src/wifi_setup.cpp), [web_server.cpp](../../src/web_server.cpp), [WifiConfigCard.vue](../../frontend/src/components/WifiConfigCard.vue)):**
   * SoftAP operando em `WIFI_MODE_APSTA` para permitir `GET /api/wifi/scan` sem derrubar o painel; `POST /api/wifi/connect` salva credenciais no NVS (`wifi_cfg`) e conecta de forma assíncrona com acompanhamento via `GET /api/wifi/status`.
3. **Modelo Campeão em Produção ([data/model_mbnet_int8.tflite](../../data/model_mbnet_int8.tflite)):**
   * Atualizado para `01_model_mbnet_a035_r192_int8.tflite` (`MobileNetV2 α=0.35 @ 192×192`, SHA-256 `e1a88425...`).

---

### 1.4. Diagnóstico dos Gargalos Atuais para Aceleração (< `405 ms`)

A auditoria direta de [sdkconfig.esp32-s3-devkitm-1](../../sdkconfig.esp32-s3-devkitm-1) e do grafo da MobileNetV2 revelou os seguintes pontos de ganho real:

| Gargalo Identificado | Configuração Atual | Oportunidade de Otimização | Natureza |
| :--- | :--- | :--- | :--- |
| **L1 Data Cache subdimensionada** | `DATA_CACHE_32KB` + `LINE_32B` | **`DATA_CACHE_64KB` + `LINE_64B`** (dobra cache L1 e rajada de leitura da Octal PSRAM) | Firmware (`sdkconfig`) |
| **Asserções de debug ativas** | `ASSERTIONS_ENABLE` (nível 2) | **`ASSERTIONS_DISABLE`** em build de produção | Firmware (`sdkconfig`) |
| **Flash em modo 2 bits (`DIO`)** | `ESPTOOLPY_FLASHMODE_DIO=y` | **`FLASHMODE_QIO`** (4 bits @ 80 MHz) | Firmware (`sdkconfig`) |
| **Scratch SRAM dimensionado p/ `α=0.75@224`** | `52 KB + 50 KB = 102 KB` | Em `α=0.35 @ 192`, pico real é `~24 KB`/núcleo → libera `+32–46 KB` p/ compensar `DCACHE 64 KB` | Firmware (`tflite_classifier.cpp`) |
| **Falta de perfilamento por operador** | Apenas tempo total da rede | Ativar **`tflite::MicroProfiler`** em build de diagnóstico para mapear Top-5 camadas mais lentas | Instrumentação |
| **Falta de observabilidade por task FreeRTOS** | Apenas `sram_free` / `psram_free` globais e tempo total por imagem | Medir **tempo de CPU por task** (`RunTimeStats` com delta por janela) e **memória por task** (Stack High-Water Mark sob demanda + Heap SRAM/PSRAM por task em build de perfilamento) | Instrumentação (`M2`) |
| **Visualização centrada em médias globais** | Gráficos `v11` exibem barras de média e matrizes agregadas | Incorporar **boxplots por classe** e **análise dos melhores e piores casos** (quantis `P5/P50/P95`, `Min/Max`, erros de alta confiança, `worst-class` e picos de latência) em `v12` + baseline `v11` | Avaliação (`M3`) |
| **Projeção final `Conv1×1 → 1280` canais** | Padrão ImageNet (1.000 classes) | Reduzir projeção final para **`256` ou `320` canais** (6 classes) | Modelo (`v12`) |
| **Resolução `192×192` vs `160×160`** | `42,6 MMACs` (`192×192`) | Avaliar `160×160` (`~29,6 MMACs`, `-31%`) com cabeça enxuta | Modelo (`v12`) |
| **Overhead TFLite Micro vs. Runtime Nativo** | TFLite Micro + `esp-nn` | Prova de conceito com **`ESP-DL` (`espressif/esp-dl`)** (fusão de ops + alocação estática PIE) | Runtime (`M4`) |

---

## 2. Roadmap de Execução (Marcos M0 a M4)

```mermaid
flowchart LR
    M0["M0: Baseline Limpo\n(α=0.35@192 + Fixado)\n~405 ms"]
    M1["M1: Cache L1 64KB/64B\n+ QIO + No-Assert\n(Zero Retreino)"]
    M2["M2: MicroProfiler +\nTuning SRAM/Arena/Decode"]
    M3["M3: Co-Design v12\n(Head 256-320ch / 160x160)"]
    M4["M4: PoC Runtime\nESP-DL Nativo"]

    M0 --> M1 --> M2 --> M3 --> M4
```

### Visão Resumida dos Marcos e Metas

| Marco | Escopo Principal | Retreino? | Ganho Esperado *(Hipótese a Medir)* | Meta de Inferência (`α=0.35`) |
| :---: | :--- | :---: | :---: | :---: |
| **M0** | Consolidação do baseline fixado + `α=0.35 @ 192` gravado + limpeza | Não | Referência (`0%`) | **`~405 ms`** (`1,84 FPS` ciclo) |
| **M1** | `DATA_CACHE_64KB` + `LINE_64B` + `ASSERTIONS_DISABLE` + `QIO` (com ablação) | Não | **`-10%` a `-22%`** | **`~315 – 365 ms`** |
| **M2** | `MicroProfiler` camada-a-camada + **CPU e Memória por Task (híbrido)** + tuning `Scratch`/`Arena`/`Stacks`/`Decode` | Não | **`-3%` a `-8%`** + mapa exato de gargalos e orçamento por task | **`~300 – 345 ms`** |
| **M3** | Retreino `v12`: corte da projeção `1280 → 256/320` + teste `160×160` + **gráficos por classe (boxplots + melhores/piores casos)** | Sim | **`-20%` a `-35%`** sobre M1/M2 | **`~200 – 270 ms`** |
| **M4** | Prova de conceito `ESP-DL` (`espressif/esp-dl` + `esp-ppq`) | Conversão | **`-25%` a `-45%`** vs TFLite Micro | **`< 180 – 220 ms`** |

> [!IMPORTANT]
> **Regra Metodológica (Evidência Antes de Afirmação):**
> Todos os valores de ganho esperado acima são **hipóteses técnicas**. Cada intervenção dentro de M1–M4 deve ser aplicada de forma controlada, medida em silício físico contra o baseline de M0 e **mantida apenas se produzir ganho mensurável sem violar os critérios de aceitação** (paridade, SRAM mínima, estabilidade térmica e acurácia).

---

## 3. Detalhamento dos Marcos, Passos e Critérios de Aceitação

### Marco 0 (M0) — Consolidação do Baseline Fixado (`α=0.35 @ 192×192`)

**Objetivo:** Estabelecer o ponto zero reprodutível na placa física com a arquitetura de núcleos fixados restaurada, telemetria oportunista (5 s), seção Wi-Fi web e o modelo campeão `α=0.35 @ 192×192` gravado no LittleFS.

**Passos de Execução:**
1. Remover o arquivo desativado `src/esp_nn_smp_worker.c` *(concluído em `2026-12-18` mediante autorização explícita do autor)*.
2. Compilar e gravar firmware + LittleFS:
   ```bash
   pio run --target upload --upload-port /dev/ttyACM0
   pio run --target uploadfs --upload-port /dev/ttyACM0
   ```
3. Conferir boot serial e `GET http://<IP>/api/status` confirmando:
   * `active_model == "model_mbnet_int8.tflite"`
   * `input_w == 192`, `input_h == 192`, `num_classes == 6`
   * `worker_scratch_in_sram == true`
4. Executar **T1 (Sanidade)**, **T3 (Latência N=100 frames em `α=0.35 @ 192`, com e sem Dashboard aberto)** e **T5 (Regressão Web/Wi-Fi)**.
5. Registrar os valores exatos na **Tabela 5.1 (Baseline M0)**.

**Critérios de Saída (Go / No-Go):**
* `Inf. Média <= 408 ms`, `σ <= 2,5 ms`, `worker_scratch_in_sram == true`, `sram_min_free >= 50 KB`.
* Zero erros em `/api/wifi/scan`, `/api/wifi/status` e upload WebSocket.

---

### Marco 1 (M1) — Otimização de Cache L1, Compilador e Flash (Zero Retreino)

**Objetivo:** Extrair o máximo de desempenho do hardware ESP32-S3 N16R8 **sem alterar um único peso do modelo**, validando cada ajuste por ablação controlada.

**Arquivos Alvo:** [sdkconfig.defaults](../../sdkconfig.defaults), [sdkconfig.esp32-s3-devkitm-1](../../sdkconfig.esp32-s3-devkitm-1), [src/tflite_classifier.cpp](../../src/tflite_classifier.cpp).

**Passos de Execução (Ablação Incremental M1.1 → M1.4):**
1. **M1.1 — Cache Line 64 B (`DATA_CACHE_32KB` + `DATA_CACHE_LINE_64B`):**
   * Não consome SRAM extra (risco zero de memória).
   * Compilar, gravar e executar **T1 + T3 (N=100)**. Registrar `Δ ms`.
2. **M1.2 — Dobrar L1 Data Cache (`DATA_CACHE_64KB` + `DATA_CACHE_LINE_64B`):**
   * Consome `+32 KB` de SRAM interna.
   * **Mitigação de risco SRAM:** como o modelo campeão `α=0.35 @ 192` demanda apenas `~24 KB` de scratch por núcleo, manter `kPreferredSramCandidates` com degraus `{52, 48, 40, 32, 28} KB` e `kWorkerSramCandidates` com `{50, 36, 28, 25} KB` em [tflite_classifier.cpp](../../src/tflite_classifier.cpp#L77-L78), garantindo que mesmo com `DATA_CACHE_64KB` ambos os *scratch buffers* continuem 100% em SRAM interna com folga `>= 25 KB`.
   * Compilar, gravar e executar **T1 + T3 (N=100)** + verificar `sram_min_free` sob carga Wi-Fi/WebSocket simultânea.
3. **M1.3 — Desativar Asserções de Debug (`CONFIG_COMPILER_OPTIMIZATION_ASSERTIONS_DISABLE=y`):**
   * Remover checagens de asserção nível 2 no caminho quente do FreeRTOS / ESP-IDF.
   * Compilar, gravar e executar **T1 + T3 (N=100)**.
4. **M1.4 — Flash QIO 80 MHz (`CONFIG_ESPTOOLPY_FLASHMODE_QIO=y`):**
   * Testar compatibilidade física do chip Flash 16 MB da placa com modo `QIO` (se falhar boot, reverter imediatamente para `DIO` — **mitigação:** manter `sdkconfig` anterior salvo em commit).
   * Validar tempo de boot, carregamento de modelo LittleFS e **T1 + T2 + T3**.
5. **M1.5 — Teste Opcional de Instruction Cache (`INSTRUCTION_CACHE_32KB`) + `-O3` em `esp-nn`:**
   * Só aplicar se `sram_min_free >= 40 KB` após M1.2 (pois `ICACHE_32KB` consome `+16 KB` de SRAM interna).
   * Medir impacto em **T3**; reverter se o ganho for `< 3 ms` ou se reduzir a margem SRAM abaixo de `24 KB`.

**Critérios de Saída (Go / No-Go):**
* Ganho líquido mensurável em inferência (meta: `Inf. Média <= 365 ms`, ideal `<= 340 ms`).
* `worker_scratch_in_sram == true` e `sram_min_free >= 24 KB` sob estresse WebSocket + `/api/wifi/scan`.
* **T2 (Paridade):** `Match Top-1 == 95,00%` (idêntico ao baseline, zero desvio numérico).

---

### Marco 2 (M2) — Perfilamento Camada-a-Camada (`MicroProfiler`), Métricas por Task (CPU & Memória) e Tuning

**Objetivo:** Substituir suposições por dados exatos de onde cada milissegundo de CPU e cada kilobyte de memória (Stack, SRAM interna e PSRAM) são consumidos — tanto por **operador da rede neural** quanto por **task do FreeRTOS** — sem introduzir overhead indevido no firmware de produção.

**Arquivos Alvo:** [src/tflite_classifier.cpp](../../src/tflite_classifier.cpp), [src/image_processor.cpp](../../src/image_processor.cpp), [src/web_server.cpp](../../src/web_server.cpp), [src/main.cpp](../../src/main.cpp), [sdkconfig.defaults](../../sdkconfig.defaults), [platformio.ini](../../platformio.ini).

**Passos de Execução:**
1. **M2.1 — Instrumentação Temporária com `tflite::MicroProfiler`:**
   * Adicionar uma flag condicional (`#ifdef ENABLE_TFLM_PROFILER`) em [tflite_classifier.cpp](../../src/tflite_classifier.cpp) para imprimir via serial o tempo (em µs e % do total) de cada um dos ~65 operadores da `MobileNetV2 α=0.35 @ 192×192`.
   * Rodar 5 inferências e exportar o ranking **Top-10 camadas mais lentas** (ex.: `Conv2D 1×1`, `DepthwiseConv2D 3×3`, `Add`, `Mean`, `FullyConnected`).
   * Desativar `ENABLE_TFLM_PROFILER` após a coleta para não introduzir overhead.
2. **M2.2 — Métricas de Tempo de CPU e Consumo de Memória por Task (Arquitetura Híbrida):**
   * **Camada A — Sob Demanda (`GET /api/tasks`, sem polling contínuo):**
     * Ativar `CONFIG_FREERTOS_USE_TRACE_FACILITY=y` e `CONFIG_FREERTOS_GENERATE_RUN_TIME_STATS=y` (relógio de alta resolução `esp_timer` em µs).
     * Expor endpoint sob demanda `GET /api/tasks` em [web_server.cpp](../../src/web_server.cpp) (há folga imediata em `max_uri_handlers = 16`, com 9 rotas hoje), consultando `uxTaskGetSystemState()` apenas quando requisitado (nunca dentro do loop quente de inferência).
     * Retornar JSON estruturado por task (`inference_task`, `esp_nn_worker`, `decode_task`, `httpd`, `telemetry_task`, `gps_task`, `wifi_conn_task`, `wifi`, `tiT`, `IDLE0`, `IDLE1`, etc.) contendo:
       * **Tempo de CPU por task:** `runtime_us` (contador cumulativo `uint32_t` de `ulRunTimeCounter`), `total_runtime_us` e `uptime_us` para que o script cliente calcule o **delta exato da janela de teste** (`Δcpu_us` via subtração *unsigned* imune a *wrap-around* de 32 bits em ~71,5 min), **`% de 1 núcleo [0–100%]`** e **`% do chip dual-core [0–200%]`**, além de `core_id`, `priority` e `state`.
       * **Consumo de Stack por task:** `stack_high_water_bytes` (`usStackHighWaterMark`, mínimo livre histórico em bytes no ESP-IDF), `stack_allocated_bytes` (mapeado para tasks da aplicação: `httpd=10240 B`, `decode_task=8192 B`, `inference_task=8192 B`, `esp_nn_worker=8192 B`, `telemetry_task=4096 B`, `wifi_conn_task=4096 B`, `gps_task=3072 B`), `stack_peak_used_bytes` (`allocated - high_water`) e `% de pico da stack`.
     * **Auditoria obrigatória de overhead:** medir `Δ Inf ms` em **T3 (N=100)** com `TRACE_FACILITY + RUN_TIME_STATS` habilitados vs. desabilitados. Permanecem no firmware principal apenas se o overhead for **`<= 1,5 ms`** (`< 0,5%`); caso exceda, migram integralmente para o build de perfilamento da Camada B.
   * **Camada B — Heap Dinâmico (SRAM vs. PSRAM) por Task em Build de Perfilamento (`[env:esp32-s3-profile]`):**
     * Criar um ambiente isolado `[env:esp32-s3-profile]` em [platformio.ini](../../platformio.ini) ativando `CONFIG_HEAP_TASK_TRACKING=y` (mantido **desligado** no build de produção para evitar overhead por chamada `malloc/free` e consumo extra de metadados em SRAM).
     * Enriquecer a resposta de `GET /api/tasks` sob `#ifdef CONFIG_HEAP_TASK_TRACKING` utilizando `heap_caps_get_per_task_info()` para reportar, para cada task, `heap_sram_bytes` (`MALLOC_CAP_INTERNAL`) e `heap_psram_bytes` (`MALLOC_CAP_SPIRAM`), tanto em repouso quanto em pico durante a execução de **T6**.
3. **M2.3 — Otimização de Memória (`kTensorArenaSize` + Redimensionamento Seguro de Stacks):**
   * Avaliar perfil de arena dedicado (`768 KB` ou `1.024 KB` para operação em produção com `α=0.35`) vs. multi-modelo (`2.432 KB`), reduzindo o tempo de `memset` em hot-swap e liberando `~1,5 MB` de PSRAM.
   * Usar os valores medidos de `stack_high_water_bytes` de **M2.2** para identificar stacks sobredimensionadas (ex.: `decode_task`, `telemetry_task`, `gps_task`) e recuperar SRAM interna com margem de segurança mínima `>= 30%` de folga acima do pico real.
4. **M2.4 — Auditoria de Decodificação JPEG (`139,5 ms` → meta `< 115 ms`):**
   * Medir separadamente o tempo da decodificação IDCT (`JPEGDEC`) vs. acumulação `BoxAccumulator` em `192×192` e avaliar se `BoxAccumulator` (`192 × 192 × 8 B = 294,9 KB`) pode usar otimização de loop/alinhamento ou escala IDCT mais agressiva para imagens de alta resolução (`> 1024 px`), sempre validando paridade em **T2**.

**Critérios de Saída (Go / No-Go):**
* Mapa quantitativo publicado com a % exata de tempo por tipo de operador (`Conv2D 1×1`, `Depthwise 3×3`, `Add`, projeção final `1280` canais) — insumo obrigatório para guiar o **Marco 3**.
* **Tabela 5.2 (Perfilamento por Task)** preenchida com `Δcpu_us`, `% núcleo`, `stack_peak_used_bytes`, `heap_sram_bytes` e `heap_psram_bytes` para todas as tasks principais, com prova empírica de que o modo híbrido impõe overhead **`<= 1,5 ms`** em produção e margem de stack `>= 30%` em todas as tasks.
* Qualquer otimização em `image_processor.cpp` só é aceita se mantiver `Match Top-1 >= 95,00%` em **T2**.

---

### Marco 3 (M3) — Co-Design de Modelo `v12` Focado em Velocidade e Análise Estatística por Classe

**Objetivo:** Atacar diretamente as camadas apontadas pelo `MicroProfiler` do Marco 2 — combinando redução de MACs com as melhorias de generalização já mapeadas em [09_AVALIACAO_ESTRATEGIA_V11_E_OPORTUNIDADES_DE_MELHORIA.md](../02_engenharia_de_dados_e_modelos/09_AVALIACAO_ESTRATEGIA_V11_E_OPORTUNIDADES_DE_MELHORIA.md) — e elevar o rigor visual/estatístico dos gráficos de treino e teste além de médias agregadas.

**Arquivos Alvo:** Novo caderno `notebooks/cane_disease_esp32s3_v12.ipynb`, novo script reutilizável `scripts/plot_class_distributions_and_extremes.py`, artefatos em `models/v12/` (e baseline visual em `docs/05_testes_de_desempenho/`).

**Passos de Execução:**
1. **M3.1 — Cabeça Enxuta (`Conv1×1` final: `1280 → 320` ou `256` canais):**
   * No MobileNetV2 padrão, o último bloco projeta para `1280` canais (pensado para 1.000 classes do ImageNet). Para **6 classes**, substituir/truncar essa projeção para `256` ou `320` canais reduz drasticamente os MACs e o tamanho do `.tflite`.
   * Treinar mantendo o protocolo validado de `v11` (anti-leakage em 3 camadas, split `80/10/10`, 4 estágios com QAT desacoplado, `interpolation="area"`).
2. **M3.2 — Comparativo Controlado `192×192` vs. `160×160` (`α=0.35`, cabeça enxuta):**
   * Avaliar o trade-off exato entre `~31%` menos MACs (`160×160`) e a perda/manutenção de `D1 Top-1`, `D1 F1-Macro`, `worst-class recall` (`Mosaic`/`Yellow`) e `D3`.
3. **M3.3 — Experimento Opcional `α=0.25` ou Poda Estruturada:**
   * Executar apenas se M3.1 + M3.2 não atingirem o alvo de latência desejado (`< 250 ms`).
4. **M3.4 — Gráficos de Treino e Teste `v12` (com Baseline `v11`): Boxplots por Classe e Foco nos Melhores e Piores Casos:**
   * Criar script reutilizável `scripts/plot_class_distributions_and_extremes.py` — aplicável **imediatamente aos CSVs existentes da `v11`** (`docs/05_testes_de_desempenho/dados/v11_0*_P1.csv`) como linha de base visual e integrado às células de avaliação do notebook `v12` + resultados de silício `v12` — produzindo:
     1. **Boxplots por Classe (com pontos individuais/*stripplot* + marcação de média vs. mediana):**
        * **Probabilidade na classe verdadeira** $p(y_{\text{true}})$ por classe (extraída do vetor `todas_probabilidades` / saída do modelo) — evidencia assimetria, caudas baixas e dispersão ocultadas pela média.
        * **Margem de decisão por classe** ($\text{margin} = p(y_{\text{true}}) - \max_{c \neq y_{\text{true}}} p(c) \in [-1, +1]$), destacando a linha de corte `0` (fronteira acerto/erro) e os erros confiantes (`margin < -0,5`).
        * **Entropia de Shannon por classe** separada entre acertos e erros (e `D1` vs. `D2-B1` vs. `OOD`).
        * **Gap de quantização F32 → INT8 por amostra e por classe** ($\Delta p_i = p_{\text{INT8}}(y_{\text{true}}) - p_{\text{F32}}(y_{\text{true}})$ no notebook `v12`) para expor exatamente quais classes e imagens mais sofrem na quantização.
        * **Latência embarcada por classe e por bloco** (`decode_ms`, `inferencia_ms`, `total_dev_ms`, `rtt_ms`) em silício, revelando se classes com imagens de maior resolução ou textura pesada criam caudas longas de `decode_ms`.
        * **Multi-seed / Multi-experimento (`v12`):** boxplots de **Recall e F1 por classe** entre seeds/variantes, destacando explicitamente a **pior classe (`worst-class`)** ao lado da média macro.
     2. **Foco Explícito nos Melhores e Piores Casos (para além da Média):**
        * **Tabela estatística de extremos por classe:** `Min (P0)`, `P5`, `Q1 (P25)`, `Mediana (P50)`, `Média`, `Q3 (P75)`, `P95`, `Max (P100)`, `IQR` e contagem/taxa de **erros catastróficos de alta confiança** (`erro & conf >= 0,80`).
        * **Painéis visuais de extremos (*Best / Worst / Boundary Gallery*):** no treino/teste `v12`, gerar mosaicos por classe com as **Top-K piores amostras** (menor $p(y_{\text{true}})$ / erros mais confiantes e piores *flips* F32→INT8), **Top-K melhores amostras** (maior margem / menor entropia) e **casos de fronteira** ($|\text{margin}| \approx 0$), anotados com arquivo, classe real, top-2 predita, confiança e entropia.
        * **Ranking de extremos em silício (`v11` baseline e `v12`):** relatório CSV/Markdown listando os **Top-10 piores erros confiantes**, **Top-10 melhores predições** e **Top-10 piores/melhores tempos de `decode_ms` e `inferencia_ms`** (com nome do arquivo e resolução de origem).
5. **M3.5 — Exportação e Benchmark em Silício:**
   * Exportar `.tflite` INT8 QAT, subir via `/api/upload-model` e executar **T2 (Paridade)**, **T3 (Latência N=100)**, **T4 (Multi-Dataset `P1`, 1.200 imagens)** e **T6 (CPU e Memória por Task)**, gerando automaticamente o comparativo visual `v11` vs. `v12` com boxplots e extremos.

**Critérios de Saída (Go / No-Go):**
* **Acurácia e Pior Caso:** `D1 Top-1 >= 86,5%`, `D1 F1-Macro >= 86,5%` (perda máxima tolerada `<= 1,0 pp` em relação aos `87,50%` do `v11 α=0.35 @ 192`) e **sem regressão severa na pior classe (`worst-class recall`, hoje `Mosaic`/`Yellow`)** nem aumento na taxa de erros catastróficos (`conf >= 0,80`).
* **Calibração:** `D1 ECE <= 3,0%`.
* **Velocidade:** redução mínima de **`>= 20%`** na latência de inferência frente ao resultado final de M1/M2 (meta: **`<= 270 ms`**, ciclo total **`<= 400 ms` / `>= 2,5 FPS`**).
* **Evidência Visual Completa:** conjunto de boxplots por classe + relatório/galeria de melhores e piores casos publicados tanto para o baseline `v11` quanto para as candidatas `v12`.

---

### Marco 4 (M4) — Prova de Conceito com Runtime Nativo `ESP-DL` (`espressif/esp-dl`)

**Objetivo:** Avaliar a substituição (ou coexistência via flag de build) do motor `TensorFlow Lite Micro` pelo runtime nativo **`ESP-DL`** da Espressif, que oferece fusão de operadores, quantização alinhada ao PIE 128-bit e alocação estática de memória específica para ESP32-S3.

**Passos de Execução:**
1. Exportar o modelo campeão (`v11 α=0.35 @ 192` ou `v12`) para ONNX → quantizar para `.espdl` usando `esp-ppq` com o mesmo dataset de calibração representativo.
2. Criar um branch/ambiente PlatformIO isolado (`[env:esp32-s3-espdl]`) adicionando `espressif/esp-dl` sem quebrar o ambiente estável TFLite Micro.
3. Implementar um backend alternativo por trás da mesma interface [tflite_classifier.h](../../src/tflite_classifier.h) (mantendo `image_processor.cpp`, `web_server.cpp` e Dashboard intactos).
4. Executar **T1, T2 (adaptado para comparar ONNX/ESP-PPQ ↔ ESP-DL no ESP32-S3), T3 (N=100) e T4 (`P1`, 1.200 imagens)**.

**Critérios de Saída (Go / No-Go):**
* Ganho líquido de inferência **`>= 25%`** sobre TFLite Micro + M1/M2 (justificando a complexidade de manutenção do novo toolchain).
* `D1 Top-1` e `D1 F1-Macro` dentro de `± 1,0 pp` do modelo TFLite INT8 equivalente.
* Estabilidade total em 1.200 inferências contínuas (`sram_min_free >= 24 KB`, zero leaks).

---

## 4. Protocolo Padronizado de Testes e Validação

Todas as etapas deste plano devem ser validadas com a mesma bateria reprodutível para garantir comparabilidade científica (especialmente para documentação do TCC):

| ID | Suite de Teste | Comando / Ferramenta | Volume | Métricas Coletadas | Critério de Aprovação |
| :---: | :--- | :--- | :---: | :--- | :--- |
| **T1** | **Sanidade Boot & Memória** | Serial `/dev/ttyACM0` + `curl http://<IP>/api/status` | 1 boot | `sram_scratch`, `worker_scratch_in_sram`, `sram_min_free`, `psram_free`, `arena_used` | `worker_scratch_in_sram == true`; `sram_min_free >= 24 KB`; zero panics/watchdogs |
| **T2** | **Paridade PC ↔ Silício** | `.venv/bin/python model_inference_tests/run_silicon_parity_v11.py --host <IP> --per-class 10` | `60` imgs (`10`/classe) | `Match Top-1`, `Acc PC`, `Acc ESP32`, `MAE médio/máx`, `Inf ms`, `Dec ms` | `Match Top-1 >= 95,00%`; `MAE <= 0,020` |
| **T3** | **Latência, Jitter & Telemetria** | Envio de `100` frames via WebSocket (rodada A: `benchmark_mode=true`; rodada B: `benchmark_mode=false` + Dashboard aberto) | `2 × 100` imgs | Média, `± σ`, `Min (melhor)`, `P5`, `P50`, `P95`, `P99`, `Max (pior)`, `Temp Máx (°C)`, `FPS`, `sram_min_free`, boxplots de latência | `σ <= 3,0 ms`; `Temp <= 55°C`; diferença Rodada A vs B `< 3 ms` (valida telemetria oportunista) |
| **T4** | **Benchmark Multi-Dataset (`P1`) + Extremos por Classe** | `.venv/bin/python model_inference_tests/run_evaluation_v11_multi_dataset.py --host <IP> --profile P1` + `scripts/plot_class_distributions_and_extremes.py` | `1.200` imgs/modelo | `D1 Top-1/F1/ECE`, `worst-class recall`, `D2-B1`, `D3`, `AUROC OOD`, **boxplots por classe** ($p(y_{\text{true}})$, margem, entropia, latência), **Top-K melhores/piores casos** e taxa de erros `conf >= 0,80` | Sem regressão > `1,0 pp` em `D1`/`D3` nem colapso na pior classe (obrigatório em M3 e M4; baseline gerado sobre `v11`) |
| **T5** | **Regressão Funcional Web/Wi-Fi** | `curl /api/wifi/status`, `curl /api/wifi/scan` + envio manual de foto no Dashboard (`http://<IP>`) | Manual / Script | Status HTTP `200`, lista de redes, diagnóstico ao vivo, telemetria a cada 5 s quando ocioso | 100% funcional sem travar inferência nem derrubar WebSocket |
| **T6** | **Perfilamento de CPU e Memória por Task (Híbrido)** | Snapshot `GET /api/tasks` antes e depois de 100 frames (Camada A: produção/sob demanda) + rodada dedicada em `[env:esp32-s3-profile]` (Camada B: `CONFIG_HEAP_TASK_TRACKING=y`) | `100` imgs × 2 perfis | Por task: `Δcpu_us`, `% núcleo`, `% dual-core`, `IDLE0`/`IDLE1`, `stack_high_water_bytes`, `stack_peak_used_bytes`, `heap_sram_bytes`, `heap_psram_bytes` | Overhead da Camada A `<= 1,5 ms` vs. build sem `RunTimeStats`; folga de stack `>= 30%` em todas as tasks; zero vazamento de heap por task após 100 frames |

---

## 5. Painel de Acompanhamento e Registro de Resultados

Preencher esta tabela progressivamente ao final de cada marco/sub-etapa no ESP32-S3 físico:

### 5.1. Evolução Experimental (`MobileNetV2 α=0.35 @ 192×192`, salvo indicação em M3)

| Etapa | Descrição da Mudança | Inf. Média (`± σ`) | Δ vs. M0 | Dec. Média | Ciclo (`FPS`) | SRAM Mín. | Worker SRAM | Match PC↔ESP | D1 Top-1 | Decisão |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ref** | Baseline `29/11` (Núcleos fixados, `DCACHE 32K/32B`) | `404,8 ± 1,0 ms` | — | `139,5 ms` | `544,3 ms` (`1,84`) | `54,2 KB` | `Sim` | `95,00%` | `87,50%` | Referência |
| **Exp** | Experimento `05/12` (100% SMP `tskNO_AFFINITY`) | `454,3 ms` | `+12,0%` | `157,2 ms` | `611,5 ms` (`1,64`) | `55,1 KB` | `Sim` | `95,00%` | `—` | **Revertido** |
| **M0** | Fixado + Telemetria 5 s + Wi-Fi Web + `α=0.35@192` (`22/12`) | `405,0 ± 0,4 ms` | `+0,0%` | `145,6 ms` | `550,6 ms` (`1,82`) | `52,6 KB` boot / `30,0 KB`* | `Sim` | `95,00%` | `87,50%` | **Baseline OK** |
| **M1.1** | `DATA_CACHE_LINE_64B` (Cache `32 KB`) | `381,1 ± 0,4 ms` | `-5,9%` | `138,1 ms` | `519,3 ms` (`1,93`) | `48,8 KB` | `Sim` | `—` | — | **Mantido** |
| **M1.2** | `DATA_CACHE_64KB` + `DATA_CACHE_LINE_64B` | `371,9 ± 0,4 ms` | `-8,2%` | `138,2 ms` | `510,2 ms` (`1,96`) | `17,5 KB` | `Sim` | `—` | — | **Mantido (c/ M1.3)** |
| **M1.3** | `+ ASSERTIONS_DISABLE` | `371,7 ± 0,5 ms` | **`-8,2%`** | `138,1 ms` | **`509,7 ms` (`1,96`)** | **`32,2 KB`** | `Sim` | `—` | — | **Mantido (Campeão M1)** |
| **M1.4** | `+ FLASHMODE_QIO` (80 MHz) | `371,8 ± 0,5 ms` | `-8,2%` | `138,1 ms` | `509,8 ms` (`1,96`) | `32,2 KB` | `Sim` | `—` | — | **Revertido (neutro)** |
| **M2** | `MicroProfiler` + tuning de stacks (`M2.3`: `+8,5 KB` SRAM) | **`371,6 ± 0,5 ms`** | **`-8,3%`** | **`138,1 ms`** (`150,1` em `T2`) | **`509,7 ms` (`1,96`)** | **`40,7 KB` (`41.715 B`)** | `Sim` | **`95,00%`** (`MAE 0,0179`) | `87,50%` | **Aprovado (Produção)** |
| **M3.1** | `v12`: Cabeça enxuta (`1280 → 256/320 ch`, `192×192`) | *a medir* | *a medir* | *a medir* | *a medir* | *a medir* | *a medir* | *a medir* | *a medir* | *Pendente* |
| **M3.2** | `v12`: Cabeça enxuta em `160×160` | *a medir* | *a medir* | *a medir* | *a medir* | *a medir* | *a medir* | *a medir* | *a medir* | *Pendente* |
| **M4** | PoC `ESP-DL` nativo (Mixed INT8 + 4× INT16, `MULTI_CORE`) | **`164,2 ± 0,4 ms`** | **`-59,5%`** | `132,0 ms` (`T4`) | **`296,2 ms` (`3,38`)** | **`47,5 KB`** (`T4`) | `N/A` | `95,00%` (`T2`) | `83,06%` (`-4,44 pp`) | **GO p/ `v12` (F32→PPQ)** |

### 5.2. Perfilamento de CPU e Memória por Task (Suite **T6** — Modo Híbrido)

Preencher na execução de **M2.2 / T6** (janela de `100` inferências contínuas em `α=0.35 @ 192×192`, calculando deltas `T_fim - T_ini`):

| Task FreeRTOS | Núcleo | Prio | Stack Alocada | Stack Pico (`High-Water` livre) | Tempo CPU (`Δ ms` / 100 imgs) | `% 1 Núcleo` | Heap SRAM *(Profile)* | Heap PSRAM *(Profile)* | Observação |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :--- |
| `inference_task` | `1` | `5` | `6.144 B` *(era `8.192`)* | `2.824 B (46,0%)` / `HW 3.320 B` | `41.770,7 ms` | `49,22%` | *Camada B* | *Camada B* | TFLite Micro (`Core 1`, `M2.3`) |
| `esp_nn_worker` | `0` | `23` | `8.192 B` | `1.208 B (14,8%)` / `HW 6.984 B` | `10.712,3 ms` | `12,62%` | *Camada B* | *Camada B* | Fork-Join `esp-nn` (`Core 0`) |
| `decode_task` | `0` | `5` | `5.120 B` *(era `8.192`)* | `2.112 B (41,2%)` / `HW 3.008 B` | `13.897,2 ms` | `16,38%` | *Camada B* | *Camada B* | JPEGDEC + BoxAvg (`Core 0`, `M2.3`) |
| `httpd` | `0` | `2` | `7.168 B` *(era `10.240`)* | `2.868 B (40,0%)` / `HW 4.300 B` | `1.473,5 ms` | `1,74%` | *Camada B* | *Camada B* | HTTP / WebSocket (`Core 0`, `M2.3`) |
| `telemetry_task` | `0` | `1` | `4.096 B` | `2.320 B (56,6%)` / `HW 1.776 B` | `2,5 ms` | `0,00%` | *Camada B* | *Camada B* | Oportunista `5 s` (`Core 0`) |
| `gps_task` | `0` | `1` | `2.560 B` *(era `3.072`)* | `1.148 B (44,8%)` / `HW 1.412 B` | `13,5 ms` | `0,02%` | *Camada B* | *Camada B* | UART2 NEO-6M (`Core 0`, `M2.3`) |
| `wifi` / `tiT` | `0` / `Any` | `23`/`18` | *IDF* | `HW 3.500 B` / `HW 1.712 B` | `1.607,1` / `1.119,5 ms` | `1,89%` / `1,32%` | *Camada B* | *Camada B* | Stack Wi-Fi / lwIP |
| `IDLE0` / `IDLE1` | `0` / `1` | `0` | *IDF* | `HW 728 B` / `HW 720 B` | `56.294,4` / `42.301,7 ms` | `66,34%` / `49,85%` | `—` | `—` | Margem de ociosidade real por núcleo |

### 5.3. Checklist Rápido de Execução

- [x] **M0:** Remover `src/esp_nn_smp_worker.c`, gravar `upload` + `uploadfs` com `α=0.35 @ 192×192`, rodar **T1 + T3 + T5** (`22/12/2026`). *(Nota: `sram_min_free = 52,6 KB` no boot limpo; `30,0 KB` após hot-swap de 6 modelos em `T2`.)*
- [x] **M1.1:** Ativar `DATA_CACHE_LINE_64B`, compilar, gravar e rodar **T1 + T3** (`381,1 ms`, `-23,9 ms`, `22/12/2026`).
- [x] **M1.2:** Ativar `DATA_CACHE_64KB` (`371,9 ms`, `-33,0 ms` vs M0; `sram_min_end = 17,5 KB`, recuperado por `M1.3`).
- [x] **M1.3:** Ativar `ASSERTIONS_DISABLE` (`371,7 ms`, `-33,3 ms` vs M0; `sram_min_end = 32,2 KB` ✅, **Flash `-80 KB`**).
- [x] **M1.4:** Testar `FLASHMODE_QIO` (`371,8 ms`, ganho neutro — revertido para `DIO` por compatibilidade).
- [x] **M2.1–M2.2:** Coletar `MicroProfiler` camada-a-camada (`22/12/2026`, ver **Seção 5.4**) + implementar `GET /api/tasks` (Camada A concluída em `M0`, falta apenas rodada opcional Camada B em `[env:esp32-s3-profile]`).
- [x] **M2.3:** Redimensionar stacks com folga `>= 43%` (`+8,5 KB` SRAM interna: `sram_min_end = 40,7 KB`) e validar **T2** (`57/60 = 95,00%`, `MAE = 0,0179`, `Inf = 371,6 ms`, `Dec = 150,1 ms`, `22/12/2026`). *(Resta apenas eventual auditoria fina do decode JPEG `M2.4` e arena dedicada se desejado.)*
- [ ] **M3.4 (Baseline `v11`):** Criar `scripts/plot_class_distributions_and_extremes.py` e gerar boxplots por classe + relatório de melhores e piores casos sobre os CSVs atuais da `v11`.
- [ ] **M3.1–M3.5 (`v12`):** Treinar variantes `v12` (projeção `256/320 ch` e `160×160`) com boxplots por classe e galeria de melhores/piores casos no notebook, validar em silício com **T2 + T3 + T4 + T6**.
- [x] **M4:** Construir PoC `ESP-DL` em ambiente isolado (`[env:esp32-s3-espdl]`) e comparar ponta a ponta (`23/12/2026`: **`164,1 ms`**, **`-55,8%`** vs `M1.3+M2.3`, **`3,31 FPS`**, `65,0 KB` SRAM mín., `T2 = 95,00%` match / `93,33%` Acc — ver [11_POC_RUNTIME_ESPDL_VS_TFLM_ESP32S3.md](../05_testes_de_desempenho/11_POC_RUNTIME_ESPDL_VS_TFLM_ESP32S3.md)).

### 5.4. Ranking `MicroProfiler` — `MobileNetV2 α=0.35 @ 192×192` (**M2.1**, `22/12/2026`)

Coletado em silício com configuração **`M1.3`** (`DCACHE 64KB / LINE 64B / ASSERTIONS_DISABLE`), `65` operadores, soma interna = **`369,80 ms`**:

| Tipo de Operador | Qtd. | Tempo Total | `%` da Rede |
| :--- | :-: | :---: | :---: |
| **`CONV_2D`** | `35` | **`267,45 ms`** | **`72,32%`** |
| **`DEPTHWISE_CONV_2D`** | `17` | **`91,36 ms`** | **`24,70%`** |
| `ADD` | `10` | `8,26 ms` | `2,23%` |
| `MEAN` | `1` | `2,19 ms` | `0,59%` |
| `SOFTMAX` | `1` | `0,39 ms` | `0,10%` |
| `FULLY_CONNECTED` | `1` | `0,16 ms` | `0,04%` |

**Top-10 Camadas Mais Lentas:**

| Rank | Operador | Tempo | `%` da Rede | Papel na Rede |
| :-: | :--- | :---: | :---: | :--- |
| 1 | `OP[00]` `CONV_2D` | **`64,76 ms`** | **`17,51%`** | Stem `3×3` (`192×192 → 96×96`) |
| 2 | `OP[03]` `CONV_2D` | **`62,76 ms`** | **`16,97%`** | 1ª expansão `1×1` (`96×96`) |
| 3 | `OP[01]` `DEPTHWISE_CONV_2D` | `18,35 ms` | `4,96%` | Depthwise `3×3` (`96×96`) |
| 4 | `OP[04]` `DEPTHWISE_CONV_2D` | `16,76 ms` | `4,53%` | Depthwise `3×3` (`96→48×48`) |
| 5 | `OP[10]` `CONV_2D` | `15,54 ms` | `4,20%` | Bloco intermediário |
| 6 | `OP[06]` `CONV_2D` | `15,53 ms` | `4,20%` | Bloco intermediário |
| 7 | `OP[07]` `DEPTHWISE_CONV_2D` | `13,95 ms` | `3,77%` | Bloco intermediário |
| 8 | `OP[02]` `CONV_2D` | `12,50 ms` | `3,38%` | 1ª projeção `1×1` (`96×96`) |
| 9 | `OP[61]` `CONV_2D` | `10,18 ms` | `2,75%` | Projeção final `1280` ch (`6×6`) |
| 10 | `OP[13]` `CONV_2D` | `7,96 ms` | `2,15%` | Bloco intermediário |

> **Descoberta-chave para a `v12` (`M3`):** `OP[00]` + `OP[03]` sozinhos consomem **`127,52 ms` (`34,48%`)** e os 5 primeiros operadores (`OP[00..04]`) consomem **`175,13 ms` (`47,36%`)**. Já a projeção final `1280` ch (`OP[61]`) consome apenas **`10,18 ms` (`2,75%`)**. Reduzir a resolução de entrada (`192×192 → 160×160`) ou o custo do stem/bloco 1 terá muito mais impacto em latência do que apenas cortar a cabeça final. Tabela completa dos 65 operadores e passo a passo de reprodução em [06_GUIA_MICROPROFILER_CAMADAS_TFLM_ESP32S3.md](06_GUIA_MICROPROFILER_CAMADAS_TFLM_ESP32S3.md). Comparativo `TFLite Micro` vs. `ESP-DL` em [07_COMPARATIVO_TFLITE_MICRO_VS_ESP_DL.md](07_COMPARATIVO_TFLITE_MICRO_VS_ESP_DL.md).
>
> **Decisões registradas (`2026-12-22`):**
> - **QEMU:** focar apenas em **Docker + QEMU** (sem `k3s` por ora).
> - **Prioridade de modelo (`v12`):** otimizar **latência e acurácia** (redução de tamanho `.tflite` não é objetivo prioritário com `10 MB` LittleFS e `3,35 MB` PSRAM livres).
> - **T6 Camada B (`[env:esp32-s3-profile]`):** opcional / baixa prioridade (folga de memória já confirmada pela Camada A).
> - **Credenciais Wi-Fi:** mantidas hardcoded por decisão explícita do autor.
> - **Ordem sugerida:** executar primeiro a **Auditoria `F0`** para travar a régua científica antes da PoC **`ESP-DL` (`M4`)** e do treino **`v12` (`M3`)**.
