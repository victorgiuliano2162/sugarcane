# Índice Central da Documentação — Projeto Sugarcane (ESP32-S3)

Este diretório concentra toda a documentação técnica, relatórios de benchmark, estudos teóricos, análises de processamento de imagem, planilhas CSV de resultados e artefatos cartográficos (SIG/HIL) do projeto **Sugarcane**, segmentados por domínio e ordenados cronológica/logicamente.

---

## Estrutura de Pastas

| Pasta | Escopo |
| :--- | :--- |
| **[`01_visao_geral/`](01_visao_geral/)** | Timeline unificada, mapa de realizações, documentação arquitetural, guia de uso e roadmap. |
| **[`02_engenharia_de_dados_e_modelos/`](02_engenharia_de_dados_e_modelos/)** | Auditoria criptográfica MD5, ablação multi-escala `v09`, fundamentação da quantização INT8, robustez estatística e estudo OOD. |
| **[`03_processamento_de_imagem/`](03_processamento_de_imagem/)** | Análise matemática e benchmarks comparativos dos 8 modos `JPEGDraw()`, aceleração IDCT a 240 MHz, BoxAvg e respectivos CSVs em `dados/`. |
| **[`04_otimizacao_hardware_e_firmware/`](04_otimizacao_hardware_e_firmware/)** | Engenharia de baixo nível no ESP32-S3: SRAM interna, Fork-Join `esp-nn`, PSRAM 80 MHz DDR, rede híbrida e dashboard Vue.js 3. |
| **[`05_testes_de_desempenho/`](05_testes_de_desempenho/)** | Cronologia e relatórios de todos os benchmarks executados no hardware físico ESP32-S3, com dados brutos em `dados/`. |
| **[`06_simulacao_hil_e_sig/`](06_simulacao_hil_e_sig/)** | Co-simulação Hardware-in-the-Loop (HIL) MAVLink e produtos cartográficos (GeoJSON, HTML interativo, PNGs KDE e CSV) em `mapas_e_dados/`. |
| **[`07_mapeamento_desenvolvimento_e_arquitetura/`](07_mapeamento_desenvolvimento_e_arquitetura/)** | Mapeamento integral dos **88 commits** (até `952da03` + working tree `v11`), etapas evolutivas, viradas de arquitetura, módulos e maturidade atual. |

---

## 1. Visão Geral, Arquitetura e Planejamento (`01_visao_geral/`)

| # | Documento | Descrição |
| :-: | :--- | :--- |
| 01 | [01_TIMELINE_E_HISTORICO_DA_APLICACAO.md](01_visao_geral/01_TIMELINE_E_HISTORICO_DA_APLICACAO.md) | **Linha do tempo mestre** unificando histórico Git, trocas de CNN, algoritmos de imagem, firmware, testes e auditoria documental. |
| 02 | [02_REALIZACOES_E_MARCOS_DO_PROJETO.md](01_visao_geral/02_REALIZACOES_E_MARCOS_DO_PROJETO.md) | Mapeamento exaustivo de esforço, conquistas de engenharia e tabela evolutiva de métricas. |
| 03 | [03_DOCUMENTACAO_TECNICA_E_ARQUITETURA.md](01_visao_geral/03_DOCUMENTACAO_TECNICA_E_ARQUITETURA.md) | Especificação completa do firmware C++, FreeRTOS, hierarquia SRAM/PSRAM, WebSocket e LittleFS. |
| 04 | [04_GUIA_DE_USO_E_OPERACAO.md](01_visao_geral/04_GUIA_DE_USO_E_OPERACAO.md) | Manual prático de build, `uploadfs`, modos Wi-Fi (STA/SoftAP/mDNS), dashboard Vue 3 e WebSocket. |
| 05 | [05_DIAGNOSTICO_PENDENCIAS_E_ROADMAP.md](01_visao_geral/05_DIAGNOSTICO_PENDENCIAS_E_ROADMAP.md) | Diagnóstico de pendências (P1–P6), oportunidades (O1–O5) e tarefas futuras pós-TCC (TF1). |

---

## 2. Engenharia de Dados, CNNs e Fundamentação Teórica (`02_engenharia_de_dados_e_modelos/`)

| # | Documento | Descrição |
| :-: | :--- | :--- |
| 01 | [01_AUDITORIA_MD5_DATASET_E_TREINAMENTO_V08.md](02_engenharia_de_dados_e_modelos/01_AUDITORIA_MD5_DATASET_E_TREINAMENTO_V08.md) | Auditoria criptográfica de 6.748 imagens (747 duplicatas + 614 colisões cruzadas) e arquitetura do treino `v08`. |
| 02 | [02_ABLACAO_MULTIESCALA_E_GRAFICOS_V09.md](02_engenharia_de_dados_e_modelos/02_ABLACAO_MULTIESCALA_E_GRAFICOS_V09.md) | Guia dos 6 painéis analíticos do estudo de ablação MobileNetV2 ($\alpha \in \{0.35, 0.50, 0.75\}$) no `v09`. |
| 03 | [03_FUNDAMENTACAO_QUANTIZACAO_INT8_E_QAT.md](02_engenharia_de_dados_e_modelos/03_FUNDAMENTACAO_QUANTIZACAO_INT8_E_QAT.md) | Base científica (12 referências): *Flat Minima*, MDL, *Information Bottleneck*, QAT/STE e regularização implícita. |
| 04 | [04_ROBUSTEZ_ESTATISTICA_E_SEMENTES_ALEATORIAS.md](02_engenharia_de_dados_e_modelos/04_ROBUSTEZ_ESTATISTICA_E_SEMENTES_ALEATORIAS.md) | Análise de variância estocástica, impacto de sementes aleatórias, $\text{IC}_{95\%}$ e protocolo *Multi-Seed*. |
| 05 | [05_ESTUDO_MUNDO_FECHADO_E_DETECCAO_OOD.md](02_engenharia_de_dados_e_modelos/05_ESTUDO_MUNDO_FECHADO_E_DETECCAO_OOD.md) | Estudo de vulnerabilidade OOD (não-cana) e estratégias de mitigação (pré-filtro ExG, 12ª classe e thresholding). |
| 06 | [06_ESTUDO_COMPARATIVO_VERSOES_MOBILENET_E_VIABILIDADE_ESP32S3.md](02_engenharia_de_dados_e_modelos/06_ESTUDO_COMPARATIVO_VERSOES_MOBILENET_E_VIABILIDADE_ESP32S3.md) | Estudo comparativo das versões da MobileNet (V1–V4, esclarecimento "V5") e análise de viabilidade no ESP32-S3. |
| 07 | [07_ANALISE_COMPARATIVA_TREINAMENTOS_V07_A_V10.md](02_engenharia_de_dados_e_modelos/07_ANALISE_COMPARATIVA_TREINAMENTOS_V07_A_V10.md) | Análise comparativa consolidada dos treinamentos `v07` a `v10` (métricas Float32/Int8, recall por classe e co-design). |
| 08 | [08_RASTREABILIDADE_TAXONOMIA_E_IMPACTO_CODIGO_V07_A_V11.md](02_engenharia_de_dados_e_modelos/08_RASTREABILIDADE_TAXONOMIA_E_IMPACTO_CODIGO_V07_A_V11.md) | Rastreabilidade da taxonomia `v07`→`v11` (11→6 classes) e impacto no firmware, frontend e scripts. |
| 09 | [09_AVALIACAO_ESTRATEGIA_V11_E_OPORTUNIDADES_DE_MELHORIA.md](02_engenharia_de_dados_e_modelos/09_AVALIACAO_ESTRATEGIA_V11_E_OPORTUNIDADES_DE_MELHORIA.md) | Auditoria da estratégia `v11`, diagnóstico do `D2-B1`/`AUROC OOD` e roadmap priorizado `v12`. |
| 10 | [10_AUDITORIA_CRUZADA_DATASETS_F0_D1_D2_D3.md](02_engenharia_de_dados_e_modelos/10_AUDITORIA_CRUZADA_DATASETS_F0_D1_D2_D3.md) | Auditoria `F0` (`29.195` imgs): prova forense `D3 ⊂ D1` (`100%` `d≤4`), inspeção visual `D2-B1` e `AUROC OOD`/`ECE` desagregados. |

---

## 3. Processamento de Imagem e Avaliação de Algoritmos (`03_processamento_de_imagem/`)

| # | Documento / Dados | Descrição |
| :-: | :--- | :--- |
| 01 | [01_ANALISE_MATEMATICA_JPEGDRAW_COR_E_AMOSTRAGEM.md](03_processamento_de_imagem/01_ANALISE_MATEMATICA_JPEGDRAW_COR_E_AMOSTRAGEM.md) | Prova matemática do viés DC (`-2,90 LSB`), violação de Nyquist e comparação das 8 variantes de `JPEGDraw()`. |
| 02 | [02_BENCHMARK_8_MODOS_JPEGDRAW_MODELO_V07.md](03_processamento_de_imagem/02_BENCHMARK_8_MODOS_JPEGDRAW_MODELO_V07.md) | Avaliação comparativa dos 8 modos `JPEGDraw()` sobre o modelo `v07` (4.400 inferências). |
| 03 | [03_BENCHMARK_8_MODOS_JPEGDRAW_MODELO_V08.md](03_processamento_de_imagem/03_BENCHMARK_8_MODOS_JPEGDRAW_MODELO_V08.md) | Avaliação cruzada dos 8 modos sobre o modelo `v08` (13.104 inferências; vitória do Modo 7 com `91,09%` limpo / `89,41%` `val/`). |
| 04 | [04_ACELERACAO_IDCT_240MHZ_E_OTIMIZACAO_BOXAVG.md](03_processamento_de_imagem/04_ACELERACAO_IDCT_240MHZ_E_OTIMIZACAO_BOXAVG.md) | Aceleração via IDCT `1/4` e `1/2`, clock a 240 MHz e otimização `iWidthUsed` / BoxAvg. |
| CSV | [`dados/01_jpegdraw_8modos_v07_550brutas.csv`](03_processamento_de_imagem/dados/01_jpegdraw_8modos_v07_550brutas.csv) | Dados brutos das 4.400 inferências no modelo `v07`. |
| CSV | [`dados/02_jpegdraw_8modos_v08_550brutas.csv`](03_processamento_de_imagem/dados/02_jpegdraw_8modos_v08_550brutas.csv) | Dados brutos das 4.400 inferências no modelo `v08` (lote bruto). |
| CSV | [`dados/03_jpegdraw_8modos_v08_550limpas.csv`](03_processamento_de_imagem/dados/03_jpegdraw_8modos_v08_550limpas.csv) | Dados brutos das 4.400 inferências no modelo `v08` (lote limpo MD5). |

---

## 4. Otimização de Hardware, Firmware e Dashboard Web (`04_otimizacao_hardware_e_firmware/`)

| # | Documento | Descrição |
| :-: | :--- | :--- |
| 01 | [01_OTIMIZACAO_SRAM_E_FORK_JOIN_DUAL_CORE_ESP_NN.md](04_otimizacao_hardware_e_firmware/01_OTIMIZACAO_SRAM_E_FORK_JOIN_DUAL_CORE_ESP_NN.md) | Scratch buffers em SRAM interna (`48 KB` + `25 KB`), patch Stem $3\times3$, `SKIP_NUDGE` e paralelismo Fork-Join `esp-nn`. |
| 02 | [02_FASE1_PSRAM_80MHZ_BOXACC8B_REDE_E_V08.md](04_otimizacao_hardware_e_firmware/02_FASE1_PSRAM_80MHZ_BOXACC8B_REDE_E_V08.md) | Relatório da Fase 1: `uploadfs` do `v08`, Octal PSRAM @ 80 MHz DDR, `-O2`, `BoxAccumulator` 8 B e `WIFI_PS_NONE`. |
| 03 | [03_ESPECIFICACAO_DASHBOARD_VUE3_TELEMETRIA_E_GPS.md](04_otimizacao_hardware_e_firmware/03_ESPECIFICACAO_DASHBOARD_VUE3_TELEMETRIA_E_GPS.md) | Especificação da SPA Vue.js 3 offline, rede híbrida STA/SoftAP, mDNS, telemetria 1 Hz, CSV e driver GPS NEO-6M. |
| 04 | [04_FASE2_HOMOLOGACAO_DASHBOARD_VUE3_E_TELEMETRIA.md](04_otimizacao_hardware_e_firmware/04_FASE2_HOMOLOGACAO_DASHBOARD_VUE3_E_TELEMETRIA.md) | Homologação em silício da Fase 2: assets Gzip (`89,1 KB`), sensor térmico, `/storage/inspections.csv` e mutex `s_ws_mutex`. |
| 05 | [05_PLANO_ACELERACAO_INFERENCIA_V11_ESP32S3.md](04_otimizacao_hardware_e_firmware/05_PLANO_ACELERACAO_INFERENCIA_V11_ESP32S3.md) | Registro do experimento SMP, decisão arquitetural (`α=0.35@192`) e plano de aceleração em 5 marcos (`M0`–`M4`) com protocolos `T1`–`T6`. |
| 06 | [06_GUIA_MICROPROFILER_CAMADAS_TFLM_ESP32S3.md](04_otimizacao_hardware_e_firmware/06_GUIA_MICROPROFILER_CAMADAS_TFLM_ESP32S3.md) | Guia reprodutível do `MicroProfiler` (`#ifdef ENABLE_TFLM_PROFILER` + `ai_edge_litert`) e tabela completa dos 65 operadores cruzados com *shapes*. |
| 07 | [07_COMPARATIVO_TFLITE_MICRO_VS_ESP_DL.md](04_otimizacao_hardware_e_firmware/07_COMPARATIVO_TFLITE_MICRO_VS_ESP_DL.md) | Comparativo arquitetural `TFLite Micro + esp-nn` vs. `ESP-DL` (ferramentas, prós/contras, Go/No-Go e roteiro da PoC `M4`). |

---

## 5. Testes de Desempenho em Hardware Físico (`05_testes_de_desempenho/`)

| # | Relatório | Planilha CSV Correspondente | Escopo |
| :-: | :--- | :--- | :--- |
| 00 | [00_INDICE_E_CRONOLOGIA_DE_BENCHMARKS.md](05_testes_de_desempenho/00_INDICE_E_CRONOLOGIA_DE_BENCHMARKS.md) | — | Mapa cronológico consolidado de todos os ensaios de inferência. |
| 01 | [01_BENCHMARK_BASELINE_SINGLE_CORE_V07_550.md](05_testes_de_desempenho/01_BENCHMARK_BASELINE_SINGLE_CORE_V07_550.md) | [`dados/01_baseline_single_core_v07_550.csv`](05_testes_de_desempenho/dados/01_baseline_single_core_v07_550.csv) | Baseline Single-Core Sequencial (`v07`, 550 brutas). |
| 02 | [02_BENCHMARK_PIPELINE_DUAL_CORE_V07_550.md](05_testes_de_desempenho/02_BENCHMARK_PIPELINE_DUAL_CORE_V07_550.md) | [`dados/02_pipeline_dual_core_v07_550.csv`](05_testes_de_desempenho/dados/02_pipeline_dual_core_v07_550.csv) | Pipeline Assíncrono Dual-Core (`v07`, 550 brutas). |
| 03 | [03_BENCHMARK_SRAM_FORK_JOIN_240MHZ_BRUTO_550.md](05_testes_de_desempenho/03_BENCHMARK_SRAM_FORK_JOIN_240MHZ_BRUTO_550.md) | [`dados/03_sram_fork_join_240mhz_bruto_550.csv`](05_testes_de_desempenho/dados/03_sram_fork_join_240mhz_bruto_550.csv) | SRAM + Fork-Join + 240 MHz + IDCT (550 brutas). |
| 04 | [04_BENCHMARK_PSRAM80MHZ_V08_LIMPO_550.md](05_testes_de_desempenho/04_BENCHMARK_PSRAM80MHZ_V08_LIMPO_550.md) | [`dados/04_psram80mhz_v08_limpo_550.csv`](05_testes_de_desempenho/dados/04_psram80mhz_v08_limpo_550.csv) | `v08` + PSRAM 80 MHz + `-O2` + BoxAcc 8B (550 limpas). |
| 05 | [05_BENCHMARK_EXAUSTIVO_DATASET_COMPLETO_9269.md](05_testes_de_desempenho/05_BENCHMARK_EXAUSTIVO_DATASET_COMPLETO_9269.md) | [`dados/05_dataset_completo_9269.csv`](05_testes_de_desempenho/dados/05_dataset_completo_9269.csv) | Stress test de 9.269 imagens (6.748 primárias + 2.521 Archive / *Domain Shift*). |
| 06 | [06_BENCHMARK_HOMOLOGACAO_FASE2_TELEMETRIA_132.md](05_testes_de_desempenho/06_BENCHMARK_HOMOLOGACAO_FASE2_TELEMETRIA_132.md) | [`dados/06_homologacao_fase2_telemetria_132.csv`](05_testes_de_desempenho/dados/06_homologacao_fase2_telemetria_132.csv) | Homologação Fase 2 com SPA Vue 3 e telemetria 1 Hz concorrente (132 amostras). |
| 07 | [07_PLANO_BATERIA_MULTI_DATASET_6MODELOS_V11.md](05_testes_de_desempenho/07_PLANO_BATERIA_MULTI_DATASET_6MODELOS_V11.md) | — | Protocolo experimental da bateria multi-dataset (`D1`/`D2`/`D3`) para os 6 modelos `v11`. |
| 08 | [08_PARIDADE_SILICIO_PC_VS_ESP32S3_V11.md](05_testes_de_desempenho/08_PARIDADE_SILICIO_PC_VS_ESP32S3_V11.md) | — | Paridade numérica PC (`ai_edge_litert`) ↔ silício ESP32-S3 nos 6 modelos `v11` (60 imgs). |
| 09 | [09_BENCHMARK_MULTI_DATASET_6MODELOS_V11.md](05_testes_de_desempenho/09_BENCHMARK_MULTI_DATASET_6MODELOS_V11.md) | `dados/v11_0*_P1.csv` | Benchmark consolidado em silício (`P1`, `7.200` inferências reais em 6 modelos `v11`). |
| 10 | [10_PLANO_TESTES_EM_LOTE_QEMU_ESP32S3.md](05_testes_de_desempenho/10_PLANO_TESTES_EM_LOTE_QEMU_ESP32S3.md) | — | Plano de execução em lote via QEMU (Docker). |
| 11 | [11_POC_RUNTIME_ESPDL_VS_TFLM_ESP32S3.md](05_testes_de_desempenho/11_POC_RUNTIME_ESPDL_VS_TFLM_ESP32S3.md) | `models/v11/espdl/` | PoC **`ESP-DL` (`M4`)** em silício: **`164,1 ms` (`2,26×`)**, `3,31 FPS`, `93,33%` em `T2` e registro completo dos 4 incidentes. |
| M12 | [RELATORIO_EXTREMOS_E_BOXPLOTS.md](05_testes_de_desempenho/graficos_v11_baseline/RELATORIO_EXTREMOS_E_BOXPLOTS.md) | `graficos_v11_baseline/` | Boxplots por classe, quantis `P0..P100`, erros `conf ≥ 0,80` e *worst-class* (`v11`). |

---

## 6. Co-Simulação HIL MAVLink e Mapas SIG (`06_simulacao_hil_e_sig/`)

| # | Documento / Artefato | Descrição |
| :-: | :--- | :--- |
| 01 | [01_CO_SIMULACAO_HIL_MAVLINK_E_MAPAS_DE_CALOR.md](06_simulacao_hil_e_sig/01_CO_SIMULACAO_HIL_MAVLINK_E_MAPAS_DE_CALOR.md) | Arquitetura *Pause-and-Classify* MAVLink v2, resultados da missão de 55 waypoints e guia QGIS. |
| SIG | [`mapas_e_dados/missao_hil_georreferenciada.csv`](06_simulacao_hil_e_sig/mapas_e_dados/missao_hil_georreferenciada.csv) | Série temporal georreferenciada dos 55 waypoints. |
| SIG | [`mapas_e_dados/infestacao_talhao.geojson`](06_simulacao_hil_e_sig/mapas_e_dados/infestacao_talhao.geojson) | Camada vetorial GeoJSON (RFC 7946 / EPSG:4326) para QGIS/ArcGIS. |
| SIG | [`mapas_e_dados/mapa_calor_interativo.html`](06_simulacao_hil_e_sig/mapas_e_dados/mapa_calor_interativo.html) | Dashboard Web GIS interativo (Leaflet / Folium). |
| IMG | [`mapas_e_dados/`](06_simulacao_hil_e_sig/mapas_e_dados/) | Painéis KDE 2D estáticos (`mapa_infestacao_talhao_2d.png`, `mapa_foco_carvao_smut.png`, `mapa_foco_ferrugem_brownrust.png`). |

---

## 7. Mapeamento de Desenvolvimento, Execução e Viradas de Arquitetura (`07_mapeamento_desenvolvimento_e_arquitetura/`)

| # | Documento | Descrição |
| :-: | :--- | :--- |
| 00 | [00_INDICE_MAPEAMENTO_DO_PROJETO.md](07_mapeamento_desenvolvimento_e_arquitetura/00_INDICE_MAPEAMENTO_DO_PROJETO.md) | Índice mestre da série, fluxo de leitura por perfil e resumo quantitativo ponta a ponta. |
| 01 | [01_ETAPAS_DE_DESENVOLVIMENTO_E_HISTORICO_DE_COMMITS.md](07_mapeamento_desenvolvimento_e_arquitetura/01_ETAPAS_DE_DESENVOLVIMENTO_E_HISTORICO_DE_COMMITS.md) | Mapeamento integral dos 74 commits (até `130f981`) em 10 etapas evolutivas (`06/11` a `23/11`), reversões e lições operacionais. |
| 02 | [02_VIRADAS_DE_ARQUITETURA_E_DECISOES_TECNICAS.md](07_mapeamento_desenvolvimento_e_arquitetura/02_VIRADAS_DE_ARQUITETURA_E_DECISOES_TECNICAS.md) | 10 viradas de arquitetura (ADRs) com problema, causa raiz, decisão, impacto e tabela das 6 gerações. |
| 03 | [03_MAPA_DE_IMPLEMENTACAO_E_MODULOS.md](07_mapeamento_desenvolvimento_e_arquitetura/03_MAPA_DE_IMPLEMENTACAO_E_MODULOS.md) | Inventário técnico de `src/`, `managed_components/`, tasks FreeRTOS, mapa de memória, `frontend/`, `scripts/` e `notebooks/`. |
| 04 | [04_PONTOS_DE_EXECUCAO_E_FLUXOS_OPERACIONAIS.md](07_mapeamento_desenvolvimento_e_arquitetura/04_PONTOS_DE_EXECUCAO_E_FLUXOS_OPERACIONAIS.md) | Sequência de boot (`app_main`), fluxo WS/FreeRTOS, catálogo de rotas HTTP/WS JSON e comandos de execução. |
| 05 | [05_ESTADO_ATUAL_LACUNAS_E_MATURIDADE.md](07_mapeamento_desenvolvimento_e_arquitetura/05_ESTADO_ATUAL_LACUNAS_E_MATURIDADE.md) | Matriz de maturidade atualizada (`v11`, 88 commits + working tree), pendências operacionais e roadmap. |

---

## 8. Documentos de Auditoria, Planejamento e Escopo do TCC

| Documento | Escopo |
| :--- | :--- |
| [gap-analysis.md](gap-analysis.md) | Análise histórica de lacunas (pré-`v11`). |
| [implementation-plan.md](implementation-plan.md) | Plano de implementação das correções de `23/11`. |
| [new_dataset.md](new_dataset.md) | Especificação do novo dataset de 6 classes (`v11`). |
| [PLANO_DE_CORRECAO_AUDITORIA.md](PLANO_DE_CORRECAO_AUDITORIA.md) | Plano de correções da auditoria documental/experimental (`M2–M5`). |
| [PLANO_ANALISE_E_INTERVENCAO_REPOSITORIO.md](PLANO_ANALISE_E_INTERVENCAO_REPOSITORIO.md) | Plano de varredura sistêmica por ondas (`HEAD: 952da03`). |
| [PLANO_PROXIMAS_ETAPAS_POS_AUDITORIA.md](PLANO_PROXIMAS_ETAPAS_POS_AUDITORIA.md) | Roteiro mestre pós-auditoria (Etapas 0 a 7: Git, auditoria F0, QEMU/k3s, M0–M2 em silício, treino v12, ESP-DL e TCC). |
| [RELATORIO_DIAGNOSTICO_VARREDURA_REPOSITORIO.md](RELATORIO_DIAGNOSTICO_VARREDURA_REPOSITORIO.md) | Diagnóstico consolidado da varredura de `2026-12-03` (`P0`–`P2`). |

> **Escopo Editorial do TCC (`tcc/`):** Os manuscritos atuais (`artigo_ifpe.pdf`, `main_standalone.pdf` e `artigo_sugarcane_ars.pdf`) encontram-se no ciclo experimental **`v08`** (11 classes, `160×160`) com `0` citações indefinidas. **Decisão registrada em `2026-12-18`:** planejar uma seção ou apêndice cobrindo o ciclo **`v11`** em uma etapa posterior (sem alterar os `.tex` agora).
