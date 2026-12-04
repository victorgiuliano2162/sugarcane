# Sugarcane: Classificador de Doenças em Folhas de Cana-de-Açúcar no ESP32-S3

[![ESP-IDF](https://img.shields.io/badge/ESP--IDF-v5.x-E7352C?logo=espressif&logoColor=white)](https://docs.espressif.com/projects/esp-idf/)
[![PlatformIO](https://img.shields.io/badge/PlatformIO-Compatible-orange?logo=platformio&logoColor=white)](https://platformio.org/)
[![TensorFlow Lite Micro](https://img.shields.io/badge/TFLite--Micro-INT8-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/lite/microcontrollers)
[![Hardware](https://img.shields.io/badge/Hardware-ESP32--S3--DevKitM--1-blue)](https://www.espressif.com/en/products/socs/esp32-s3)
[![Status](https://img.shields.io/badge/Status-Validado%20em%20Silício-success)]()

> Sistema Embarcado de Visão Computacional e Inteligência Artificial de Borda (Edge AI / TinyML) dedicado ao diagnóstico fitopatológico precoce e georreferenciado em canaviais, otimizado para operação em microcontroladores de baixo custo e integração como payload em veículos aéreos não tripulados (VANTs / drones agrícolas).

---

## Autoria e Identificação Institucional

Este projeto constitui o Trabalho de Conclusão de Curso (TCC) desenvolvido por:

* **Autor:** Victor Giuliano de Freitas Silva
* **Curso:** Tecnologia em Análise e Desenvolvimento de Sistemas (TADS)
* **Instituição:** Instituto Federal de Educação, Ciência e Tecnologia de Pernambuco (IFPE) — Campus Paulista
* **Contato Institucional / Acadêmico:** [email](mailto:victor.giuliano@ufpe.br)

O trabalho engloba pesquisa teórica, curadoria e auditoria criptográfica de dados, treinamento e quantização de redes neurais profundas, engenharia de compiladores e otimização de baixo nível em arquitetura computacional microcontrolada.

---

## 1. Sumário Executivo do Projeto

O projeto **Sugarcane** materializa uma solução tecnológica integral que conecta Ciência de Dados Agronômica, Engenharia de Modelos Neurais Compactos (TinyML) e Otimização de Hardware de Baixo Nível. 

A arquitetura proposta substitui paradigmas convencionais — dependentes de conectividade de rede contínua para computação em nuvem ou processadores gráficos de elevado consumo de energia (GPUs/TPUs) — por um nó microcontrolado totalmente autônomo baseado no **ESP32-S3 N16R8** (Dual-Core Xtensa LX7 a 240 MHz, 16 MB de Flash, 8 MB de Octal PSRAM operando a 80 MHz DDR, 512 KB de SRAM interna e extensões vetoriais PIE SIMD de 128 bits).

### Principais Conquistas Técnicas
* **Auditoria Anti-Leakage em 3 Camadas (`v08` → `v11`):**
  * **Ciclo 1 (`v08`, 11 classes):** Identificação e expurgo via MD5 de 747 duplicatas internas (*data leakage*) e 614 imagens com colisão cruzada de rótulos (306 pares conflitantes), sanando o colapso estatístico da função de custo.
  * **Ciclo 2 (`v11`, 6 classes):** Pipeline em 3 camadas (MD5 + prefixo + `dHash` invariante a $D_4$ + `GroupStratifiedSplit` 80/10/10) sobre 19.926 arquivos brutos, resultando em **19.086 amostras limpas** em 12.520 grupos únicos (`0%` de vazamento).
* **Paridade Matemática de Amostragem:** Implementação do pipeline de decodificação JPEG com filtro de Média de Caixa (*Box Averaging*) em 24 bits nativos (RGB8888) e tabela de consulta (*Look-Up Table* - LUT) em SRAM, garantindo equivalência exata à função `interpolation="area"` do Keras ($\text{PSNR} = \infty\text{ dB}$, $\text{Bias} = 0,00\text{ LSB}$), comprovada por **`95,00%` a `98,33%`** de concordância Top-1 entre PC (`ai_edge_litert`) e ESP32-S3 na bateria `v11`.
* **Otimização de Silício no ESP32-S3:**
  * Aceleração vetorial SIMD por meio da biblioteca `esp-nn`, com pré-alocação de *Scratch Buffers* na **SRAM interna de baixa latência** (`52 KB` Core 1 + `50 KB` Core 0, executando 100% dos 6 modelos `v11` em SRAM interna com `54,2 KB` livres mínimos).
  * Execução paralela *Dual-Core Fork-Join*, suporte a dimensões dinâmicas (`160×160`, `192×192`, `224×224`) e troca dinâmica de modelos em execução (*Hot-Swap* via comando WebSocket `select_model`).
  * Ajuste do barramento da Octal PSRAM para **80 MHz DDR** (+100% de largura de banda) e compilação em nível `-O2`.
* **Desempenho em Silício Físico (`v11` — Bateria Multi-Dataset de 7.200 Inferências, 6 Classes):**
  * **Campeão de Acurácia (`α=0.35 @ 224×224`, modelo ativo em `data/`):** **`90,28%`** Top-1 (`90,34%` F1-Macro) em `D1` (teste cego), **`94,35%`** em `D3` (*Archive*), **`552,4 ± 2,7 ms`** de inferência (`243,5 ms` decodificação, `795,9 ms` ciclo total / `1,26 FPS`), Arena de `838 KB` e teto térmico estável em `46,3°C`.
  * **Campeão de Tempo Real (`α=0.35 @ 192×192`):** **`87,50%`** Top-1 em `D1`, **`93,91%`** em `D3`, **`404,8 ± 1,0 ms`** de inferência (`139,5 ms` decodificação, `544,3 ms` ciclo total / `1,84 FPS`), Arena de `642 KB` e melhor desempenho *cross-domain* (`21,00%` em `D2-B1`) e `AUROC OOD` (`67,85%`).
* **Linha de Base Histórica (`v08` — Benchmark de 9.269 Imagens, 11 Classes):**
  * **Tempo de ciclo on-chip:** **`376,0 ms`** (`283,4 ms` inferência `160×160` + `92,6 ms` decodificação global, $\approx 2,66\text{ FPS}$).
  * **Acurácia auditada do `v08`:** **`89,82%`** (`494/550`) no lote limpo em silício; **`89,41%`** (`962/1.076`) na partição `val/`; **`82,26%`** (`5.551/6.748`) no diretório primário bruto completo e **`3,13%`** (`79/2.521`) no *Archive* (*Domain Shift*).
* **Co-Simulação Hardware-in-the-Loop (HIL) MAVLink:** Telemetria simulando voo autônomo em grade sobre talhão comercial de 50 hectares, com exportação automática de mapas de calor 2D/3D e camadas vetoriais GeoJSON para pulverização em taxa variável.
* **Monografia Acadêmica em LaTeX:** Estrutura modular em conformidade com as normas da ABNT ([tcc/](file:///home/victor/projects/sugarcane/tcc)) e artigo para publicação científica com compilação automatizada.

---

## 2. Mapa de Documentação Técnica

Toda a documentação técnica, relatórios de benchmark, estudos teóricos, planilhas CSV e mapas cartográficos está centralizada e segmentada por domínio em **[docs/README.md](docs/README.md)**:

| Pasta / Domínio | Documentos Principais | Escopo |
| :--- | :--- | :--- |
| **[`docs/01_visao_geral/`](docs/01_visao_geral/)** | [01_TIMELINE_E_HISTORICO_DA_APLICACAO.md](docs/01_visao_geral/01_TIMELINE_E_HISTORICO_DA_APLICACAO.md) • [02_REALIZACOES_E_MARCOS_DO_PROJETO.md](docs/01_visao_geral/02_REALIZACOES_E_MARCOS_DO_PROJETO.md) • [03_DOCUMENTACAO_TECNICA_E_ARQUITETURA.md](docs/01_visao_geral/03_DOCUMENTACAO_TECNICA_E_ARQUITETURA.md) • [04_GUIA_DE_USO_E_OPERACAO.md](docs/01_visao_geral/04_GUIA_DE_USO_E_OPERACAO.md) • [05_DIAGNOSTICO_PENDENCIAS_E_ROADMAP.md](docs/01_visao_geral/05_DIAGNOSTICO_PENDENCIAS_E_ROADMAP.md) | Timeline cronológica unificada, marcos de engenharia, arquitetura do firmware, guia de uso e roadmap. |
| **[`docs/02_engenharia_de_dados_e_modelos/`](docs/02_engenharia_de_dados_e_modelos/)** | [01_AUDITORIA_MD5_DATASET_E_TREINAMENTO_V08.md](docs/02_engenharia_de_dados_e_modelos/01_AUDITORIA_MD5_DATASET_E_TREINAMENTO_V08.md) • [02_ABLACAO_MULTIESCALA_E_GRAFICOS_V09.md](docs/02_engenharia_de_dados_e_modelos/02_ABLACAO_MULTIESCALA_E_GRAFICOS_V09.md) • [03_FUNDAMENTACAO_QUANTIZACAO_INT8_E_QAT.md](docs/02_engenharia_de_dados_e_modelos/03_FUNDAMENTACAO_QUANTIZACAO_INT8_E_QAT.md) • [04_ROBUSTEZ_ESTATISTICA_E_SEMENTES_ALEATORIAS.md](docs/02_engenharia_de_dados_e_modelos/04_ROBUSTEZ_ESTATISTICA_E_SEMENTES_ALEATORIAS.md) • [05_ESTUDO_MUNDO_FECHADO_E_DETECCAO_OOD.md](docs/02_engenharia_de_dados_e_modelos/05_ESTUDO_MUNDO_FECHADO_E_DETECCAO_OOD.md) • [06_ESTUDO_COMPARATIVO_VERSOES_MOBILENET_E_VIABILIDADE_ESP32S3.md](docs/02_engenharia_de_dados_e_modelos/06_ESTUDO_COMPARATIVO_VERSOES_MOBILENET_E_VIABILIDADE_ESP32S3.md) • [07_ANALISE_COMPARATIVA_TREINAMENTOS_V07_A_V10.md](docs/02_engenharia_de_dados_e_modelos/07_ANALISE_COMPARATIVA_TREINAMENTOS_V07_A_V10.md) • [08_RASTREABILIDADE_TAXONOMIA_E_IMPACTO_CODIGO_V07_A_V11.md](docs/02_engenharia_de_dados_e_modelos/08_RASTREABILIDADE_TAXONOMIA_E_IMPACTO_CODIGO_V07_A_V11.md) • [09_AVALIACAO_ESTRATEGIA_V11_E_OPORTUNIDADES_DE_MELHORIA.md](docs/02_engenharia_de_dados_e_modelos/09_AVALIACAO_ESTRATEGIA_V11_E_OPORTUNIDADES_DE_MELHORIA.md) | Auditoria MD5/`dHash`, evolução CNN (`v07`→`v11`), rastreabilidade taxonômica, teoria INT8/QAT, OOD e roadmap `v12`. |
| **[`docs/03_processamento_de_imagem/`](docs/03_processamento_de_imagem/)** | [01_ANALISE_MATEMATICA_JPEGDRAW_COR_E_AMOSTRAGEM.md](docs/03_processamento_de_imagem/01_ANALISE_MATEMATICA_JPEGDRAW_COR_E_AMOSTRAGEM.md) • [02_BENCHMARK_8_MODOS_JPEGDRAW_MODELO_V07.md](docs/03_processamento_de_imagem/02_BENCHMARK_8_MODOS_JPEGDRAW_MODELO_V07.md) • [03_BENCHMARK_8_MODOS_JPEGDRAW_MODELO_V08.md](docs/03_processamento_de_imagem/03_BENCHMARK_8_MODOS_JPEGDRAW_MODELO_V08.md) • [04_ACELERACAO_IDCT_240MHZ_E_OTIMIZACAO_BOXAVG.md](docs/03_processamento_de_imagem/04_ACELERACAO_IDCT_240MHZ_E_OTIMIZACAO_BOXAVG.md) • `dados/*.csv` | Avaliação dos 8 algoritmos `JPEGDraw()`, BoxAvg RGB8888, IDCT `1/4`–`1/2`, LUTs SRAM e planilhas CSV. |
| **[`docs/04_otimizacao_hardware_e_firmware/`](docs/04_otimizacao_hardware_e_firmware/)** | [01_OTIMIZACAO_SRAM_E_FORK_JOIN_DUAL_CORE_ESP_NN.md](docs/04_otimizacao_hardware_e_firmware/01_OTIMIZACAO_SRAM_E_FORK_JOIN_DUAL_CORE_ESP_NN.md) • [02_FASE1_PSRAM_80MHZ_BOXACC8B_REDE_E_V08.md](docs/04_otimizacao_hardware_e_firmware/02_FASE1_PSRAM_80MHZ_BOXACC8B_REDE_E_V08.md) • [03_ESPECIFICACAO_DASHBOARD_VUE3_TELEMETRIA_E_GPS.md](docs/04_otimizacao_hardware_e_firmware/03_ESPECIFICACAO_DASHBOARD_VUE3_TELEMETRIA_E_GPS.md) • [04_FASE2_HOMOLOGACAO_DASHBOARD_VUE3_E_TELEMETRIA.md](docs/04_otimizacao_hardware_e_firmware/04_FASE2_HOMOLOGACAO_DASHBOARD_VUE3_E_TELEMETRIA.md) | Scratch SRAM, Fork-Join `esp-nn`, PSRAM 80 MHz DDR, rede híbrida STA/SoftAP, mDNS e dashboard Vue 3. |
| **[`docs/05_testes_de_desempenho/`](docs/05_testes_de_desempenho/)** | [00_INDICE_E_CRONOLOGIA_DE_BENCHMARKS.md](docs/05_testes_de_desempenho/00_INDICE_E_CRONOLOGIA_DE_BENCHMARKS.md) • Relatórios `01` a `09` (`v07`, `v08` e `v11`) • `dados/*.csv` | Cronologia e relatórios de todos os benchmarks em silício físico (550, 132, 9.269 e 7.200 imagens `v11`) com dados brutos. |
| **[`docs/06_simulacao_hil_e_sig/`](docs/06_simulacao_hil_e_sig/)** | [01_CO_SIMULACAO_HIL_MAVLINK_E_MAPAS_DE_CALOR.md](docs/06_simulacao_hil_e_sig/01_CO_SIMULACAO_HIL_MAVLINK_E_MAPAS_DE_CALOR.md) • `mapas_e_dados/` | Co-simulação HIL MAVLink (55 waypoints), GeoJSON, HTML interativo Leaflet, mapas KDE PNG e CSV. |
| **[`docs/07_mapeamento_desenvolvimento_e_arquitetura/`](docs/07_mapeamento_desenvolvimento_e_arquitetura/)** | [00_INDICE_MAPEAMENTO_DO_PROJETO.md](docs/07_mapeamento_desenvolvimento_e_arquitetura/00_INDICE_MAPEAMENTO_DO_PROJETO.md) • Relatórios `01` a `05` | Histórico dos 74 commits, 10 etapas evolutivas, ADRs, inventário de módulos e maturidade. |

---

## 3. Arquitetura do Sistema e Fluxo de Execução

```mermaid
flowchart TD
    subgraph Entrada ["Ingestão de Imagem"]
        RAW["Sensor CMOS OV2640 / JPEG via WebSocket / HTTP"]
    end

    subgraph HardwareISP ["Processamento de Imagem (image_processor.cpp)"]
        DEC["JPEG IDCT Scale 1/4 ou 1/2"]
        CONV["Decodificação 24-bit Nativa (RGB8888)"]
        LUT["Amostragem Acelerada via LUT em SRAM"]
        BOX["Box Averaging (Filtro Anti-Aliasing Média de Caixa)"]
        INT8["Quantização Afim Direta: in = (pixel_u8 - 128)"]
    end

    subgraph InferenceEngine ["Motor Neural (tflite_classifier.cpp)"]
        ARENA["Tensor Arena em Octal PSRAM (até 2.432 KB)"]
        SCRATCH["Scratch Buffers SIMD em SRAM Interna (52 KB + 50 KB)"]
        SIMD["Kernels Assembly PIE 128-bit (esp-nn)"]
        DUAL["Paralelismo Dual-Core Fork-Join (Core 0 + Core 1)"]
        MODEL["MobileNetV2 INT8 (160/192/224, Hot-Swap)"]
    end

    subgraph Telemetria ["Saída e Aplicação"]
        JSON["Payload JSON: Diagnóstico, Confiança %, Latência (dec/inf/total)"]
        WEB["Dashboard Web Integrado (IP do ESP32-S3 '/')"]
        MAV["Simulação HIL MAVLink (Georreferenciamento Lat/Lon/Alt)"]
        GIS["Mapas de Infestação (GeoJSON / HTML Interativo / PNGs)"]
    end

    RAW --> DEC --> CONV --> LUT --> BOX --> INT8
    INT8 --> ARENA
    ARENA <--> SCRATCH
    ARENA --> SIMD
    SIMD <--> DUAL
    SIMD --> MODEL
    MODEL --> JSON
    JSON --> WEB
    JSON --> MAV --> GIS
```

---

## 4. Evolução dos Modelos Neurais e Cadernos Jupyter

O desenvolvimento dos classificadores neurais baseou-se em cinco gerações metodológicas estruturadas:

1. [notebooks/cane_disease_esp32s3_v07.ipynb](file:///home/victor/projects/sugarcane/notebooks/cane_disease_esp32s3_v07.ipynb):  
   * Exploração comparativa entre uma CNN customizada sequencial de 4 blocos e a MobileNetV2 $\alpha=0.35$.
   * Diagnóstico do problema da classe `smut` (acurácia restrita a 4% a 6%) decorrente de contaminação cruzada no repositório original.
2. [notebooks/cane_disease_esp32s3_v08.ipynb](file:///home/victor/projects/sugarcane/notebooks/cane_disease_esp32s3_v08.ipynb):  
   * Introdução da auditoria por MD5 e criação de particionamento estratificado sem vazamento de dados (80% treino / 20% validação).
   * Construção em grafo plano (`input_tensor=inputs`), migração da normalização para o pipeline externo `tf.data` e protocolo de treinamento em 3 fases com `BatchNormalization` congelado.
   * Binário de produção gerado: [data/model_mbnet_int8.tflite](file:///home/victor/projects/sugarcane/data/model_mbnet_int8.tflite) (624 KB).
3. [notebooks/cane_disease_esp32s3_v09.ipynb](file:///home/victor/projects/sugarcane/notebooks/cane_disease_esp32s3_v09.ipynb):  
   * **Descontinuação da CNN Customizada:** Justificada pela ausência de suporte a instruções SIMD para convoluções densas na biblioteca `esp-nn` e pelo maior consumo de memória.
   * **Estudo de Ablação Multi-Escala:** Avaliação sistemática de $\alpha = 0.35$ (~410k parâmetros), $\alpha = 0.50$ (~700k parâmetros) e $\alpha = 0.75$ (~1,38M parâmetros).
   * **Estratégias de Regularização Adaptativa:** Injeção de ruído gaussiano (simulando ruído térmico de sensor), *MixUp* na Fase 1 e 2, *Dropout* escalonado (0.30 a 0.50), regularização L2 e congelamento seletivo de 25% a 45% das camadas do extrator.
   * Modelos e arquivos de cabeçalho exportados disponíveis em [models/v9/](file:///home/victor/projects/sugarcane/models/v9/).
4. [notebooks/cane_disease_esp32s3_v10.ipynb](file:///home/victor/projects/sugarcane/notebooks/cane_disease_esp32s3_v10.ipynb):  
   * **Escalonamento Composto e 4 Fases:** Avaliação multi-resolução (`192×192` e `224×224`), `SpatialDropout2D` pré-GAP e *Clean Cooldown*.
   * Modelos e relatórios exportados disponíveis em [models/v10/](file:///home/victor/projects/sugarcane/models/v10/).
5. [notebooks/cane_disease_esp32s3_v11.ipynb](file:///home/victor/projects/sugarcane/notebooks/cane_disease_esp32s3_v11.ipynb):  
   * **Ciclo 2 (6 Classes) e Anti-Leakage em 3 Camadas:** Migração para o dataset `Sugarcane Plant Diseases Dataset` (`BacterialBlights`, `Healthy`, `Mosaic`, `RedRot`, `Rust`, `Yellow`), com limpeza por MD5 + prefixo + `dHash` (`19.086` imagens limpas em `12.520` grupos) e split `80/10/10` sem vazamento.
   * **Grade Fatorial `3 × 2` com QAT Desacoplado:** Treinamento em 4 estágios (Focal Loss + $p^{0.75}$ → *Clean Cooldown* → QAT com `CategoricalCrossentropy` e `label_smoothing=0.02`) para $\alpha \in \{0.35, 0.50, 0.75\}$ e resoluções `192×192` / `224×224`.
   * Todos os 6 binários INT8, cabeçalhos C++ e relatórios consolidados estão em [models/v11/](file:///home/victor/projects/sugarcane/models/v11/) ([RELATORIO_CONSOLIDADO_V11_6REDES.md](file:///home/victor/projects/sugarcane/models/v11/RELATORIO_CONSOLIDADO_V11_6REDES.md)), com o modelo `α=0.35 @ 224×224` implantado como binário ativo em [data/model_mbnet_int8.tflite](file:///home/victor/projects/sugarcane/data/model_mbnet_int8.tflite).

---

## 5. Relatórios de Testes e Validação em Silício

Os ensaios de desempenho foram realizados no **dispositivo físico real** (ESP32-S3 interconectado via Wi-Fi/WebSocket), com os registros documentados em relatórios técnicos e planilhas de dados:

| Relatório de Teste | Arquivo de Dados Brutos | Escopo e Principais Conclusões |
| :--- | :--- | :--- |
| [09_BENCHMARK_MULTI_DATASET_6MODELOS_V11.md](file:///home/victor/projects/sugarcane/docs/05_testes_de_desempenho/09_BENCHMARK_MULTI_DATASET_6MODELOS_V11.md) | `docs/05_testes_de_desempenho/dados/v11_*.csv` | **Bateria Multi-Dataset `v11` (7.200 inferências reais):** 6 modelos (`3α × 2 res`) avaliados em `D1`, `D2-B1..B3` e `D3`. Destaque para `α=0.35 @ 224×224` (`90,28%` `D1`, `94,35%` `D3`, `552,4 ms`) e `α=0.35 @ 192×192` (`87,50%` `D1`, `404,8 ms`). |
| [08_PARIDADE_SILICIO_PC_VS_ESP32S3_V11.md](file:///home/victor/projects/sugarcane/docs/05_testes_de_desempenho/08_PARIDADE_SILICIO_PC_VS_ESP32S3_V11.md) | `60` amostras estratificadas de `D1` | **Paridade PC (`ai_edge_litert`) ↔ ESP32-S3 (`v11`):** Concordância Top-1 de **`95,00%` a `98,33%`** nos 6 modelos e confirmação de 100% dos *workers* em SRAM interna. |
| [05_BENCHMARK_EXAUSTIVO_DATASET_COMPLETO_9269.md](file:///home/victor/projects/sugarcane/docs/05_testes_de_desempenho/05_BENCHMARK_EXAUSTIVO_DATASET_COMPLETO_9269.md) | [05_dataset_completo_9269.csv](file:///home/victor/projects/sugarcane/docs/05_testes_de_desempenho/dados/05_dataset_completo_9269.csv) | **Avaliação exaustiva de 9.269 imagens** (`v08` @ `283,4 ms`): `82,26%` (`5.551/6.748`) no primário bruto (c/ 614 colisões), `3,13%` no *Archive* (*Domain Shift*) e `92,6 ms` dec global. |
| [03_BENCHMARK_8_MODOS_JPEGDRAW_MODELO_V08.md](file:///home/victor/projects/sugarcane/docs/03_processamento_de_imagem/03_BENCHMARK_8_MODOS_JPEGDRAW_MODELO_V08.md) | [02_jpegdraw_8modos_v08_550brutas.csv](file:///home/victor/projects/sugarcane/docs/03_processamento_de_imagem/dados/02_jpegdraw_8modos_v08_550brutas.csv) | Comparativo experimental entre os 8 modos `JPEGDraw()` sob o modelo `v08` (`91,09%` limpo e `89,41%` em `val/` no Modo 7). |
| [04_BENCHMARK_PSRAM80MHZ_V08_LIMPO_550.md](file:///home/victor/projects/sugarcane/docs/05_testes_de_desempenho/04_BENCHMARK_PSRAM80MHZ_V08_LIMPO_550.md) | [04_psram80mhz_v08_limpo_550.csv](file:///home/victor/projects/sugarcane/docs/05_testes_de_desempenho/dados/04_psram80mhz_v08_limpo_550.csv) | Salto de silício da Fase 1 (`v08` em Flash + PSRAM 80 MHz DDR + `-O2` + BoxAcc 8B + `WIFI_PS_NONE`): redução de `336,3 ms` para `283,4 ms` (`-52,9 ms`) e `89,82%` nas 550 amostras limpas. |
| [02_BENCHMARK_PIPELINE_DUAL_CORE_V07_550.md](file:///home/victor/projects/sugarcane/docs/05_testes_de_desempenho/02_BENCHMARK_PIPELINE_DUAL_CORE_V07_550.md) | [02_pipeline_dual_core_v07_550.csv](file:///home/victor/projects/sugarcane/docs/05_testes_de_desempenho/dados/02_pipeline_dual_core_v07_550.csv) | Análise do Macro-Pipeline assíncrono FreeRTOS (Core 0 + Core 1) com *Double Buffering* em PSRAM (`+34%` de vazão no lote, `82,55%` `v07`). |
| [RELATORIO_COMPARATIVO_JPEGDRAW.md](file:///home/victor/projects/sugarcane/docs/03_processamento_de_imagem/02_BENCHMARK_8_MODOS_JPEGDRAW_MODELO_V07.md) | [resultado_comparativo_jpegdraw.csv](file:///home/victor/projects/sugarcane/docs/03_processamento_de_imagem/dados/01_jpegdraw_8modos_v07_550brutas.csv) | Diagnóstico do viés sistemático de truncamento (-2,90 LSB) presente no método legado RGB565. |
| [RELATORIO_DESEMPENHO.md](file:///home/victor/projects/sugarcane/docs/05_testes_de_desempenho/01_BENCHMARK_BASELINE_SINGLE_CORE_V07_550.md) | [resultado_inferencia.csv](file:///home/victor/projects/sugarcane/docs/05_testes_de_desempenho/dados/01_baseline_single_core_v07_550.csv) | Medições da linha de base inicial do modelo v07. |

---

## 6. Co-Simulação Hardware-in-the-Loop (HIL) MAVLink e Mapas SIG

Para atestar a viabilidade do sistema como carga útil de sensoriamento remoto agrícola (**Nível de Maturidade Tecnológica - TRL 6/7**), desenvolveu-se uma infraestrutura de co-simulação localizada no diretório [scripts/](file:///home/victor/projects/sugarcane/scripts/):

* **Simulador HIL MAVLink ([scripts/hil_mavlink_simulator.py](file:///home/victor/projects/sugarcane/scripts/hil_mavlink_simulator.py)):**
  * Reproduz o perfil de missão de um quadricóptero autônomo sobrevoando um talhão de 50 hectares (velocidade de 5,0 m/s a 15 metros de altitude AGL).
  * Envia pacotes MAVLink (`HEARTBEAT`, `GLOBAL_POSITION_INT`, `ATTITUDE`) via porta UDP 14550 para estações de controle em terra (QGroundControl / Mission Planner).
  * Executa a rotina operacional de parada momentânea para captura estável de imagem (*Pause-and-Classify*), transmitindo as amostras ao ESP32-S3 via WebSocket e registrando os diagnósticos georreferenciados.
* **Gerador Cartográfico de Infestação ([scripts/generate_infestation_heatmaps.py](file:///home/victor/projects/sugarcane/scripts/generate_infestation_heatmaps.py)):**
  * Processa a série temporal de telemetria e gera os produtos cartográficos arquivados em [docs/heatmaps/](file:///home/victor/projects/sugarcane/docs/06_simulacao_hil_e_sig/mapas_e_dados/):
    * `mapa_infestacao_talhao_2d.png`: Painel geral com interpolação contínua (KDE 2D) e zonas de severidade.
    * `mapa_foco_carvao_smut.png` e `mapa_foco_ferrugem_brownrust.png`: Mapas de calor temáticos para doenças de quarentena fitossanitária crítica.
    * `mapa_calor_interativo.html`: Painel interativo com base cartográfica OpenStreetMap / Leaflet.
    * `infestacao_talhao.geojson`: Camada espacial vetorial normalizada (RFC 7946 / EPSG:4326) pronta para ingestão em softwares SIG (QGIS, ArcGIS) e maquinário agrícola de aplicação variável.

---

## 7. Estrutura de Diretórios do Projeto

```text
sugarcane/
├── platformio.ini              # Configuração do PlatformIO, partições e diretivas de compilação
├── partitions.csv              # Tabela de partições do ESP32-S3 (App: 4MB, LittleFS: 10MB)
├── sdkconfig.defaults          # Parâmetros base do ESP-IDF (PSRAM 80MHz DDR, CPU a 240MHz)
├── src/                        # Código-fonte em C++ do firmware embarcado
│   ├── main.cpp                # Inicialização de subsistemas (NVS, LittleFS, Wi-Fi, Tarefas)
│   ├── image_processor.cpp/.h  # Decodificação JPEG, BoxAvg, tabelas FastLUT e rotinas de cor
│   ├── tflite_classifier.cpp/.h# Integração TFLite Micro, aceleração esp-nn SIMD e alocador
│   ├── web_server.cpp/.h       # Servidor HTTP/WebSocket com dashboard '/' e endpoint '/ws'
│   ├── wifi_setup.cpp/.h       # Configuração híbrida STA/SoftAP, NVS/Kconfig e mDNS
│   ├── gps_neo6m.cpp/.h        # Driver UART2 (RX=18, TX=17) e parser NMEA ($GxGGA)
│   └── Kconfig.projbuild       # Opções de menuconfig (Wi-Fi, pinos GPS, auth_token)
├── frontend/                   # Dashboard SPA offline em Vue.js 3 + Vite + Leaflet
├── data/                       # Arquivos gravados na partição LittleFS da memória Flash
│   ├── www/                    # Bundle estático Gzip servido pelo ESP32-S3
│   └── model_mbnet_int8.tflite # Modelo neural MobileNetV2 INT8 v11 α=0.35 @ 224×224 (617,4 KB)
├── notebooks/                  # Cadernos Jupyter de experimentação, limpeza e treino QAT
│   ├── cane_disease_esp32s3_v07.ipynb # Baseline v07
│   ├── cane_disease_esp32s3_v08.ipynb # Pipeline v08 (Auditoria MD5, Split Estratificado)
│   ├── cane_disease_esp32s3_v09.ipynb # Estudo de ablação v09 (α=0.35, 0.50 e 0.75)
│   ├── cane_disease_esp32s3_v10.ipynb # Escalonamento composto v10 (192x192 / 224x224)
│   └── cane_disease_esp32s3_v11.ipynb # Ciclo 2 (6 classes): anti-leakage 3 camadas + grade 3α×2 res QAT
├── models/                     # Modelos gerados e cabeçalhos C++ (v7 a v11)
│   ├── v7/ .. v11/             # Binários INT8, cabeçalhos e relatórios de treinamento
├── model_inference_tests/      # Scripts Python de avaliação e benchmarking no ESP32-S3
│   ├── run_evaluation.py       # Benchmark sequencial Single-Core
│   ├── run_evaluation_dualcore.py # Benchmark assíncrono Dual-Core Pipelined
│   ├── run_evaluation_espnn_sram.py # Benchmark SRAM/Fork-Join/Telemetria
│   ├── run_evaluation_all_dataset.py # Executador do stress test exaustivo (9.269 amostras)
│   ├── run_evaluation_v11_multi_dataset.py # Bateria multi-dataset v11 (6 modelos × 1.200 amostras)
│   └── run_silicon_parity_v11.py # Validação de paridade PC (ai_edge_litert) ↔ ESP32-S3 (v11)
├── scripts/                    # Scripts utilitários de inferência, frontend, HIL e geração SIG
│   ├── test_inference.py       # Validador de inferência (execução local ou via WebSocket)
│   ├── build_and_compress_frontend.py # Build Vite + compressão Gzip nível 9 para LittleFS
│   ├── hil_mavlink_simulator.py# Emulador de voo e telemetria HIL via protocolo MAVLink
│   └── generate_infestation_heatmaps.py # Gerador de mapas de calor e dados GeoJSON
├── docs/                       # Documentação consolidada, relatórios e CSVs (ver docs/README.md)
│   ├── README.md               # Índice central navegável de toda a documentação
│   ├── 01_visao_geral/         # Timeline unificada, realizações, doc técnica, guia de uso e roadmap
│   ├── 02_engenharia_de_dados_e_modelos/ # Auditoria MD5, ablação v09, teoria INT8, seeds e OOD
│   ├── 03_processamento_de_imagem/ # Análise e benchmarks dos 8 modos JPEGDraw, IDCT + dados/*.csv
│   ├── 04_otimizacao_hardware_e_firmware/ # SRAM/Fork-Join esp-nn, Fase 1, SPA Vue 3 e Fase 2
│   ├── 05_testes_de_desempenho/# Relatórios de benchmarks em silício (01 a 09) + dados/*.csv
│   ├── 06_simulacao_hil_e_sig/ # Co-simulação HIL MAVLink + mapas_e_dados/ (GeoJSON, HTML, PNG, CSV)
│   └── 07_mapeamento_desenvolvimento_e_arquitetura/ # Histórico de commits, ADRs, módulos e maturidade
└── tcc/                        # Monografia de Graduação em LaTeX (Normas ABNT / IFPE)
    ├── main.tex / main_standalone.tex # Arquivos-fonte mestres
    ├── config.tex / referencias.bib   # Configurações tipográficas e referências bibliográficas
    └── capitulos/              # Capítulos textuais (Introdução, Metodologia, Resultados, etc.)
```

---

## 8. Procedimentos de Execução

Orientações detalhadas de bancada podem ser consultadas em [GUIA_DE_USO.md](file:///home/victor/projects/sugarcane/docs/01_visao_geral/04_GUIA_DE_USO_E_OPERACAO.md). Os passos operacionais essenciais são descritos a seguir:

### Compilação e Gravação do Firmware (PlatformIO)
```bash
# Compilação do firmware sob as configurações do ESP-IDF
pio run

# Gravação do binário principal na memória Flash do microcontrolador
pio run --target upload

# Gravação da imagem LittleFS contendo o modelo neural TFLite
pio run --target uploadfs

# Abertura do terminal serial de depuração
pio device monitor -b 115200
```

### Interface de Diagnóstico Web
Ao estabelecer conexão Wi-Fi, o dispositivo expõe seu endereço IP local (por exemplo, `http://192.168.1.19/`). O painel integrado permite o envio de imagens via navegador e a inspeção das latências de decodificação e classificação.

### Teste de Inferência via Linha de Comando
```bash
# Execução de inferência direta no ESP32-S3 via WebSocket:
python scripts/test_inference.py caminho/para/amostra.jpg --esp32 192.168.1.19
```

### Execução da Simulação HIL e Geração Cartográfica
```bash
# 1. Início da missão simulada com transmissão em tempo real ao dispositivo:
python scripts/hil_mavlink_simulator.py --esp32 192.168.1.19 --speed 10.0

# 2. Processamento dos dados georreferenciados e geração dos mapas:
python scripts/generate_infestation_heatmaps.py
```

---

## 9. Produção Acadêmica e Trabalho de Conclusão de Curso (TCC)

Todo o arcabouço metodológico, modelagem matemática e resultados empíricos estão consolidados na monografia mantida no diretório [tcc/](file:///home/victor/projects/sugarcane/tcc):
* **Monografia Acadêmica Completa:** [tcc/main_standalone.pdf](file:///home/victor/projects/sugarcane/tcc/main_standalone.pdf) (Documento estruturado conforme as normas da ABNT).
* **Artigo Científico:** [tcc/artigo_ifpe.pdf](file:///home/victor/projects/sugarcane/tcc/artigo_ifpe.pdf) (Síntese no formato padrão de periódicos e conferências).
* **Capítulos Estruturantes:**
  1. [tcc/capitulos/01_introducao.tex](tcc/capitulos/01_introducao.tex): Contextualização socioeconômica da agroindústria sucroalcooleira e objetivos.
  2. [tcc/capitulos/02_fundamentacao_teorica.tex](tcc/capitulos/02_fundamentacao_teorica.tex): Convoluções separáveis, quantização INT8, TinyML e arquitetura ESP32-S3.
  3. [tcc/capitulos/03_metodologia.tex](tcc/capitulos/03_metodologia.tex): Auditoria criptográfica, decodificador com BoxAvg e protocolo HIL.
  4. [tcc/capitulos/04_resultados_e_discussoes.tex](tcc/capitulos/04_resultados_e_discussoes.tex): Análise de desempenho em 9.269 imagens, tempos on-chip e matrizes de confusão.
  5. [tcc/capitulos/05_conclusao.tex](tcc/capitulos/05_conclusao.tex): Considerações finais, diagnóstico de Deslocamento de Domínio e trabalhos futuros.

---

## 10. Referência e Citação

Este trabalho é disponibilizado sob os termos da Licença MIT para os códigos-fonte e materiais associados. Para citação formal:

```bibtex
@monography{silva2026sugarcane,
  author    = {Silva, Victor Giuliano de Freitas},
  title     = {Classificador Inteligente de Doenças da Cana-de-Açúcar Embarcado em Microcontrolador ESP32-S3 com TinyML e Aceleração Vetorial SIMD},
  school    = {Instituto Federal de Educação, Ciência e Tecnologia de Pernambuco (IFPE) --- Campus Paulista},
  year      = {2026},
  address   = {Paulista, PE, Brasil},
  type      = {Trabalho de Conclusão de Curso (Tecnologia em Análise e Desenvolvimento de Sistemas)}
}
```
