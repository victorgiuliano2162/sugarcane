# Plano de Correção Detalhado da Auditoria Documental e Experimental — Projeto Sugarcane (ESP32-S3)

**Data de Consolidação:** 27/11/2026  
**Commit Base Auditado:** `130f981` (74º commit na branch `master`)  
**Status:** Concluído (M1–M6 executados e auditados; `tcc/academic_paper_ars/` e `models/v7..v10` versionados; rotação de senha Wi-Fi confirmada)  
**Escopo:** Correção integral de scripts geradores, relatórios de benchmark, documentação de engenharia/hardware, estudos teóricos, guias operacionais e produção acadêmica (`tcc/`), sem execução automática de alterações até aprovação explícita do autor.

---

## 1. Sumário Executivo e Estratégia de Execução

A auditoria forense cruzada entre os **74 commits do Git**, os **binários `.tflite`**, as **planilhas CSV brutas**, o **código-fonte em C++/Python/Vue** e os **documentos Markdown/LaTeX** identificou inconsistências em cinco frentes principais:
1. **Comparações entre datasets distintos sem contextualização** (`550 brutas` vs. `550 limpas` vs. `132 limpas` vs. `6.748 brutas` vs. `1.076 val/`), além da fusão indevida entre métricas do Teste 5B (`v07` @ 336,1 ms, `92,43%`) e do Teste 7 (`v08` @ 283,4 ms, `82,26%`).
2. **Erros de identificação de modelo e arquitetura:** atribuição falsa de `MobileNetV3Small` ao binário de produção (`MobileNetV2 α=0,35`), marcação do Teste 5A como `v08` quando a Flash ainda executava `v07`, e descrição de cabeças *Dual-Pooling* / `LUT Q16` inexistentes no código real.
3. **Bugs nos scripts geradores de relatório e CLI** (fração impossível `454/132`, comparação de tempo de lote de 132 fotos contra 550 fotos, ausência de filtro WebSocket de telemetria em `run_evaluation_all_dataset.py` e flags inválidas `--url`/`--use-clean` na documentação).
4. **Defasagens de hardware e segurança operacional** (pinos UART invertidos para o GPS NEO-6M, `BoxAccumulator` documentado com 400 KB em vez de 200 KB, instruções antigas de senha Wi-Fi e código C++ de pré-filtro OOD usando `uint8_t` sobre tensor `int8_t`).
5. **Divergências nos textos acadêmicos (`tcc/`) e links quebrados** (`error.txt`, `include/image_processor.h`, `client.html`).

A ordem de execução foi estruturada em **6 Marcos Sequenciais (`M1` → `M6`)** e **22 Etapas Individualizadas (`E1.1` → `E6.3`)** para evitar retrabalho: primeiro corrigem-se os **scripts geradores (`M1`)**, depois os **relatórios primários (`M2`)**, seguidos por **hardware/operação (`M3`)**, **dados/teoria (`M4`)**, **documentos consolidadores e `README.md` (`M5`)**, encerrando na **produção acadêmica LaTeX e higiene Git (`M6`)**.

---

## 2. Tabela de Referência da Verdade (*Ground Truth* Auditado)

Esta seção centraliza os fatos verificados nos binários, código-fonte e CSVs que devem servir como referência única durante a execução de todas as etapas.

### 2.1. Identidade Real dos Modelos `.tflite` e Notebooks

| Versão / Artefato | Arquitetura Real (FlatBuffer + Código) | Tamanho / MD5 | Dataset e Treino Reais | Status no Hardware ESP32-S3 |
| :--- | :--- | :---: | :--- | :--- |
| **`v07`** (`998e504`) | **MobileNetV2 ($\alpha=0,35$)**, grafo *flat*, entrada `[1,160,160,3]` (`scale=1/127.5`, `zp=0`), 65 ops, cabeça `GAP -> Dropout(0.30) -> Dense(11)` | `639.272 B`<br>`bfe792823603ff822be86c426aecb1e5` | 6.748 imgs brutas (747 dups + 614 colisões), `bilinear`, `validation_split=0.20` (*data leakage*) | Executado nos **Testes 1, 2, 5A e 5B** (e Teste 3 no host). |
| **`v08`** (`7b1edff` e `HEAD`: [data/model_mbnet_int8.tflite](file:///home/victor/projects/sugarcane/data/model_mbnet_int8.tflite)) | **MobileNetV2 ($\alpha=0,35$)**, mesma topologia de 65 ops (`MEAN`, `CONV_2D`, `DEPTHWISE_CONV_2D`, `ADD`, `FULLY_CONNECTED`, `SOFTMAX`), cabeça **`GAP -> Dropout(0.30) -> Dense(11)`** (sem *Dual-Pooling*) | `639.272 B`<br>`95abc002c2e9c49175c9f5cc69a1a909` | 5.389 imgs limpas MD5 (`4.313 train / 1.076 val`), `interpolation="area"`, Focal Loss ($\gamma=2,0$, `label_smoothing=0,02`), pesos $p^{0,75}$, BN congelado na Fase 2 | Executado nos **Testes 6, 7, 8 e HIL** (e Teste 4 no host) após `uploadfs` em `08/11`. |
| **`v09`** (`c820e70` em [models/v9/](file:///home/victor/projects/sugarcane/models/v9)) | **MobileNetV2 $\alpha \in \{0,35, 0,50, 0,75\}$**, `GAP` simples | `638.864 B` / `988.448 B` / `1.761.440 B` | Ablação multi-escala sobre base limpa MD5 | Apenas host/artefatos em `models/v9/`; nunca gravados em `/storage`. |
| **`v10`** (`93903d3` em [cane_disease_esp32s3_v10.ipynb](file:///home/victor/projects/sugarcane/notebooks/cane_disease_esp32s3_v10.ipynb)) | Proposta MobileNetV2 multi-resolução (`192×192`, `224×224`) + `SpatialDropout2D` | Sem `.tflite` exportado | Código planejado (0 células executadas) | Não executado e não embarcado. |

> **Nota Taxativa:** Nunca existiu `MobileNetV3` ou `MobileNetV3Small` no repositório. Todos os arquivos `.tflite` contêm tensores `mobilenetv2_a0.35/.../Relu6` (ou `a050`/`a075`).

### 2.2. Identidade Real das 10 Baterias Experimentais (Testes 1 a 9)

> **Regra de Ouro sobre os Subconjuntos de 550 Imagens:** Entre **`550 brutas`** (`[:50]` em ordem alfabética por pasta) e **`550 limpas`** (`[:50]` sem colisão MD5), apenas **`371/550` imagens (`67,45%`) coincidem** e **`179/550` (`32,55%`) são arquivos diferentes** (em `Pokkah Boeng`, `0/50` coincidem). Além disso, tanto `550 limpas` quanto `6.748 brutas` contêm ~80% de imagens pertencentes ao conjunto `train/` do `v08`. A única avaliação 100% *out-of-sample* e sem colisões é **`val/` (`1.076` imagens)**.

| ID | Experimento / CSV | Dataset Real | IDCT / Pré-proc. | Envio WS | Modelo REAL | Métricas Verificadas no CSV / Git |
| :-: | :--- | :--- | :---: | :---: | :---: | :--- |
| **T1** | [01_baseline_single_core_v07_550.csv](file:///home/victor/projects/sugarcane/docs/05_testes_de_desempenho/dados/01_baseline_single_core_v07_550.csv) | **550 brutas** (`[:50]`, 179 colisões) | Modo 0 (`RGB565` Overwrite) | *Stop-and-Wait* | **`v07`** | `Inf: 626,6 ms`, `Dec: 814,0 ms`, `Tot: 1.440,6 ms`, `Lote: 871,51 s` (`0,63 img/s`), `Acc: 82,55% (454/550)`, `smut: 6,0% (3/50)` |
| **T2** | [02_pipeline_dual_core_v07_550.csv](file:///home/victor/projects/sugarcane/docs/05_testes_de_desempenho/dados/02_pipeline_dual_core_v07_550.csv) | **550 brutas** (`[:50]`, 179 colisões) | Modo 0 (`RGB565` Overwrite) | *Pipelined* (`Semaphore(2)`) | **`v07`** | `Inf: 777,4 ms`, `Dec: 1.032,4 ms`, `Cad: 1.044,8 ms`, `Lote: 574,89 s` (`0,96 img/s`), `Acc: 82,55% (454/550)`, 100% idêntico ao T1 |
| **T3** | [01_jpegdraw_8modos_v07_550brutas.csv](file:///home/victor/projects/sugarcane/docs/03_processamento_de_imagem/dados/01_jpegdraw_8modos_v07_550brutas.csv) | **550 brutas** $\times$ 8 modos (`4.400` inf.) | Full IDCT `1/1` (Modos 0–7) | Host Python/C | **`v07`** | Modo 0: `82,36% (453/550)`, `smut 4%`; Modo 5: `82,73% (455/550)`; Modo 7: `80,91% (445/550)`, `PSNR = ∞ dB` |
| **T4** | [02_...550brutas.csv](file:///home/victor/projects/sugarcane/docs/03_processamento_de_imagem/dados/02_jpegdraw_8modos_v08_550brutas.csv) & [03_...550limpas.csv](file:///home/victor/projects/sugarcane/docs/03_processamento_de_imagem/dados/03_jpegdraw_8modos_v08_550limpas.csv) | 1) `550 limpas`<br>2) `550 brutas`<br>3) `1.076 val/` (`13.104` inf.) | Full IDCT `1/1` (Modos 0–7) | Host Python/C | **`v08`** | Modo 7: **`91,09%` (`501/550` limpo, `smut 84%`)**, **`89,41%` (`962/1.076` `val/`, `smut 85,7%`)**, `67,45%` (`371/550` bruto) |
| **T5A** | [03_sram_fork_join_240mhz_bruto_550.csv](file:///home/victor/projects/sugarcane/docs/05_testes_de_desempenho/dados/03_sram_fork_join_240mhz_bruto_550.csv) | **550 brutas** (`[:50]`, 179 colisões) | Modo 7 + `IDCT 1/4–1/2` | *Stop-and-Wait* | **`v07`** *(Flash)* | `Inf: 336,3 ms`, `Dec: 145,2 ms`, `Lote: 3.945,82 s*` (*Modem Sleep*), `Acc: 83,09% (457/550)`, `smut: 4,0% (2/50)`, `90,73%` match c/ `v07[M7]` |
| **T5B** | Histórico Git (`37aacbd:RELATORIO_DATASET_COMPLETO.md`) | **6.748 brutas** (80% treino `v07` + dups + colisões) | Modo 7 + `IDCT 1/4–1/2` | *Stop-and-Wait* | **`v07`** *(Flash)* | `Inf: 336,1 ms`, `Dec: 148,1 ms`, `Lote: 4.821,73 s` (`1,40 img/s`), `Acc: 92,43% (6.237/6.748)` inflada por *leakage*, `smut: 59,2%` |
| **T6** | [04_psram80mhz_v08_limpo_550.csv](file:///home/victor/projects/sugarcane/docs/05_testes_de_desempenho/dados/04_psram80mhz_v08_limpo_550.csv) | **550 limpas** (`--clean`, sem colisão MD5) | Modo 7 + `IDCT 1/4–1/2` + `BoxAcc 8B` | *Stop-and-Wait* | **`v08`** | `Inf: 283,4 ms`, `Dec: 102,7 ms`, `Tot: 386,1 ms`, `Lote: 310,83 s` (`1,77 img/s`), **`Acc: 89,82% (494/550)`**, `smut: 84,0% (42/50)`, `0` erros `smut↔PB` |
| **T7** | [05_dataset_completo_9269.csv](file:///home/victor/projects/sugarcane/docs/05_testes_de_desempenho/dados/05_dataset_completo_9269.csv) | **6.748 brutas** + **2.521 Archive** (`9.269` imgs) | Modo 7 + `IDCT 1/4–1/2` + `BoxAcc 8B` | *Stop-and-Wait* | **`v08`** | `Inf: 283,4 ms`, `Dec: 92,6 ms` global (`98,2 ms` primário / `77,9 ms` Archive), `Lote: 5.678,06 s` (`1,63 img/s`), Primário: **`82,26% (5.551/6.748)`** (e **`64,73%`** nas `550 brutas`), Archive: **`3,13% (79/2.521)`** |
| **T8** | [06_homologacao_fase2_telemetria_132.csv](file:///home/victor/projects/sugarcane/docs/05_testes_de_desempenho/dados/06_homologacao_fase2_telemetria_132.csv) | **132 limpas** (`11 × 12` via `--clean`) | Modo 7 + `IDCT 1/4–1/2` + Telemetria 1 Hz | *Stop-and-Wait* | **`v08`** | `Inf: 284,4 ms`, `Dec: 96,3 ms`, `Tot: 380,7 ms`, `Lote: 101,60 s` (`1,30 img/s`), `Acc: 78,03% (103/132)` (**100% idêntico** ao T6 nas 132 amostras) |
| **HIL** | [missao_hil_georreferenciada.csv](file:///home/victor/projects/sugarcane/docs/06_simulacao_hil_e_sig/mapas_e_dados/missao_hil_georreferenciada.csv) | **55 waypoints** (9 imagens únicas repetidas, incl. `Pokkah Boeng001.jpg`) | Modo 7 + `IDCT 1/4–1/2` | *Pause-and-Classify* WS | **`v08`** | `Inf: 283,3 ms`, `Dec: 94,2 ms`, `Ciclo: 1.130,1 ms`, `Entrega: 55/55 (100%)`, `Acc bruta CSV: 34/55 (61,82%)`, `55/55` match c/ T7 |

### 2.3. Parâmetros Físicos Atuais do Firmware (`HEAD`)

* **Flash ([partitions.csv](file:///home/victor/projects/sugarcane/partitions.csv)):** `factory = 4 MB`, `storage = 10 MB` (`/storage` LittleFS).
* **Processamento JPEG ([src/image_processor.cpp](file:///home/victor/projects/sugarcane/src/image_processor.cpp)):** `BoxAccumulator` de **8 bytes** (`uint16_t sum_r, sum_g, sum_b, count`, `alignas(8)`), `200 KB` (`204.800 B`) na Octal PSRAM; LUTs espaciais `s_src_to_dst_x[4096]` e `s_src_to_dst_y[4096]` em SRAM; média inteira arredondada `(sum + (c >> 1)) / c` (sem tabela `LUT Q16` de recíprocos); escala IDCT adaptativa `JPEG_SCALE_QUARTER` (`1/4` se `(w >> 2) >= 160 && (h >> 2) >= 160`) ou `JPEG_SCALE_HALF` (`1/2` se `(w >> 1) >= 160 && (h >> 1) >= 160`).
* **GPS NEO-6M ([src/gps_neo6m.cpp](file:///home/victor/projects/sugarcane/src/gps_neo6m.cpp), [src/Kconfig.projbuild](file:///home/victor/projects/sugarcane/src/Kconfig.projbuild)):** **`UART_NUM_2`**, **`RX = GPIO 18`**, **`TX = GPIO 17`**, `9600 bps`, parser `$GxGGA`.
* **Wi-Fi ([src/wifi_setup.cpp](file:///home/victor/projects/sugarcane/src/wifi_setup.cpp), [src/Kconfig.projbuild](file:///home/victor/projects/sugarcane/src/Kconfig.projbuild)):** Credenciais lidas do NVS (`wifi_cfg`) com fallback em `CONFIG_SUGARCANE_WIFI_*`; `CONFIG_SUGARCANE_WIFI_AP_PASS` tem `default ""` (SoftAP aberto se NVS vazio).

---

## 3. Visão Geral dos Marcos e Fluxo de Dependências

```mermaid
flowchart TD
    M1["<b>Marco 1 (M1)</b><br/>Scripts Geradores, Código C++ e Notebooks<br/>(E1.1 a E1.4)"] --> M2["<b>Marco 2 (M2)</b><br/>Relatórios Primários de Benchmark e Imagem<br/>(E2.1 a E2.6)"]
    M2 --> M3["<b>Marco 3 (M3)</b><br/>Hardware, Pinagem GPS, Guia de Uso e HIL<br/>(E3.1 a E3.5)"]
    M3 --> M4["<b>Marco 4 (M4)</b><br/>Engenharia de Dados, Teoria e Estatística<br/>(E4.1 a E4.4)"]
    M4 --> M5["<b>Marco 5 (M5)</b><br/>Documentos Consolidadores, Série 07 e README<br/>(E5.1 a E5.3)"]
    M5 --> M6["<b>Marco 6 (M6)</b><br/>Monografia ABNT, Artigos LaTeX e Higiene Git<br/>(E6.1 a E6.3)"]
```

| Marco | Escopo Principal | Etapas | Arquivos Alvo | Critério de Aceite (Gate de Saída) |
| :---: | :--- | :---: | :---: | :--- |
| **M1** | Scripts Python, comentários C++ e notebooks | `E1.1`–`E1.4` | 5 arquivos | Scripts geram rótulos `MobileNetV2 α=0.35`, distinguem `--clean` vs bruto, não geram `454/132` e filtram telemetria WS. |
| **M2** | Relatórios primários (`03_proc...` e `05_testes...`) | `E2.1`–`E2.6` | 9 arquivos | T5A marcado como `v07`, T6/T8 contextualizados (`bruto` vs `limpo`, `550` vs `132`), CLI funcional e links válidos. |
| **M3** | Firmware docs, pinos GPS, Guia de Uso e HIL | `E3.1`–`E3.5` | 6 arquivos | Pinagem `UART2 (RX=18, TX=17)`, Fases 3/4 fiéis aos CSVs, NVS/Kconfig documentados e HIL contextualizado. |
| **M4** | Engenharia de dados, teoria INT8, IC95% e OOD | `E4.1`–`E4.4` | 6 arquivos | `v08` sem falso *Dual-Pooling*, `11 classes`, `IC95%` recalculado em `val/ (N=1.076)`, filtro ExG em `int8_t`. |
| **M5** | Consolidadores (`01_visao...`, `07_map...`, `README.md`) | `E5.1`–`E5.3` | 9 arquivos | Zero mistura `92,43%` + `283,4 ms`, zero links quebrados, tabelas `bruto` vs `limpo` separadas, `README.md` atualizado. |
| **M6** | Produção acadêmica (`tcc/`) e validação final | `E6.1`–`E6.3` | 5+ arquivos | LaTeX (`main_standalone.pdf` / artigos) 100% reconciliado com CSVs e código; checagem automatizada sem erros. |

---

## 4. Detalhamento das Etapas Individualizadas por Marco

### Marco 1 (M1): Saneamento dos Scripts Geradores, Comentários de Código e Notebooks

#### [ ] Etapa `E1.1` — Refatoração do gerador de relatório e metadados em `run_evaluation_espnn_sram.py`
* **Arquivo e Linhas:** [`model_inference_tests/run_evaluation_espnn_sram.py`](file:///home/victor/projects/sugarcane/model_inference_tests/run_evaluation_espnn_sram.py#L6-L324) (linhas 7, 99, 303, 310, 320–323).
* **Problema Atual:**
  1. Linhas 7 e 99 declaram `"Modo: Pipelined Streaming (Janela de 2 Requisicoes Concorrentes)"`, mas o loop nas linhas 138–144 executa `await ws.send()` seguido imediatamente de `await ws.recv()` (síncrono *stop-and-wait*).
  2. Linha 303 imprime `MobileNetV3Small Int8 v08`.
  3. Linha 310 escreve fixo `rigorosamente idênticas aos testes anteriores` mesmo quando `--clean` é usado (trocando 179 fotos) ou quando `--samples 12` é usado (132 fotos).
  4. Linha 322 calcula `{int(t1_acc*5.5)}/{total_samples}`, gerando `454/132` quando `total_samples=132`, e a linha 320 compara o tempo total de 132 fotos contra 550 fotos dos Testes 1 e 2 (`+82.3%` / `+88.3%`).
* **Correção Exata Proposta:**
  1. Alterar as descrições nas linhas 7 e 99 para `"Modo: Sequencial Síncrono (Stop-and-Wait) sobre WebSocket Persistente"`.
  2. Substituir `MobileNetV3Small Int8 v08` na linha 303 por `MobileNetV2 α=0.35 Int8` (e adicionar parâmetro `--model-version` com default `v08` para rastreabilidade).
  3. Passar `use_clean` para `generate_comparative_report(...)` para ajustar o campo `**Dataset de Teste:**` (`limpas sem colisão MD5` vs `brutas em ordem alfabética`).
  4. Fixar `(454/550)` na coluna dos Testes 1 e 2 (removendo `int(t1_acc*5.5)/{total_samples}`); quando `total_samples != 550`, ocultar o percentual de speedup de tempo total de lote (exibindo `N/A — lotes de tamanhos distintos`); quando `use_clean=True`, inserir nota explícita informando que Testes 1 e 2 usaram `550 brutas (v07)` e este ensaio usou `limpas (v08)`.
* **Critério de Verificação:** Executar `python3 -m py_compile model_inference_tests/run_evaluation_espnn_sram.py` e validar via inspeção que `generate_comparative_report` não produz `454/132` nem `MobileNetV3Small` para `--samples 12 --clean`.

#### [ ] Etapa `E1.2` — Atualização de filtro WebSocket e metadados em `run_evaluation_all_dataset.py`
* **Arquivo e Linhas:** [`model_inference_tests/run_evaluation_all_dataset.py`](file:///home/victor/projects/sugarcane/model_inference_tests/run_evaluation_all_dataset.py#L12-L355) (linhas 12, 202, 212–215, 354).
* **Problema Atual:**
  1. Linhas 12 e 202 descrevem janela deslizante de 2 requisições concorrentes em um loop sequencial *stop-and-wait*.
  2. Linha 212 chama `ws.recv()` uma única vez sem filtrar frames assíncronos `telemetry` ou `diagnosis` (diferente de `test_inference.py`, `hil_mavlink_simulator.py` e `run_evaluation_espnn_sram.py`), falhando se executado contra o firmware pós-Fase 2.
  3. Linha 354 imprime `MobileNetV3Small Int8 v08`.
* **Correção Exata Proposta:**
  1. Corrigir os comentários nas linhas 12 e 202 para `Envio Sequencial (Stop-and-Wait) sobre WebSocket Persistente`.
  2. Substituir a linha 212 por um loop `while True:` dentro de `asyncio.wait_for(..., timeout=20)` descartando mensagens onde `resp.get("type") in ("telemetry", "diagnosis")` (ou aguardando `resp.get("status") in ("sucesso", "erro") or "resultados" in resp`), igual ao padrão de `run_evaluation_espnn_sram.py`.
  3. Substituir `MobileNetV3Small Int8 v08` na linha 354 por `MobileNetV2 α=0.35 Int8 v08`.
* **Critério de Verificação:** Compilação sintática (`py_compile`) sem erros e inspeção do loop de filtragem WS.

#### [ ] Etapa `E1.3` — Correção de comentário técnico em `src/tflite_classifier.cpp`
* **Arquivo e Linhas:** [`src/tflite_classifier.cpp`](file:///home/victor/projects/sugarcane/src/tflite_classifier.cpp#L43-L47) (linhas 43 e 47).
* **Problema Atual:** Comentário afirma `PSRAM externa (40 MHz)` e `do MobileNetV3 v08`.
* **Correção Exata Proposta:** Atualizar comentário para `PSRAM externa (40/80 MHz)` e `do MobileNetV2 α=0.35 v08` (preservando os demais comentários e código intactos).
* **Critério de Verificação:** `rg -n "MobileNetV3" src/` retorna zero ocorrências; build `pio run` (ou checagem de diff) permanece válido.

#### [ ] Etapa `E1.4` — Alinhamento de premissas de hardware nos notebooks `v09` e `v10`
* **Arquivos e Linhas:** [`notebooks/cane_disease_esp32s3_v09.ipynb`](file:///home/victor/projects/sugarcane/notebooks/cane_disease_esp32s3_v09.ipynb) (Células 16 e 27) e [`notebooks/cane_disease_esp32s3_v10.ipynb`](file:///home/victor/projects/sugarcane/notebooks/cane_disease_esp32s3_v10.ipynb) (Células 16 e 27).
* **Problema Atual:** Ambos os notebooks referenciam uma partição `/models` de `1.536 KB (1,5 MB)` (em vez de orçamento lógico de `1,5 MB` dentro da partição `/storage` de `10 MB` em `partitions.csv`), e o `v10.ipynb` (Célula 16) descreve `336,1 ms` como tempo "via WebSocket" da referência `α=0,35` (na verdade era o tempo de inferência pura a 40 MHz PSRAM antes da Fase 1; com PSRAM a 80 MHz, a inferência é `283,4 ms` e a cadência RTT é `~565 ms`).
* **Correção Exata Proposta:** Atualizar as células Markdown e labels informativos desses dois notebooks para distinguir **partição física `/storage` (`10 MB`)** vs. **orçamento alvo de modelo (`<= 1,5 MB`)**, e corrigir a legenda de `336,1 ms` no `v10.ipynb` para `283,4 ms` de inferência pura (80 MHz PSRAM; sendo `336,1 ms` o estágio anterior a 40 MHz).
* **Critério de Verificação:** Inspecionar células JSON dos dois `.ipynb` confirmando JSON válido e ausência de referência à partição física de `1,5 MB`.

---

### Marco 2 (M2): Correção dos Relatórios Primários de Benchmark e Processamento de Imagem

#### [ ] Etapa `E2.1` — Correção de versão real do modelo no Teste 5A (`03_BENCHMARK_SRAM_FORK_JOIN_240MHZ_BRUTO_550.md`)
* **Arquivo e Linhas:** [`docs/05_testes_de_desempenho/03_BENCHMARK_SRAM_FORK_JOIN_240MHZ_BRUTO_550.md`](file:///home/victor/projects/sugarcane/docs/05_testes_de_desempenho/03_BENCHMARK_SRAM_FORK_JOIN_240MHZ_BRUTO_550.md#L5-L81) (linhas 5, 78–79).
* **Problema Atual:** Linha 5 declara `MobileNetV3Small Int8 v08` e linha 78 celebra `"Convergência com o Modelo v08"`, quando a assinatura forense do CSV (`smut = 2/50 = 4,0%`, `36 -> Pokkah Boeng`, `90,73%` de concordância com `v07[Modo7]` vs `64,91%` com `v08`) e o item `P1` de `05_DIAGNOSTICO_PENDENCIAS_E_ROADMAP.md` comprovam que a Flash ainda executava **`v07`** (faltou `pio run -t uploadfs`). Também falta explicar na Seção 4 a queda de vazão para `0,14 img/s` (`65,76 min`).
* **Correção Exata Proposta:**
  1. Na linha 5, alterar para: `**Modelo Avaliado:** data/model_mbnet_int8.tflite — **Versão real executada na Flash: v07 (MobileNetV2 α=0.35 Int8, MD5 bfe79282...)** (embora o arquivo v08 já existisse no host, uploadfs ainda não havia sido executado)`.
  2. Na Seção 4 (item 3), substituir `"Convergência com o Modelo v08"` por diagnóstico técnico explicando: (i) que `smut` em `4,0%` (`36 -> Pokkah Boeng`) confirmou a retenção do `v07` na partição `/storage` (sendo este o teste que motivou o diagnóstico `P1` e o `uploadfs` na Fase 1); e (ii) adicionar item 4 explicando que os `3.945,82 s` (`65,76 min`, concentrados em `Grassy shoot`: `53.911,8 ms`) decorreram de *Wi-Fi Modem Sleep* (`WIFI_PS_MIN_MODEM`) e resets TCP `Errno 104`, sanados depois com `WIFI_PS_NONE`.
* **Critério de Verificação:** Consistência total entre o cabeçalho do relatório, os números da tabela (`83,09%`, `smut 4,0%`) e o diagnóstico em `05_DIAGNOSTICO_PENDENCIAS_E_ROADMAP.md`.

#### [ ] Etapa `E2.2` — Contextualização de dataset e hardware no Teste 6 (`04_BENCHMARK_PSRAM80MHZ_V08_LIMPO_550.md`)
* **Arquivo e Linhas:** [`docs/05_testes_de_desempenho/04_BENCHMARK_PSRAM80MHZ_V08_LIMPO_550.md`](file:///home/victor/projects/sugarcane/docs/05_testes_de_desempenho/04_BENCHMARK_PSRAM80MHZ_V08_LIMPO_550.md#L1-L81) (linhas 1–13, 19–28, 72, 78–79).
* **Problema Atual:**
  1. Linha 5 declara `MobileNetV3Small Int8 v08`.
  2. Linha 13 afirma `550 imagens (11 classes x 50 amostras rigorosamente idênticas aos testes anteriores)`, omitindo que foi usado `--clean` (**179 de 550 imagens diferem** do lote bruto dos Testes 1, 2 e 5A).
  3. Tabela 1 compara `82,55%` (`v07` bruto) vs `89,82%` (`v08` limpo) sem nota metodológica separando latência de acurácia.
  4. Linha 72 ainda menciona `PSRAM a 40 MHz` como estado atual, quando este teste já operou com **Octal PSRAM a 80 MHz DDR**, `-O2`, `BoxAccumulator` 8 B e `WIFI_PS_NONE`.
* **Correção Exata Proposta:**
  1. Atualizar título/cabeçalho para incluir PSRAM `80 MHz DDR`, `-O2`, `BoxAccumulator` 8 B e `WIFI_PS_NONE`, e corrigir o modelo para `MobileNetV2 α=0.35 Int8 v08 (MD5: 95abc002c2e9c49175c9f5cc69a1a909)`.
  2. Substituir linha 13 por: `**Dataset de Teste:** 550 imagens limpas sem colisão cruzada MD5 (11 classes × 50 amostras via --clean; 371/550 coincidem e 179/550 diferem do lote bruto dos Testes 1, 2 e 5A)`.
  3. Renomear coluna `Teste 3` na Tabela 1 para `Teste 6 (PSRAM 80MHz + v08 Limpo)` e adicionar **Nota Metodológica** imediatamente após a Tabela 1 diferenciando: (a) a evolução de latência/vazão (comparável em 550 JPEGs); (b) a troca simultânea de dataset (`bruto` → `limpo`) e modelo (`v07` → `v08`) na acurácia; e (c) a diferença de `-1,27 p.p.` frente ao host Full IDCT (`91,09%` no `03_BENCHMARK_8_MODOS...V08.md` vs `89,82%` no chip) causada por `IDCT 1/4` + `SKIP_NUDGE`.
  4. Corrigir linha 72 para registrar explicitamente que a redução adicional de `336,3 ms` para `283,4 ms` combinou os buffers em SRAM (`48+25 KB`) com a aceleração da Octal PSRAM para **80 MHz DDR** e compilação `-O2`.
* **Critério de Verificação:** Nenhuma afirmação de "amostras rigorosamente idênticas" nem menção a `MobileNetV3Small`; nota metodológica presente.

#### [ ] Etapa `E2.3` — Detalhamento de modelo e partições no Teste 7 (`05_BENCHMARK_EXAUSTIVO_DATASET_COMPLETO_9269.md`)
* **Arquivo e Linhas:** [`docs/05_testes_de_desempenho/05_BENCHMARK_EXAUSTIVO_DATASET_COMPLETO_9269.md`](file:///home/victor/projects/sugarcane/docs/05_testes_de_desempenho/05_BENCHMARK_EXAUSTIVO_DATASET_COMPLETO_9269.md#L6-L27) (linha 6 e Seção 1/2).
* **Problema Atual:** Linha 6 declara `MobileNetV3Small Int8 v08`, e o resumo não explica a composição do dataset primário bruto (`train/` + `val/` + 747 duplicatas + 614 colisões MD5) nem a diferença entre decode médio global (`92,6 ms`, ponderado com as fotos menores do *Archive* que levam `77,9 ms`) e decode médio do primário (`98,2 ms`).
* **Correção Exata Proposta:**
  1. Corrigir linha 6 para `MobileNetV2 α=0.35 Int8 v08 (MD5: 95abc002c2e9c49175c9f5cc69a1a909)`.
  2. Adicionar nota técnica abaixo da Tabela 1 esclarecendo: (i) a composição do lote primário de `6.748` fotos (que inclui os 614 arquivos com colisão cruzada MD5 removidos do treino `v08`, explicando por que `82,26%` é menor que os `89,82%` do lote limpo, enquanto mantém `0` erros cruzados `smut <-> Pokkah Boeng`); e (ii) a decomposição da latência on-chip (`98,2 ms` dec + `283,4 ms` inf = `381,5 ms` no primário vs `77,9 ms` dec + `283,4 ms` inf = `361,3 ms` no *Archive*, média ponderada global `92,6 ms` + `283,4 ms` = `376,0 ms`).
* **Critério de Verificação:** Conferência exata contra [05_dataset_completo_9269.csv](file:///home/victor/projects/sugarcane/docs/05_testes_de_desempenho/dados/05_dataset_completo_9269.csv).

#### [ ] Etapa `E2.4` — Correção estrutural do relatório de 132 amostras — Teste 8 (`06_BENCHMARK_HOMOLOGACAO_FASE2_TELEMETRIA_132.md`)
* **Arquivo e Linhas:** [`docs/05_testes_de_desempenho/06_BENCHMARK_HOMOLOGACAO_FASE2_TELEMETRIA_132.md`](file:///home/victor/projects/sugarcane/docs/05_testes_de_desempenho/06_BENCHMARK_HOMOLOGACAO_FASE2_TELEMETRIA_132.md#L1-L81) (linhas 1–29, 71–81).
* **Problema Atual:**
  1. Linha 5 declara `MobileNetV3Small Int8 v08`.
  2. Linha 13 diz `132 imagens (11 classes x 12 amostras rigorosamente idênticas aos testes anteriores)`, mas o CSV prova que foi rodado com `--clean --samples 12` (todas as 132 são idênticas às primeiras 12 por classe de `04_psram80mhz_v08_limpo_550.csv`, sendo 14 ausentes nas 550 brutas).
  3. Linha 25 compara `Tempo Total do Lote (550 imagens)` (`871.51 s` / `574.89 s`) com `101.60 s` (de 132 fotos) e declara ganho falso de `+82.3%` / `+88.3%`.
  4. Linha 27 exibe a fração impossível **`82.55% (454/132)`**.
  5. Não compara com o **Teste 6 (Fase 1, sem telemetria 1 Hz / SPA Vue 3)**, que é a linha de base correta para provar que a Fase 2 não degradou a inferência nem a acurácia.
* **Correção Exata Proposta:**
  1. Atualizar título e cabeçalho para **Homologação da Fase 2 (SPA Vue.js 3 + Telemetria 1 Hz + `s_ws_mutex`)**, modelo `MobileNetV2 α=0.35 Int8 v08`, e dataset **`132 imagens limpas balanceadas (11 classes × 12 primeiras amostras via --clean --samples 12)`**.
  2. Reformular a Tabela 1 comparando **Teste 1 (`550 brutas, v07`)**, **Teste 6 (`550 limpas, v08 Fase 1`)** e **Teste 8 (`132 limpas, v08 Fase 2`)**:
     * Corrigir fração de T1/T2 para `(454/550 brutas)`.
     * Informar `Tempo Total do Lote` com o respectivo $N$ (`871,51 s / 550`, `310,83 s / 550`, `101,60 s / 132`) e marcar ganho de tempo total entre lotes de tamanhos distintos como `N/A (N=132 vs N=550)`.
     * Destacar o ganho/impacto real vs Teste 6: **`284,4 ms` vs `283,4 ms` (`+1,0 ms`, apenas `+0,35%` de overhead sob telemetria 1 Hz e servidor Vue 3 ativos)**.
     * Explicitar na acurácia que **`78,03% (103/132)`** possui **`132/132 (100,00%)` de concordância exata** com as mesmas 132 imagens no Teste 6 (onde `Dried Leaves` e `Healthy Leaves` concentram amostras difíceis nos primeiros 12 arquivos alfabéticos: `3/12 = 25%`), não comparando diretamente com `82,55%` (550 brutas `v07`).
* **Critério de Verificação:** Ausência total de `454/132`, do falso ganho `+82.3%` e de `MobileNetV3Small`; validação cruzada `132/132` explicada na Seção 4.

#### [ ] Etapa `E2.5` — Revisão do índice cronológico e comandos CLI (`00_INDICE_E_CRONOLOGIA_DE_BENCHMARKS.md`)
* **Arquivo e Linhas:** [`docs/05_testes_de_desempenho/00_INDICE_E_CRONOLOGIA_DE_BENCHMARKS.md`](file:///home/victor/projects/sugarcane/docs/05_testes_de_desempenho/00_INDICE_E_CRONOLOGIA_DE_BENCHMARKS.md#L28-L304) (linhas 34, 37, 156–158, 168, 237, 283–304).
* **Problema Atual:**
  1. Linhas 34 e 168 listam `v08` para o Teste 5 (modelo real na Flash era **`v07`**).
  2. Linhas 37 e 237 não explicitam `132 limpas (--clean)` no Teste 8.
  3. Linhas 156–158 afirmam `smut 88,0%` no Modo 7 e `90,52%` em `val/` (1.076 fotos), contrariando a fonte primária `03_BENCHMARK_8_MODOS_JPEGDRAW_MODELO_V08.md` (`smut = 84,0%` no Modo 7 limpo / `85,7%` em `val/`, e `val/` = **`89,41%` = `962/1.076`**; `88,0%` foi nos Modos 0/2/4).
  4. Linhas 283–304 do Guia de Reprodução usam flags inexistentes (`--url` em vez de `--ip`; `--use-clean` em vez de `--clean`), omitem `--clean` no comando de 12 amostras e usam caminhos antigos de CSV.
* **Correção Exata Proposta:**
  1. Alterar modelo do Teste 5 nas linhas 34 e 168 para `v07 (retido na Flash)` com nota explicativa.
  2. Explicitar `132 limpas (11 × 12 --clean)` nas linhas 37 e 237 (e adicionar nota que reproduz 100% os resultados do Teste 6 nessas 132 imagens).
  3. Corrigir linha 156 para `84,0% (42/50 no Modo 7 limpo) e 85,7% (30/35 em val/)` e linha 158 para `89,41% (962/1.076)`.
  4. Atualizar os 3 comandos da Seção 5 para `--ip 192.168.1.19`, `--clean` (incluindo no comando de 12 amostras) e caminhos `docs/05_testes_de_desempenho/dados/...`.
* **Critério de Verificação:** Flags dos 3 comandos conferem 100% com `argparse` de `run_evaluation_espnn_sram.py` e `run_evaluation_all_dataset.py`.

#### [ ] Etapa `E2.6` — Ajustes nos relatórios de Processamento de Imagem (`docs/03_processamento_de_imagem/`)
* **Arquivos e Linhas:**
  * [`docs/03_processamento_de_imagem/01_ANALISE_MATEMATICA_JPEGDRAW_COR_E_AMOSTRAGEM.md`](file:///home/victor/projects/sugarcane/docs/03_processamento_de_imagem/01_ANALISE_MATEMATICA_JPEGDRAW_COR_E_AMOSTRAGEM.md#L7) (linha 7)
  * [`docs/03_processamento_de_imagem/03_BENCHMARK_8_MODOS_JPEGDRAW_MODELO_V08.md`](file:///home/victor/projects/sugarcane/docs/03_processamento_de_imagem/03_BENCHMARK_8_MODOS_JPEGDRAW_MODELO_V08.md#L23-L71) (linhas 23, 57–71)
  * [`docs/03_processamento_de_imagem/04_ACELERACAO_IDCT_240MHZ_E_OTIMIZACAO_BOXAVG.md`](file:///home/victor/projects/sugarcane/docs/03_processamento_de_imagem/04_ACELERACAO_IDCT_240MHZ_E_OTIMIZACAO_BOXAVG.md#L6-L127) (linhas 6, 118–127)
* **Problema Atual:**
  1. `01_ANALISE...` linha 7 tem link quebrado para `include/image_processor.h` (o arquivo está em `src/image_processor.h`), e linhas 8/83/121/123 referenciam `.pio/libdeps/...` (artefato local não versionado).
  2. `03_BENCHMARK...V08.md` linha 23 cita `partição LittleFS (1 MB)` (real: `10 MB`), e a Tabela 2.2 compara `v08` (`550 limpas`) contra `v07 Modo 0` (`550 brutas`) na última coluna sem alertar sobre as 179 imagens diferentes.
  3. `04_ACELERACAO_IDCT...` linha 6 rotula `MobileNetV3Small Int8 v08`, e a Seção 5 não informa que o teste de campo ali relatado (`83,09%`, `336,3 ms`) ainda rodou com `v07` na Flash.
* **Correção Exata Proposta:**
  1. Corrigir `include/image_processor.h` → `src/image_processor.h` em `01_ANALISE...` (e qualificar `.pio/libdeps/...` como caminho gerado após build do PlatformIO).
  2. Corrigir `(1 MB)` → `(10 MB)` na linha 23 de `03_BENCHMARK...V08.md` e adicionar nota na Tabela 2.2 alertando que a coluna de evolução confronta o `v08` (`550 limpas`) com o `v07` (`550 brutas`, onde 179 arquivos tinham colisão MD5; remetendo à Seção 3 para o desempenho do `v08` sobre as brutas).
  3. Em `04_ACELERACAO_IDCT...`, corrigir `MobileNetV3Small Int8 v08` → `MobileNetV2 α=0.35 Int8` e registrar na Seção 5 que a medição física de `07/11 18:19` ocorreu com o binário `v07` ainda retido na partição LittleFS (motivo da acurácia `83,09%` e `smut 4%`, sanado na Fase 1).
* **Critério de Verificação:** Link `src/image_processor.h` válido; ressalvas metodológicas presentes nos três arquivos.

---

### Marco 3 (M3): Alinhamento de Hardware, Firmware, Pinagem GPS, Guia de Uso e HIL

#### [ ] Etapa `E3.1` — Correção de nomenclatura em `01_OTIMIZACAO_SRAM_E_FORK_JOIN_DUAL_CORE_ESP_NN.md`
* **Arquivo e Linhas:** [`docs/04_otimizacao_hardware_e_firmware/01_OTIMIZACAO_SRAM_E_FORK_JOIN_DUAL_CORE_ESP_NN.md`](file:///home/victor/projects/sugarcane/docs/04_otimizacao_hardware_e_firmware/01_OTIMIZACAO_SRAM_E_FORK_JOIN_DUAL_CORE_ESP_NN.md#L4-L95) (linhas 4, 11, 95).
* **Problema Atual:** Referencia `MobileNetV3Small Int8 v08` em 3 locais.
* **Correção Exata Proposta:** Substituir por `MobileNetV2 α=0.35 Int8 v08` nas linhas 4, 11 e 95.
* **Critério de Verificação:** `rg -n "MobileNetV3" docs/04_otimizacao_hardware_e_firmware/` retorna vazio.

#### [ ] Etapa `E3.2` — Reconciliação de métricas das Fases 3/4 e dataset na Fase 1 (`02_FASE1_PSRAM_80MHZ_BOXACC8B_REDE_E_V08.md`)
* **Arquivo e Linhas:** [`docs/04_otimizacao_hardware_e_firmware/02_FASE1_PSRAM_80MHZ_BOXACC8B_REDE_E_V08.md`](file:///home/victor/projects/sugarcane/docs/04_otimizacao_hardware_e_firmware/02_FASE1_PSRAM_80MHZ_BOXACC8B_REDE_E_V08.md#L98-L162) (linhas 98–109, 154, 162).
* **Problema Atual:**
  1. Na Tabela 3.1, a coluna `Fase 4 (240MHz + IDCT Scale)` traz números inconsistentes com o CSV real `03_sram_fork_join_240mhz_bruto_550.csv` (`369,8 s`, `672,4 ms`, `1,49 img/s`, `82,1%` confiança em vez de `3.945,8 s / 65,8 min*`, `7.173,7 ms*`, `0,14 img/s*` e `77,09%`), e a coluna `Fase 3 (160 MHz)` traz `83,09% (457/550)` contradizendo `04_ACELERACAO_IDCT...` (`81,82% = 450/550`).
  2. Nas linhas 106 e 154, compara `83,09%` (`550 brutas`, `v07`) contra `89,82%` (`550 limpas`, `v08`) sem explicitar na tabela que o conjunto de 550 amostras mudou.
  3. Na linha 162, há link quebrado para `client.html` (inexistente no repositório).
* **Correção Exata Proposta:**
  1. Atualizar a Tabela 3.1 com os valores verificados no CSV do Teste 5A (`3.945,8 s*`, `7.173,7 ms*`, `0,14 img/s*`, `77,1%` conf., `3+ quedas / Modem Sleep*`), ajustar Fase 3 (160 MHz) para `81,82% (450/550)` e adicionar linha `Dataset / Modelo` explícita (`550 brutas (v07)` nas Fases 1–4 vs `550 limpas (v08)` na Fase 5).
  2. Esclarecer na linha 154 que o salto de `83,09%` para `89,82%` combina a gravação do `v08` via `uploadfs` com a avaliação sobre o subconjunto limpo sem colisões MD5 (`--clean`).
  3. Substituir o link quebrado `client.html` na linha 162 por texto histórico (`substituído pela rota embarcada GET / e pela SPA Vue 3 em frontend/`).
* **Critério de Verificação:** Nenhuma divergência entre a Tabela 3.1 e os CSVs `01..04`; zero links quebrados no arquivo.

#### [ ] Etapa `E3.3` — Alinhamento de pinos UART do GPS NEO-6M e persistência CSV (`03_ESPECIFICACAO...md` e `04_FASE2...md`)
* **Arquivos e Linhas:**
  * [`docs/04_otimizacao_hardware_e_firmware/03_ESPECIFICACAO_DASHBOARD_VUE3_TELEMETRIA_E_GPS.md`](file:///home/victor/projects/sugarcane/docs/04_otimizacao_hardware_e_firmware/03_ESPECIFICACAO_DASHBOARD_VUE3_TELEMETRIA_E_GPS.md#L88-L407) (linhas 88, 209–235, 258–265, 407)
  * [`docs/04_otimizacao_hardware_e_firmware/04_FASE2_HOMOLOGACAO_DASHBOARD_VUE3_E_TELEMETRIA.md`](file:///home/victor/projects/sugarcane/docs/04_otimizacao_hardware_e_firmware/04_FASE2_HOMOLOGACAO_DASHBOARD_VUE3_E_TELEMETRIA.md#L125) (linha 125)
* **Problema Atual:**
  1. Ambos os documentos instruem conectar o GPS NEO-6M na **`UART1` com `GPIO 17 (RX)` e `GPIO 18 (TX)`**, mas o firmware implementado em `23/11` ([`src/gps_neo6m.cpp`](file:///home/victor/projects/sugarcane/src/gps_neo6m.cpp#L12-L20) e [`src/Kconfig.projbuild`](file:///home/victor/projects/sugarcane/src/Kconfig.projbuild#L27-L39)) utiliza **`UART_NUM_2` com `GPIO 18 (RX)` e `GPIO 17 (TX)`** — pinos invertidos!
  2. `03_ESPECIFICACAO...` também cita `src/gps_driver.cpp` (real: `src/gps_neo6m.cpp`), `scripts/compress_assets.py` (real: `scripts/build_and_compress_frontend.py`), e descreve buffer CSV de 4 KB em PSRAM a cada 10 registros e coluna `satellites` no CSV (real em `src/main.cpp`: 10 colunas sem `satellites`, gravação protegida por `s_csv_mutex` a cada inferência).
* **Correção Exata Proposta:**
  1. Em `04_FASE2...` linha 125, corrigir para: **`UART2 com GPIO 18 (RX, conectado ao TX do NEO-6M) e GPIO 17 (TX, conectado ao RX do NEO-6M)`**.
  2. Em `03_ESPECIFICACAO...`, atualizar os nomes de arquivos (`build_and_compress_frontend.py`, `src/gps_neo6m.cpp`), corrigir a seção 5 para `UART2` (`RX=GPIO 18`, `TX=GPIO 17`, `$GxGGA`) e atualizar o schema CSV da seção 6 para refletir a implementação final em `src/main.cpp` (10 colunas e `s_csv_mutex`).
* **Critério de Verificação:** Pinos, número da UART, schema CSV e nomes de arquivos batem 100% com `src/gps_neo6m.cpp`, `src/Kconfig.projbuild` e `src/main.cpp`.

#### [ ] Etapa `E3.4` — Atualização operacional do Guia de Uso (`04_GUIA_DE_USO_E_OPERACAO.md`)
* **Arquivo e Linhas:** [`docs/01_visao_geral/04_GUIA_DE_USO_E_OPERACAO.md`](file:///home/victor/projects/sugarcane/docs/01_visao_geral/04_GUIA_DE_USO_E_OPERACAO.md#L35-L194) (linhas 36, 53, 166–167, 194).
* **Problema Atual:**
  1. Linhas 36 e 53 afirmam que o SoftAP `Sugarcane-AI-AP` usa `Senha: sugarcane2026`, mas em `src/Kconfig.projbuild` `CONFIG_SUGARCANE_WIFI_AP_PASS` tem `default ""` (rede aberta caso não configurada em NVS `ap_pass` ou `menuconfig`).
  2. Linhas 166–167 mostram exemplo JSON irrealista (`decode_ms: 38, inferencia_ms: 172`).
  3. Linha 194 orienta editar `WIFI_STA_SSID` e `WIFI_STA_PASS` em `src/wifi_setup.cpp#L12-L13` (constantes removidas em `4ee611d`).
* **Correção Exata Proposta:**
  1. Esclarecer nas linhas 36 e 53 que por padrão (`Kconfig.projbuild`) o SoftAP inicia sem senha (`default ""`) ou utiliza a senha gravada no NVS (`wifi_cfg/ap_pass`) / `CONFIG_SUGARCANE_WIFI_AP_PASS`.
  2. Atualizar linhas 166–167 para valores representativos reais (`"decode_ms": 94, "inferencia_ms": 283`).
  3. Atualizar linha 194 para instruir configuração via NVS (namespace `wifi_cfg`, chaves `sta_ssid`/`sta_pass`) ou `menuconfig`/`sdkconfig.local` (`CONFIG_SUGARCANE_WIFI_STA_SSID` e `PASS`).
* **Critério de Verificação:** Todas as instruções operacionais correspondem ao comportamento real do firmware pós-`4ee611d`.

#### [ ] Etapa `E3.5` — Contextualização amostral no relatório HIL (`01_CO_SIMULACAO_HIL_MAVLINK_E_MAPAS_DE_CALOR.md`)
* **Arquivo e Linhas:** [`docs/06_simulacao_hil_e_sig/01_CO_SIMULACAO_HIL_MAVLINK_E_MAPAS_DE_CALOR.md`](file:///home/victor/projects/sugarcane/docs/06_simulacao_hil_e_sig/01_CO_SIMULACAO_HIL_MAVLINK_E_MAPAS_DE_CALOR.md#L89-L108) (Seção 4).
* **Problema Atual:** O relatório apresenta os 55 waypoints sem informar que a missão injeta um pool de 9 imagens representativas repetidas e que a acurácia registrada no CSV (`34/55 = 61,82%`) foi afetada pela inclusão de `Pokkah Boeng001.jpg` (arquivo colidente MD5 expurgado do treino `v08`).
* **Correção Exata Proposta:** Adicionar nota de transparência experimental na Seção 4 explicitando o uso do conjunto sintético de 9 imagens em grade espacial, a taxa de acerto bruta no CSV (`34/55 = 61,82%` explicada por `Pokkah Boeng001.jpg` estar fora do treino `v08` limpo) e confirmando que os tempos on-chip (`94,2 ms` dec, `283,3 ms` inf, `1.130,1 ms` ciclo) e a entrega WS (`55/55`) são 100% reais no ESP32-S3 (`v08`).
* **Critério de Verificação:** Dados alinhados com [`missao_hil_georreferenciada.csv`](file:///home/victor/projects/sugarcane/docs/06_simulacao_hil_e_sig/mapas_e_dados/missao_hil_georreferenciada.csv).

---

### Marco 4 (M4): Correção da Engenharia de Dados, Teoria e Estatística

#### [ ] Etapa `E4.1` — Esclarecimento sobre *Dual-Pooling* em `01_AUDITORIA_MD5_DATASET_E_TREINAMENTO_V08.md`
* **Arquivo e Linhas:** [`docs/02_engenharia_de_dados_e_modelos/01_AUDITORIA_MD5_DATASET_E_TREINAMENTO_V08.md`](file:///home/victor/projects/sugarcane/docs/02_engenharia_de_dados_e_modelos/01_AUDITORIA_MD5_DATASET_E_TREINAMENTO_V08.md#L122-L126) (Seção 3.4).
* **Problema Atual:** Descreve uma cabeça *Dual-Pooling* (`GlobalAveragePooling2D + MaxPool2D(5,5) + Add()`) usando `MEAN`, `MAX_POOL_2D` e `ADD` como implementada no notebook `v08`, mas `cane_disease_esp32s3_v08.ipynb` (Célula 14) e `data/model_mbnet_int8.tflite` usam apenas `GlobalAveragePooling2D + Dropout(0.30) + Dense(11)` (sem `MAX_POOL_2D`).
* **Correção Exata Proposta:** Atualizar a Seção 3.4 para registrar que o *Dual-Pooling* foi uma proposta arquitetural avaliada, porém a versão final exportada na Célula 14 do `v08` manteve o cabeçalho enxuto `GlobalAveragePooling2D + Dropout(0.30) + Dense(11)` para manter estritamente os 6 operadores acelerados no `MicroMutableOpResolver<6>` (`ADD`, `CONV_2D`, `DEPTHWISE_CONV_2D`, `FULLY_CONNECTED`, `MEAN`, `SOFTMAX`).
* **Critério de Verificação:** Seção 3.4 reflete fielmente a Célula 14 de `v08.ipynb` e o resolver de `tflite_classifier.cpp`.

#### [ ] Etapa `E4.2` — Correção de número de classes, partição e latência em `02_ABLACAO...V09.md` e `06_ESTUDO_COMPARATIVO...md`
* **Arquivos e Linhas:**
  * [`docs/02_engenharia_de_dados_e_modelos/02_ABLACAO_MULTIESCALA_E_GRAFICOS_V09.md`](file:///home/victor/projects/sugarcane/docs/02_engenharia_de_dados_e_modelos/02_ABLACAO_MULTIESCALA_E_GRAFICOS_V09.md#L46-L97) (linhas 47, 73, 93, 97)
  * [`docs/02_engenharia_de_dados_e_modelos/06_ESTUDO_COMPARATIVO_VERSOES_MOBILENET_E_VIABILIDADE_ESP32S3.md`](file:///home/victor/projects/sugarcane/docs/02_engenharia_de_dados_e_modelos/06_ESTUDO_COMPARATIVO_VERSOES_MOBILENET_E_VIABILIDADE_ESP32S3.md#L12-L20) (linhas 12, 17, 20)
* **Problema Atual:**
  1. `02_ABLACAO...` cita `cada uma das 9 classes` (real: **11 classes**), partição `/models` de `1.536 KB / 1,5 MB` (real: `/storage` de **10 MB**, sendo `1,5 MB` o orçamento de projeto do modelo) e cita `92% a 94%` no benchmark de 6.748 imagens (que era `v07` com leakage).
  2. `06_ESTUDO_COMPARATIVO...` cita `9 patologias foliares e amostras sadias` (= 10, omitindo `Dried Leaves`, real: **11 classes**), partição `/models` de `1,5 MB` e afirma `~336,1 ms com telemetria ativa` (na verdade `336,1 ms` era PSRAM 40 MHz; com telemetria 1 Hz ativa no Teste 8, o tempo é **`284,4 ms`**).
* **Correção Exata Proposta:**
  1. Corrigir `9 classes` / `9 patologias...` para **`11 classes`**.
  2. Esclarecer **`orçamento lógico de 1,5 MB dentro da partição LittleFS /storage de 10 MB`**.
  3. Em `02_ABLACAO...` (linhas 93/97), explicitar que o benchmark limpo de referência é `89,82%` no hardware / `89,41%` em `val/` (ou `92–94%` nas simulações Float32/INT8 `v09`).
  4. Em `06_ESTUDO_COMPARATIVO...` (linha 20), corrigir para `~283,4 ms de inferência pura e ~284,4 ms com telemetria 1 Hz ativa (frente a ~336,1 ms no estágio prévio com PSRAM a 40 MHz)`.
* **Critério de Verificação:** Contagem de 11 classes, partição de 10 MB e latência `284,4 ms` consistentes nos dois arquivos.

#### [ ] Etapa `E4.3` — Reconciliação empírica e recálculo do $\text{IC}_{95\%}$ em `03_FUNDAMENTACAO...md` e `04_ROBUSTEZ_ESTATISTICA...md`
* **Arquivos e Linhas:**
  * [`docs/02_engenharia_de_dados_e_modelos/03_FUNDAMENTACAO_QUANTIZACAO_INT8_E_QAT.md`](file:///home/victor/projects/sugarcane/docs/02_engenharia_de_dados_e_modelos/03_FUNDAMENTACAO_QUANTIZACAO_INT8_E_QAT.md#L163-L164) (linhas 163–164)
  * [`docs/02_engenharia_de_dados_e_modelos/04_ROBUSTEZ_ESTATISTICA_E_SEMENTES_ALEATORIAS.md`](file:///home/victor/projects/sugarcane/docs/02_engenharia_de_dados_e_modelos/04_ROBUSTEZ_ESTATISTICA_E_SEMENTES_ALEATORIAS.md#L56-L132) (linhas 57–83, 91, 131)
* **Problema Atual:**
  1. Ambos atribuem `92,43% (6.237/6.748)` ao modelo atual quantizado em QAT (`v08` @ `283,4 ms`), quando `92,43%` foi medido no **Teste 5B (`v07` @ `336,1 ms`)** sobre 6.748 fotos onde ~80% pertenciam ao conjunto de treino do próprio `v07` + duplicatas (*data leakage*).
  2. `04_ROBUSTEZ_ESTATISTICA...` calcula o $\text{IC}_{95\%}$ de generalização ($[91,80\%, 93,06\%]$) usando $N=6.748$ e $\hat{p}=0,9243$, o que viola a independência *out-of-sample*.
* **Correção Exata Proposta:**
  1. Em `03_FUNDAMENTACAO...` linhas 163–164, substituir pelos dados autênticos do `v08`: **`89,82%` nas 550 amostras limpas em silício (`283,4 ms`)**, **`89,41%` (`962/1.076`) na partição inédita `val/`** e **`82,26%` (`5.551/6.748`)** no diretório primário bruto (contendo 614 colisões excluídas do treino).
  2. Em `04_ROBUSTEZ_ESTATISTICA...` (Seções 3.4, 4 e 7):
     * Separar claramente o **stress test de confiabilidade/latência em silício (`9.269` fotos, `82,26%` no primário bruto devido às 614 colisões MD5)** da **prova estatística de generalização *out-of-sample***.
     * Recalcular o $\text{IC}_{95\%}$ principal sobre a partição inédita `val/` do `v08` (**$N = 1.076$, $962$ acertos, $\hat{p} = 0,8941$**):
       $$\text{Margem} = 1{,}96 \times \sqrt{\frac{0{,}8941 \times 0{,}1059}{1.076}} \approx \pm 0{,}0184\ (\pm 1{,}84\%) \implies \text{IC}_{95\%} = [87{,}57\%,\ 91{,}25\%]$$
     * Opcionalmente incluir o $\text{IC}_{95\%}$ secundário do lote limpo no ESP32-S3 ($N = 550$, $\hat{p} = 0,8982 \implies \pm 2{,}53\%$, $[87{,}29\%, 92{,}35\%]$), removendo toda menção a `92,43%` como acurácia do modelo `v08`.
* **Critério de Verificação:** Zero ocorrências de `92,43%` como resultado do `v08`; cálculo matemático do $\text{IC}_{95\%}$ conferido para $N=1.076$.

#### [ ] Etapa `E4.4` — Correção técnica e de código C++ em `05_ESTUDO_MUNDO_FECHADO_E_DETECCAO_OOD.md`
* **Arquivo e Linhas:** [`docs/02_engenharia_de_dados_e_modelos/05_ESTUDO_MUNDO_FECHADO_E_DETECCAO_OOD.md`](file:///home/victor/projects/sugarcane/docs/02_engenharia_de_dados_e_modelos/05_ESTUDO_MUNDO_FECHADO_E_DETECCAO_OOD.md#L7-L214) (linhas 7, 28, 80, 125, 134–155, 212).
* **Problema Atual:**
  1. Linha 7 cita `MobileNetV3-Small / MobileNetV2` e linha 28 cita `Hard-Swish`.
  2. Linha 80 cita `tensor_arena de 145 KB` (real: `800 KB`) e contém erro de digitação `de overhead de overhead`.
  3. Linhas 125 e 212 citam `TJpgDec` e `tjpgd_decode()` (o projeto usa `JPEGDEC` e `process_jpeg()`).
  4. Linhas 134–155 propõem `validate_vegetation_presence(const uint8_t* tensor_rgb888, ...)` lendo valores `[0..255]`, mas `image_processor.cpp` entrega `int8_t [-128..127]` (`pixel_u8 - 128`). Aplicar cast para `uint8_t*` causaria *wrap-around* nos valores negativos.
* **Correção Exata Proposta:**
  1. Corrigir linhas 7 e 28 para `MobileNetV2 α=0.35 INT8` e ativações `ReLU6`.
  2. Corrigir linha 80 para `tensor_arena de 800 KB` e remover duplicação `de overhead`.
  3. Corrigir linhas 125 e 212 para `JPEGDEC` / `process_jpeg()`.
  4. Atualizar a assinatura e o loop da função proposta para `bool validate_vegetation_presence(const int8_t* tensor_int8, float min_vegetation_ratio = 0.25f)`, convertendo cada canal com `int r = (int)tensor_int8[i] + 128;` (e idem para `g` e `b`) antes do cálculo `int exg = (2 * g) - r - b;`.
* **Critério de Verificação:** Snippet C++ compatível com `int8_t* tensor_buf` de `src/main.cpp` e nomes corretos de bibliotecas.

---

### Marco 5 (M5): Harmonização dos Documentos Consolidadores, Série 07 e `README.md`

#### [ ] Etapa `E5.1` — Harmonização de `docs/01_visao_geral/` (`01_TIMELINE`, `02_REALIZACOES`, `03_DOCUMENTACAO_TECNICA`)
* **Arquivos e Linhas:**
  * [`docs/01_visao_geral/01_TIMELINE_E_HISTORICO_DA_APLICACAO.md`](file:///home/victor/projects/sugarcane/docs/01_visao_geral/01_TIMELINE_E_HISTORICO_DA_APLICACAO.md#L307) (linhas 4–5, 307)
  * [`docs/01_visao_geral/02_REALIZACOES_E_MARCOS_DO_PROJETO.md`](file:///home/victor/projects/sugarcane/docs/01_visao_geral/02_REALIZACOES_E_MARCOS_DO_PROJETO.md#L37-L227) (linhas 37, 50–53, 89, 209–221)
  * [`docs/01_visao_geral/03_DOCUMENTACAO_TECNICA_E_ARQUITETURA.md`](file:///home/victor/projects/sugarcane/docs/01_visao_geral/03_DOCUMENTACAO_TECNICA_E_ARQUITETURA.md#L60-L488) (linhas 60, 127, 149, 300, 394, 479–488)
* **Problema Atual:**
  1. `01_TIMELINE` (linha 307) lista como futuro o GPS NEO-6M em `UART1 (GPIO 17/18)` (implementado em `23/11` em `UART2 RX=18, TX=17`).
  2. `02_REALIZACOES` traz `16->32->64->128` na CNN Customizada (real: `32->64->128->256`), descreve *Dual-Pooling* no `v08` (não implementado), cita `BoxAccumulator` de 400 KB (atual: 200 KB) e na Tabela 8 rotula a acurácia como `Acurácia Global (Amostras Limpas)` colocando `82,36%` (`v07` bruto) vs `89,82%` (`v08` limpo).
  3. `03_DOCUMENTACAO_TECNICA` ainda documenta `BoxAccumulator` de `400 KB / uint32_t / alignas(16)`, contém link quebrado para `error.txt` (linha 127), cita "telemetria GPS estimada" (linha 394, já é `gps_neo6m.cpp`), e na Tabela 9.2.B mistura `82,36%` (`v07` bruto) sob o rótulo `550 Amostras Limpas`.
* **Correção Exata Proposta:**
  1. Em `01_TIMELINE`: corrigir pinos do GPS para `UART2 (RX=GPIO 18, TX=GPIO 17)` com nota de implementação em `23/11`.
  2. Em `02_REALIZACOES`: corrigir filtros da CNN Custom (`32->64->128->256`), remover *Dual-Pooling* do `v08`, atualizar `BoxAccumulator` para `200 KB (8 B, uint16_t)` pós-Fase 1, e na Tabela 8 renomear a métrica para `Acurácia Global (ver nota de dataset)` explicando que a coluna 1 usou `550 brutas (v07)` e a coluna 3 usou `550 limpas (v08)` com `IDCT 1/4` (diferenciando `PSNR = ∞ dB` do Modo 7 Full IDCT).
  3. Em `03_DOCUMENTACAO_TECNICA`: atualizar `BoxAccumulator` para `200 KB` (`204.800 B`, `uint16_t`, `alignas(8)`), remover o link quebrado `error.txt` (substituindo por texto ilustrativo de log de boot), atualizar linha 394 para `gps_neo6m.cpp`, e corrigir a Tabela 9.2.B para explicitar `550 brutas` (`v07`) vs `550 limpas` (`v08`).
* **Critério de Verificação:** Zero links quebrados e paridade de todos os números entre os 3 documentos e `src/`.

#### [ ] Etapa `E5.2` — Harmonização da série `docs/07_mapeamento_desenvolvimento_e_arquitetura/` e `docs/README.md`
* **Arquivos e Linhas:**
  * [`docs/README.md`](file:///home/victor/projects/sugarcane/docs/README.md#L17-L106) (linhas 17, 101–102)
  * [`docs/07_mapeamento_desenvolvimento_e_arquitetura/00_INDICE_MAPEAMENTO_DO_PROJETO.md`](file:///home/victor/projects/sugarcane/docs/07_mapeamento_desenvolvimento_e_arquitetura/00_INDICE_MAPEAMENTO_DO_PROJETO.md#L5-L50) (linhas 5, 13, 25, 48, 50)
  * [`docs/07_mapeamento_desenvolvimento_e_arquitetura/01_ETAPAS_DE_DESENVOLVIMENTO_E_HISTORICO_DE_COMMITS.md`](file:///home/victor/projects/sugarcane/docs/07_mapeamento_desenvolvimento_e_arquitetura/01_ETAPAS_DE_DESENVOLVIMENTO_E_HISTORICO_DE_COMMITS.md#L3-L28) (linhas 3, 28)
  * [`docs/07_mapeamento_desenvolvimento_e_arquitetura/02_VIRADAS_DE_ARQUITETURA_E_DECISOES_TECNICAS.md`](file:///home/victor/projects/sugarcane/docs/07_mapeamento_desenvolvimento_e_arquitetura/02_VIRADAS_DE_ARQUITETURA_E_DECISOES_TECNICAS.md#L42-L96) (linhas 42, 89–95)
* **Problema Atual:**
  1. Os textos informam "73 commits até `49d53a8`", mas o commit que os adicionou (`130f981`) já elevou o total para **74 commits** (e a futura execução deste plano adicionará novos commits).
  2. `00_INDICE...` linha 48 rotula `82,36% (v07 Modo 0)` como `Acurácia (550 amostras limpas)`, e `02_VIRADAS...` linhas 89–95 usa cabeçalho `Acurácia Limpa` para `82,36%` (G1, bruto), `82,55%` (G2, bruto), `83,09%` (G3, bruto `v07`), `89,82%` (G4, limpo `v08`) e `78,03%` (G5, 132 limpas `v08`) sem diferenciar as amostras na coluna.
* **Correção Exata Proposta:**
  1. Atualizar a contagem de commits para `74 commits (até 130f981)` nos arquivos acima (incluindo `docs/README.md`).
  2. Em `00_INDICE...` (linha 48) e `02_VIRADAS...` (Seção 3), renomear a coluna para `Acurácia / Escopo Amostral` explicitando em cada linha o dataset exato (`550 brutas`, `550 limpas`, `132 limpas`) e diferenciando `PSNR = ∞ dB` (Modo 7 Full IDCT) do pipeline ativo com `IDCT 1/4`.
* **Critério de Verificação:** Contagem Git e escopos amostrais 100% consistentes em `docs/README.md` e `07_mapeamento...`.

#### [ ] Etapa `E5.3` — Atualização completa do `README.md` na raiz
* **Arquivo e Linhas:** [`README.md`](file:///home/victor/projects/sugarcane/README.md#L39-L202) (linhas 39–44, 53–61, 73, 118–123, 133–138, 162–202).
* **Problema Atual:**
  1. Linha 43 e linha 133 atribuem **`92,43%` (6.748 imagens, confiança 87,48%)** ao estado final com `283,4 ms` (misturando Teste 5B `v07` com Teste 7 `v08`).
  2. Linha 73 do diagrama Mermaid exibe `JPEG IDCT Scale 1/4 ou 1/8` (o código usa `1/4` ou `1/2`).
  3. Linha 135 afirma que `04_BENCHMARK_PSRAM80MHZ...` mede "ganho de ~10 ms ao realocar buffers para SRAM" (mede `-52,9 ms` da PSRAM 80 MHz + `-O2` + `v08`), e linha 136 afirma que `02_BENCHMARK_PIPELINE_DUAL_CORE...` analisa *Fork-Join* (analisa apenas o Macro-Pipeline FreeRTOS).
  4. Mapa de documentação (Seção 2), evolução de notebooks (Seção 4) e árvore de diretórios (Seção 7) não listam `docs/07_mapeamento_desenvolvimento_e_arquitetura/`, `06_ESTUDO_COMPARATIVO_VERSOES_MOBILENET...md`, `v10.ipynb`, `src/gps_neo6m.cpp/.h`, `src/Kconfig.projbuild` nem `frontend/`.
* **Correção Exata Proposta:**
  1. Reescrever linhas 39–44 e 133 com os números auditados reais do `v08` a `283,4 ms`: **`89,82%`** no lote limpo em silício (`550` fotos), **`89,41%`** em validação inédita `val/` (`1.076` fotos), **`82,26%`** (`5.551/6.748`) no primário bruto completo (com 614 colisões MD5) e **`3,13%`** no *Archive* (`9.269` fotos no total, `92,6 ms` dec global / `98,2 ms` primário).
  2. Corrigir linha 73 para `JPEG IDCT Scale 1/4 ou 1/2`.
  3. Corrigir descrições das linhas 135 e 136 conforme os relatórios reais.
  4. Atualizar Seções 2, 4 e 7 incluindo a série `07_mapeamento...`, estudo MobileNet (`06_...`), `v10.ipynb`, `src/gps_neo6m.*`, `src/Kconfig.projbuild` e `frontend/`.
* **Critério de Verificação:** Nenhuma menção a `92,43%` no `README.md`; árvore e links conferindo 100% com o repositório.

---

### Marco 6 (M6): Reconciliação da Produção Acadêmica (`tcc/`) e Fechamento Git

#### [ ] Etapa `E6.1` — Correção da Monografia ABNT (`tcc/capitulos/*.tex` e recompilação PDF)
* **Arquivos e Linhas:**
  * [`tcc/capitulos/01_introducao.tex`](file:///home/victor/projects/sugarcane/tcc/capitulos/01_introducao.tex#L46-L47) (linhas 46–47)
  * [`tcc/capitulos/03_metodologia.tex`](file:///home/victor/projects/sugarcane/tcc/capitulos/03_metodologia.tex#L91-L228) (linhas 91–102, 142–156, 217, 227)
  * [`tcc/capitulos/04_resultados_e_discussoes.tex`](file:///home/victor/projects/sugarcane/tcc/capitulos/04_resultados_e_discussoes.tex#L84-L155) (linhas 86, 143–153)
* **Problema Atual:**
  1. `01_introducao.tex`: cita `MobileNetV2 (α=0,75)` (real: `α=0,35`) e `LUT Q16` (inexistente no C++).
  2. `03_metodologia.tex`: descreve *Dual-Pooling* (`GlobalMaxPooling2D` + `Concatenate`) no `v08`, `s_src_to_dst_x[1024]` (real: `[4096]`), `BoxAccumulator` de 16 B (`uint32_t`, `400 KB`), tempo HIL de `1,04 s` (antigo Dual-Core) e enlace MAVLink via serial UART `115.200 baud` entre PC e ESP32-S3 (na bancada HIL real `hil_mavlink_simulator.py`, o MAVLink trafega em UDP `14550` no host e a comunicação com o ESP32-S3 é exclusivamente via Wi-Fi WebSocket).
  3. `04_resultados_e_discussoes.tex`: Tabela `\ref{tab:comparativo_v07_v08}` mistura `82,36%` (`v07` bruto) com `91,09%` (`v08` limpo) sem indicar os datasets; Tabela `\ref{tab:benchmark_hardware}` usa `82,36%` e `smut 4,0%` na coluna `Single-Core (Base)` do ESP32-S3 (esses são da simulação host XNNPACK; no silício no Teste 1 foram `82,55%` e `smut 6,0%`), e omite que `Final Otimizado (89,82%)` mudou para `550 limpas`.
* **Correção Exata Proposta:**
  1. Em `01_introducao.tex`: corrigir `α=0,75` → `α=0,35` e `LUT Q16` → `LUT espacial em SRAM e escala IDCT`.
  2. Em `03_metodologia.tex`: substituir *Dual-Pooling* por `GlobalAveragePooling2D + Dropout(0.30) + Dense(11)`; corrigir `[1024]` → `[4096]`; atualizar `BoxAccumulator` para `struct alignas(8)` com `uint16_t` (`200 KB`) e documentar `IDCT 1/4 e 1/2`; atualizar `1,04 s` → `~378 ms` (`94,2 + 283,3 ms`) e corrigir a topologia da bancada HIL para UDP `14550` (host) + WebSocket Wi-Fi (ESP32-S3).
  3. Em `04_resultados_e_discussoes.tex`: explicitar `550 brutas (v07)` vs `550 limpas (v08)` nas duas tabelas e corrigir `Single-Core (Base)` no ESP32-S3 para `82,55%` e `smut 6,0%` (`Dual-Core Base` também `6,0%`), recompilando `tcc/main.pdf` / `tcc/main_standalone.pdf` após as edições.
* **Critério de Verificação:** Compilação LaTeX limpa (`pdflatex`/`latexmk`) e aderência total aos CSVs e ao firmware.

#### [ ] Etapa `E6.2` — Reconciliação dos Artigos Científicos (`tcc/artigo_ifpe.tex` e `tcc/academic_paper_ars/`)
* **Arquivos e Linhas:**
  * [`tcc/artigo_ifpe.tex`](file:///home/victor/projects/sugarcane/tcc/artigo_ifpe.tex#L30-L290) (linhas 30, 35, 141, 149–157, 189–198, 208–230, 270–285)
  * [`tcc/academic_paper_ars/07_final_publication/manuscript_ars.tex`](file:///home/victor/projects/sugarcane/tcc/academic_paper_ars/07_final_publication/manuscript_ars.tex#L39-L245) (linhas 39, 47, 67, 93, 107, 111–120, 139, 178, 232–245) e arquivos de auditoria associados em `tcc/academic_paper_ars/`.
* **Problema Atual:**
  1. **`tcc/artigo_ifpe.tex`:** cita `214 duplicatas cruzadas` (contradizendo a própria Tabela 1 com `614`), inventa split `70/15/15`, `α=0,75`, pesos `3,50/2,80`, `label_smoothing=0,05`, `LUT Q16`, regra `>640 px`, e traz **Tabelas 2 e 5** com números que não existem em nenhum CSV (`Bilinear 2D`, `84,18%`, `5.710/6.748 = 84,62%`, `Rust = 90/514`).
  2. **`tcc/academic_paper_ars/07_final_publication/manuscript_ars.tex`:** reconciliou bem os CSVs na maioria das tabelas, mas ainda herda: `LUT Q16` (`inv_lut`), regra `>640 px` com `JPEG_SCALE_HALF`, `S_in=1,0 / Z_in=-128` (no TFLite real é `S_in=1/127.5, Z_in=0`), cabeça *Dual-Pooling* com pesos `3,50/2,80`, `val/ = 90,52%` (real: `89,41%`), `smut 4,0%` no Teste 1 em silício (no silício Teste 1 foi `6,0%`; `4,0%` foi no host Modo 0), e na Tabela 3 (`tab:silicio`) não explicita que `T5` rodou `v07` (bruto), `T6` `v08` (limpo), `T7` `v08` (bruto) e `T8` `v08` (132 limpas).
* **Correção Exata Proposta:**
  1. Reescrever as seções metodológicas e substituir as Tabelas 2 e 5 de `tcc/artigo_ifpe.tex` pelos dados reais auditados na Seção 2 deste plano (ou alinhá-lo integralmente à versão revisada de `manuscript_ars.tex`).
  2. Em `manuscript_ars.tex` (e nos arquivos de auditoria/rascunho de `tcc/academic_paper_ars/` caso o diretório seja mantido): remover `LUT Q16`, corrigir regra `IDCT 1/4 e 1/2`, corrigir `S_in = 1/127.5, Z_in = 0`, remover *Dual-Pooling* e pesos `3,50/2,80`, corrigir `val/` para `89,41%`, corrigir `smut` T1 para `6,0%`, e anotar modelo/dataset de cada linha em `tab:silicio`.
* **Critério de Verificação:** 100% dos números e algoritmos dos artigos reconciliados com os CSVs, `.tflite` e `src/image_processor.cpp`.

#### [ ] Etapa `E6.3` — Decisão sobre `tcc/academic_paper_ars/`, Auditoria Automatizada Final e Segurança Operacional
* **Escopo:** Raiz do repositório, `tcc/academic_paper_ars/` e verificação global pós-correções.
* **Ações Propostas:**
  1. **Decisão de Versionamento:** Definir explicitamente se `tcc/academic_paper_ars/` (atualmente `untracked`) será commitado no repositório ou movido/ignorado.
  2. **Auditoria Automatizada Pós-Correção:** Rodar script Python único verificando:
     * `0` links Markdown relativos ou `file://` quebrados em `README.md` e `docs/`;
     * `0` ocorrências de `MobileNetV3` / `MobileNetV3Small` fora de notas explícitas de errata histórica;
     * `0` ocorrências de `454/132`, `--use-clean`, `--url ws://` ou `92,43%` atribuída ao `v08`;
     * `py_compile` nos scripts Python, `pio test` / `pio run` e compilação LaTeX limpa.
  3. **Segurança Operacional (Ação Externa):** Confirmar rotação da senha da rede Wi-Fi local exposta nos commits anteriores a `4ee611d` (sem reescrita de histórico público a menos que explicitamente autorizada).
* **Critério de Verificação:** Suíte de verificação final retornando 0 erros em links, scripts, firmware e documentos.

---

## 5. Checklist Executiva de Aprovação

Marque os marcos ou etapas que autoriza executar na próxima etapa:

- [x] **Marco 1 (`M1`) — Scripts Geradores, Código C++ e Notebooks**
  - [x] `E1.1`: `model_inference_tests/run_evaluation_espnn_sram.py`
  - [x] `E1.2`: `model_inference_tests/run_evaluation_all_dataset.py`
  - [x] `E1.3`: `src/tflite_classifier.cpp` (comentário)
  - [x] `E1.4`: `notebooks/cane_disease_esp32s3_v09.ipynb` e `v10.ipynb`
- [x] **Marco 2 (`M2`) — Relatórios Primários de Benchmark e Processamento de Imagem**
  - [x] `E2.1`: `03_BENCHMARK_SRAM_FORK_JOIN_240MHZ_BRUTO_550.md` (`v07` real no Teste 5A)
  - [x] `E2.2`: `04_BENCHMARK_PSRAM80MHZ_V08_LIMPO_550.md` (contextualizar `550 limpas` vs `550 brutas`)
  - [x] `E2.3`: `05_BENCHMARK_EXAUSTIVO_DATASET_COMPLETO_9269.md` (`MobileNetV2` + decomposição)
  - [x] `E2.4`: `06_BENCHMARK_HOMOLOGACAO_FASE2_TELEMETRIA_132.md` (corrigir `454/132` e comparar vs T6)
  - [x] `E2.5`: `00_INDICE_E_CRONOLOGIA_DE_BENCHMARKS.md` (`v07` no T5, `89,41% val/`, CLI `--ip`/`--clean`)
  - [x] `E2.6`: `01_ANALISE_MATEMATICA...`, `03_BENCHMARK_8_MODOS...V08.md`, `04_ACELERACAO_IDCT...`
- [x] **Marco 3 (`M3`) — Hardware, Firmware, Pinagem GPS, Guia de Uso e HIL**
  - [x] `E3.1`: `01_OTIMIZACAO_SRAM_E_FORK_JOIN_DUAL_CORE_ESP_NN.md`
  - [x] `E3.2`: `02_FASE1_PSRAM_80MHZ_BOXACC8B_REDE_E_V08.md`
  - [x] `E3.3`: `03_ESPECIFICACAO_DASHBOARD...` e `04_FASE2_HOMOLOGACAO...` (pinagem `UART2 RX=18 TX=17`)
  - [x] `E3.4`: `04_GUIA_DE_USO_E_OPERACAO.md` (NVS/Kconfig, SoftAP, JSON real)
  - [x] `E3.5`: `01_CO_SIMULACAO_HIL_MAVLINK_E_MAPAS_DE_CALOR.md`
- [x] **Marco 4 (`M4`) — Engenharia de Dados, Teoria e Estatística**
  - [x] `E4.1`: `01_AUDITORIA_MD5_DATASET_E_TREINAMENTO_V08.md` (esclarecer *Dual-Pooling*)
  - [x] `E4.2`: `02_ABLACAO_MULTIESCALA_E_GRAFICOS_V09.md` e `06_ESTUDO_COMPARATIVO...` (11 classes, 10 MB, `284,4 ms`)
  - [x] `E4.3`: `03_FUNDAMENTACAO_QUANTIZACAO...` e `04_ROBUSTEZ_ESTATISTICA...` (remover `92,43%`, recalcular $\text{IC}_{95\%}$ em `val/`)
  - [x] `E4.4`: `05_ESTUDO_MUNDO_FECHADO_E_DETECCAO_OOD.md` (`int8_t`, `JPEGDEC`, `800 KB`)
- [x] **Marco 5 (`M5`) — Documentos Consolidadores, Série 07 e `README.md`**
  - [x] `E5.1`: `01_TIMELINE...`, `02_REALIZACOES...`, `03_DOCUMENTACAO_TECNICA...`
  - [x] `E5.2`: `docs/README.md` e série `07_mapeamento_desenvolvimento_e_arquitetura/`
  - [x] `E5.3`: `README.md` (raiz)
- [x] **Marco 6 (`M6`) — Produção Acadêmica (`tcc/`) e Fechamento Git**
  - [x] `E6.1`: `tcc/capitulos/01_introducao.tex`, `03_metodologia.tex`, `04_resultados_e_discussoes.tex` + PDF
  - [x] `E6.2`: `tcc/artigo_ifpe.tex` e `tcc/academic_paper_ars/`
  - [x] `E6.3`: Decisão sobre `tcc/academic_paper_ars/`, checagem automatizada global e rotação Wi-Fi
