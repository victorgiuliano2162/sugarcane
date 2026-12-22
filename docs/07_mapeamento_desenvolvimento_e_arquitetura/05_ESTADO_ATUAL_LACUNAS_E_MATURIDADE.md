# Estado Atual, Lacunas e Maturidade — Projeto Sugarcane

Este documento avalia a maturidade do projeto `sugarcane` após **88 commits** (`bee0b70` → `952da03`) e as correções aplicadas no working tree em **`2026-12-18`**.

---

## 1. Evolução desde o Mapeamento Inicial (`#74` → `#88` + Working Tree)

Os **14 commits `#75–#88` (`2026-11-28` a `2026-12-03`)** e as alterações locais subsequentes trouxeram as seguintes mudanças estruturais:

- **`13cf99e`–`49e1678` (`28/11`):** correções de metadados MobileNetV2, artefatos `v07–v10`, auditoria documental (`M2–M5`), reconciliação do TCC e `academic_paper_ars`.
- **`4df9696`–`9b257a9` (`29/11`):** migração completa para **`v11` (6 classes)**, dimensões dinâmicas (`192`/`224`), hot-swap `POST /api/upload-model`, `select_model`, `benchmark_mode`, bateria multi-dataset (`7.200` inferências reais `P1`) e paridade em silício.
- **`ca7ecaf`–`952da03` (`03/12`):** `README.md` atualizado para `v11`, consolidação de `09_BENCHMARK` e plano QEMU (`10_PLANO_TESTES_EM_LOTE_QEMU_ESP32S3.md`).
- **Working tree (`05/12`–`18/12`):**
  - Modelo ativo `data/model_mbnet_int8.tflite` e aliases `CAMPEAO_TEMPO_REAL_*` alinhados para o modelo **`01` (`α=0.35 @ 192×192`, `404,8 ms` inf., `D1 = 87,50%`, `D2-B1 = 21,00%`, `AUROC OOD = 67,85%`)**.
  - Telemetria oportunista `5 s` (prio `1`) e `gps_task` (prio `1`); provisionamento Wi-Fi web (`WIFI_MODE_APSTA`, `/api/wifi/*`, `WifiConfigCard.vue`) e perfilamento FreeRTOS T6 (`/api/tasks`, `[env:esp32-s3-profile]`, `scripts/profile_tasks.py`).
  - Experimento SMP (`src/esp_nn_smp_worker.c`) **descartado e removido** após regressão de `+11,7%` a `+13,3%`; `sdkconfig.esp32s3` legado removido.
  - **`platformio.ini` (L10–13)** restaurado; **`MicroMutableOpResolver<7>`** agora inclui `MAX_POOL_2D` (suporte às CNNs `v7`/`v8` em QEMU).
  - **5 componentes Vue** limpos (removidos mocks de Recife, RAM fictícia e latências `v08`); `data/www/` passou a gravar **apenas `.gz` (`94,0 KB`)**.
  - **Testes & CI:** `include/image_math.h` extraído e compartilhado entre `image_processor.cpp` e `test/test_image_math/test_main.cpp`; `[env:native]` adicionado; `.github/workflows/ci.yml` executa `pio test -e native`, `py_compile` e verificação de links relativos.
  - **Scripts:** `test_inference.py` corrigido para `v11` + `ai_edge_litert`; `hil_mavlink_simulator.py` e `generate_infestation_heatmaps.py` suportam `--taxonomy v11|v08` (padrão `v11`); scripts em `model_inference_tests/` aceitam variáveis de ambiente (`SUGARCANE_D1_ROOT`, `D2_ROOT`, `D3_ROOT`, `MODELS_DIR`, `OUT_DIR`).
  - **Documentação:** `docs/README.md` indexa 100% dos documentos; links `file://` convertidos para relativos em `README.md` e `docs/`; título interno do notebook `v07` corrigido; `tcc/artigo_ifpe.pdf` recompilado com `0` citações indefinidas.

---

## 2. Matriz de Maturidade por Subsistema

| Subsistema | Status | Evidência / Validação |
| :--- | :---: | :--- |
| **Motor Neural (`tflite_classifier.cpp`)** | **Validado em Silício (`v11`)** | `404,8 ± 1,0 ms` (`01`), `7.200` inferências (`P1`), `esp-nn 1.4.2` oficial (sem patch manual), `MAX_POOL_2D` habilitado. |
| **Processamento JPEG (`image_processor.cpp`)** | **Validado em Silício** | Opção C (`RGB8888 + IDCT + BoxAvg 8B`), `139,5 ms` (`192×192`), matemática compartilhada via `include/image_math.h`. |
| **Rede, Wi-Fi Web & Provisionamento** | **Implementado** | `WIFI_MODE_APSTA`, scan, NVS, mDNS, SNTP e `/api/wifi/*`. *(Credenciais locais e auth aberta mantidas intencionalmente para bancada.)* |
| **GPS NEO-6M (`gps_neo6m.cpp`)** | **Implementado** | UART2 `9600 bps`, NMEA `$GxGGA`, prioridade `1`. |
| **Frontend SPA (`frontend/` → `data/www/`)** | **Atualizado (gzip-only)** | `94,0 KB` `.gz` (sem cópias raw), `WifiConfigCard.vue`, taxonomia `v11` (6 classes), sem fallbacks mockados. |
| **Ciência de Dados (`notebooks/v07..v11`)** | **`v11` em Produção (`01`)** | `19.086` imagens limpas em `12.520` grupos; alias `CAMPEAO_TEMPO_REAL_*` alinhado ao modelo `01`. |
| **Co-Simulação HIL & SIG (`scripts/`)** | **Atualizado (`v11`/`v08`)** | `--taxonomy v11|v08` (padrão `v11`) + env vars de dataset. |
| **Testes & CI (`.github/workflows/ci.yml`)** | **Ativo e Expandido** | `npm run build`, `pio run`, `pio test -e native`, `py_compile` e validador de links Markdown. |
| **Monografia & Artigos (`tcc/`)** | **Escopo `v08` (0 erros bib.)** | 3 manuscritos com `0` citações indefinidas; seção/apêndice `v11` planejado para etapa futura. |

---

## 3. Pendências Intencionalmente Mantidas / Futuras

1. **Segurança em bancada (adiada por decisão):** credenciais Wi-Fi em `sdkconfig.*`/`src/wifi_setup.cpp` e ausência de token em `POST /api/wifi/connect` + `auth_token` padrão em `App.vue` permanecem inalterados enquanto o uso for apenas em rede local isolada. **Antes de publicar ou usar em campo**, sanitizar credenciais e exigir autenticação.
2. **Higiene local da raiz:** 10 arquivos Markdown não rastreados de uma PoC RAG (`00-visao-geral.md`..`09-refinamentos-e-entrega.md`) aguardam movimentação/limpeza manual pelo autor.
3. **TCC (`v11`):** planejar seção ou apêndice cobrindo o ciclo experimental `v11` (6 classes, `7.200` inferências, paridade e OOD).
4. **Robustez científica (`v12`):** auditoria `D2-B1`/`D3`, treino multi-domínio, detecção explícita de OOD, redução da projeção final `1280 → 256/320`, validação em campo e execução do lote QEMU (`10_PLANO_TESTES_EM_LOTE_QEMU_ESP32S3.md`).
