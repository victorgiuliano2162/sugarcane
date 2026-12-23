# Plano Mestre de Próximas Etapas (Pós-Auditoria `2026-12-18`)

**Status:** 🟡 **Planejamento Criado (Aguardando Início de Execução por Etapa)**  
**Data:** `2026-12-18`  
**Base de Referência:** [05_ESTADO_ATUAL_LACUNAS_E_MATURIDADE.md](07_mapeamento_desenvolvimento_e_arquitetura/05_ESTADO_ATUAL_LACUNAS_E_MATURIDADE.md) · [05_PLANO_ACELERACAO_INFERENCIA_V11_ESP32S3.md](04_otimizacao_hardware_e_firmware/05_PLANO_ACELERACAO_INFERENCIA_V11_ESP32S3.md) · [09_AVALIACAO_ESTRATEGIA_V11_E_OPORTUNIDADES_DE_MELHORIA.md](02_engenharia_de_dados_e_modelos/09_AVALIACAO_ESTRATEGIA_V11_E_OPORTUNIDADES_DE_MELHORIA.md) · [10_PLANO_TESTES_EM_LOTE_QEMU_ESP32S3.md](05_testes_de_desempenho/10_PLANO_TESTES_EM_LOTE_QEMU_ESP32S3.md)

---

## 1. Contexto e Diagnóstico de Prontidão (`2026-12-18`)

### 1.1. O que já está concluído e verificado
- **Build & Firmware (`esp32-s3-devkitm-1`):** `platformio.ini` restaurado; `pio run -e esp32-s3-devkitm-1` **`[SUCCESS]`** (`RAM 21,7%`, `Flash 13,2%`); `MicroMutableOpResolver<7>` inclui `MAX_POOL_2D` (compatível com MobileNetV2 `v7–v11` e CNNs `v7`/`v8`); `esp-nn 1.4.2` oficial sem patch manual; `src/esp_nn_smp_worker.c` e `sdkconfig.esp32s3` removidos.
- **Modelo Ativo e Aliases:** `data/model_mbnet_int8.tflite` e `models/v11/CAMPEAO_TEMPO_REAL_*` alinhados ao modelo **`01` (`MobileNetV2 α=0.35 @ 192×192`, 6 classes `v11`)**.
- **Frontend & LittleFS:** mocks legados removidos dos 5 componentes Vue (`??`/`Number.isFinite`), `WifiConfigCard.vue` integrado e `data/www/` exportado em **gzip-only (`94,0 KB`, `-67,4%`)**.
- **Testes, Scripts & CI:** `include/image_math.h` compartilhado com `test/test_image_math/test_main.cpp`; `pio test -e native` **`[PASSED]`**; `.github/workflows/ci.yml` com 3 jobs (`frontend`, `tests-and-checks`, `firmware`); `scripts/test_inference.py` atualizado para `v11` + `ai_edge_litert`; HIL/SIG com `--taxonomy v11|v08` (padrão `v11`); scripts em `model_inference_tests/` parametrizados via variáveis de ambiente (`SUGARCANE_D1_ROOT`, `SUGARCANE_D2_ROOT`, `SUGARCANE_D3_ROOT`, `SUGARCANE_MODELS_DIR`, `SUGARCANE_OUT_DIR`, `SUGARCANE_PARITY_REPORT`).
- **Documentação & TCC:** `docs/README.md` indexa 100% dos documentos; **733 links `file://`** convertidos para relativos (`0` quebrados, `0` `file://`); mapeamento `07` atualizado (88 commits + working tree); título do notebook `v07` corrigido; `tcc/artigo_ifpe.pdf` recompilado com **`0` citações indefinidas**.

### 1.2. Prontidão verificada do ambiente local
- **Pronto para execução imediata no PC (sem placa física e sem GPU):**
  - Os 3 datasets lógicos (`D1`, `D2`, `D3`) estão disponíveis localmente (configuráveis via `SUGARCANE_D1_ROOT`, `SUGARCANE_D2_ROOT`, `SUGARCANE_D3_ROOT`).
  - `Docker 29.10`, `kubectl` e `k3s` estão instalados e acessíveis localmente.
- **Pendente de conexão física / ferramenta:**
  - Nenhuma porta serial USB (`/dev/ttyACM*` ou `/dev/ttyUSB*`) conectada no momento — bloqueia temporariamente as medições em silício (`Etapas 3 e 4`).
  - `qemu-system-xtensa` ainda não está instalado no host (será empacotado em container Docker na `Etapa 2`).

---

## 2. Visão Geral e Grafo de Dependências

```mermaid
flowchart TD
    E0["Etapa 0 · Higiene da Raiz & 4 Commits Baseline\n(PC Local · Imediato)"]
    E1["Etapa 1 · Auditoria F0 (D1×D3 dHash, D2-B1, OOD)\n(PC Local · Zero GPU · Zero Placa)"]
    E2["Etapa 2 · QEMU Batch Runner (Docker → k3s)\n(PC Local · Zero Placa)"]
    E3["Etapa 3 · Baseline M0 + Paridade 08 + T6 + MicroProfiler\n(ESP32-S3 USB)"]
    E4["Etapa 4 · Ablação M1 (Cache/QIO) + Tuning M2\n(ESP32-S3 USB)"]
    E5["Etapa 5 · Co-Design & Treino v12 (F1–F5 + M3)\n(GPU + QEMU + ESP32-S3)"]
    E6["Etapa 6 (Opcional) · PoC Runtime ESP-DL (M4)\n(PC + ESP32-S3 USB)"]
    E7["Etapa 7 · Promoção Docs + Piloto Campo + TCC v11/v12\n(PC + Campo)"]

    E0 --> E1
    E0 --> E2
    E0 --> E3
    E3 --> E4
    E1 --> E5
    E2 --> E5
    E3 --> E5
    E4 --> E5
    E4 --> E6
    E5 --> E7
    E6 --> E7
```

| Etapa | Título | Recursos Exigidos | Prioridade | Dependências |
| :-: | :--- | :---: | :-: | :--- |
| **0** | Higiene da Raiz, Segredos e Consolidação Git | `PC Local` | **Imediata** | — |
| **1** | Auditoria Científica Cruzada dos Datasets (`F0`) | `PC Local` (Zero GPU) | Alta | Etapa 0 |
| **2** | Emulação em Lote via QEMU (`Docker → k3s`) | `PC Local` (Docker/`k3s`) | Média | Etapa 0 |
| **3** | Baseline `M0`, Paridade `08`, `T6` e `MicroProfiler` | `ESP32-S3 USB` | Alta | Etapa 0 |
| **4** | Aceleração Zero-Retreino (`M1` Cache/QIO + `M2.3/M2.4`) | `ESP32-S3 USB` | Alta | Etapa 3 |
| **5** | Co-Design e Treinamento `v12` (`F1–F5` + `M3`) | `GPU` + `QEMU` + `ESP32-S3` | Alta | Etapas 1, 2, 3, 4 |
| **6** | PoC Runtime Nativo `ESP-DL` (`M4` — Opcional) | `PC Local` + `ESP32-S3 USB` | Baixa | Etapa 4 |
| **7** | Consolidação Documental, Piloto de Campo e TCC | `PC Local` + `Campo` | Média | Etapas 5 (e 6) |

---

## 3. Detalhamento das Etapas

### Etapa 0 — Higiene da Raiz, Governança de Segredos e Consolidação Git
**Recursos:** `PC Local` · **Objetivo:** congelar o *working tree* saneado em commits atômicos antes de iniciar novos experimentos.

- [ ] **0.1** Mover ou remover manualmente da raiz os 10 arquivos não rastreados da PoC RAG (`00-visao-geral.md`..`09-refinamentos-e-entrega.md`).
- [ ] **0.2** Definir o destino de `analise-teste/` no Git (recomenda-se adicioná-la ao `.gitignore` como artefato comparativo local até a decisão de promoção na Etapa 7).
- [ ] **0.3** Separar os ~70 arquivos modificados/novos em **4 commits atômicos**:
  1. `feat(firmware,wifi,profiler)`: Wi-Fi web (`/api/wifi/*`, `APSTA`), telemetria oportunista `5 s`, `/api/tasks`, `[env:esp32-s3-profile]`, `MicroMutableOpResolver<7>` (`MAX_POOL_2D`), `include/image_math.h`, remoção de `sdkconfig.esp32s3`.
  2. `feat(frontend)`: `WifiConfigCard.vue`, remoção de fallbacks mockados nos 5 componentes Vue e `data/www/` gzip-only (`94,0 KB`).
  3. `test(ci,scripts,models)`: `[env:native]` + `test_main.cpp`, `.github/workflows/ci.yml` (3 jobs), `test_inference.py`, `profile_tasks.py`, `plot_class_distributions_and_extremes.py`, `--taxonomy v11|v08` em HIL/SIG, variáveis de ambiente em `model_inference_tests/`, alinhamento de `data/model_mbnet_int8.tflite` + `CAMPEAO_TEMPO_REAL_*` ao modelo `01`.
  4. `docs(v11,tcc)`: planos/relatórios novos, `graficos_v11_baseline/`, indexação completa em `docs/README.md`, conversão de 733 links para relativos, atualização do mapeamento `07` (88 commits), título do notebook `v07` e `tcc/artigo_ifpe.pdf` recompilado.
- [ ] **0.4 (Gate de segurança pré-push):** antes de executar `git push` para qualquer remoto externo/público, zerar `CONFIG_SUGARCANE_WIFI_STA_SSID` e `CONFIG_SUGARCANE_WIFI_STA_PASS` nos `sdkconfig*` e limpar os defaults `#ifndef` em `src/wifi_setup.cpp` (L19–24). *(Enquanto mantidos localmente para bancada, não publicar em repositório público.)*

**Critério de Aceite:** `git status` limpo (sem mistura de entregas), `pio test -e native` verde, `py_compile` OK e `0` links quebrados/absolutos `file://`.

---

### Etapa 1 — Auditoria Científica Cruzada dos Datasets (`F0`)
**Recursos:** `PC Local` (Zero GPU, Zero Placa) · **Referência:** [09_AVALIACAO_ESTRATEGIA_V11_E_OPORTUNIDADES_DE_MELHORIA.md](02_engenharia_de_dados_e_modelos/09_AVALIACAO_ESTRATEGIA_V11_E_OPORTUNIDADES_DE_MELHORIA.md)  
**Objetivo:** validar a integridade dos conjuntos `D2-B1` e `D3` antes de gastar tempo de GPU na `v12`.

- [x] **1.1** Calcular `dHash` invariante a $D_4$ cruzado entre **`D1 × D3`** e **`D1 × D2`** para medir a fração exata de quase-duplicatas (`22/12/2026`: comprovado `D3 ⊂ D1` em `100%` com `d ≤ 4`, `99,33%` com `d = 0`; `D2` independente).
- [x] **1.2** Auditar visual e estatisticamente a equivalência de classes assumida em **`D2-B1`** (`22/12/2026`: prancha `fig_f0_prancha_d1_vs_d2_b1.png` + matriz de confusão confirmando *domain shift* extremo de enquadramento/fundo).
- [x] **1.3** Recalcular nos CSVs `v11_0*_P1.csv` o **`AUROC OOD`**, **`FPR@95%TPR`** e **`ECE`** desagregando **`D1 vs D2-B3`** (`86,25%` no campeão `01`) de **`D2-B1 vs D2-B3`** (`52,34%`).

**Entregáveis:** `scripts/audit_cross_dataset_f0.py` e `docs/02_engenharia_de_dados_e_modelos/10_AUDITORIA_CRUZADA_DATASETS_F0_D1_D2_D3.md`.  
**Critério de Aceite:** fração de sobreposição `D1×D3` reportada, nova acurácia `D2-B1` recalculada apenas sobre classes verificadas e métricas OOD separadas por regime.

---

### Etapa 2 — Emulação em Lote no ESP32-S3 via QEMU (`Docker → k3s`)
**Recursos:** `PC Local` (`Docker 29.10` + `kubectl`/`k3s`) · **Referência:** [10_PLANO_TESTES_EM_LOTE_QEMU_ESP32S3.md](05_testes_de_desempenho/10_PLANO_TESTES_EM_LOTE_QEMU_ESP32S3.md)  
**Objetivo:** viabilizar triagem funcional e de memória de múltiplas arquiteturas em paralelo no PC, sem depender da placa física.

- [ ] **2.1** Criar `Dockerfile` (`sugarcane-qemu-runner`) com `qemu-system-xtensa` (`-M esp32s3`), `esptool`, `mklittlefs` e ambiente Python stateless, compatível com execução sem `--privileged`.
- [ ] **2.2** Adicionar `[env:esp32s3-qemu]` no `platformio.ini`, `sdkconfig.qemu` e guardas `#ifdef QEMU_MODE` (`open_eth`, sensor térmico fixo em `25,0 °C`, bypass de GPS/mDNS) sem alterar o build físico.
- [ ] **2.3** Executar *smoke test* de paridade em `127.0.0.1:8080` com 60 imagens de `D1` usando:
  - o modelo **`01` (`MobileNetV2 α=0.35 @ 192×192`)**; e
  - **1 CNN `v08`** (validando em runtime o operador `MAX_POOL_2D` recém-habilitado).
- [ ] **2.4** Implementar `scripts/qemu_batch_runner.py` + manifesto JSON/YAML de arquiteturas para execução paralela em containers Docker.
- [ ] **2.5** Criar manifestos `k8s/` (`ConfigMap`, `PVC`, `Job` com `completionMode: Indexed` + Job agregador) e validar ponta a ponta no `k3s` local.

**Critério de Aceite:** `GET /api/status` responde via `open_eth`, `esp-nn` roda sem *panic*, CNN `v08` carrega sem operador faltante e os CSVs produzidos pelo `k3s` reproduzem a execução em Docker.

---

### Etapa 3 — Fechamento do Baseline `M0`, Perfilamento `T6` e `MicroProfiler`
**Recursos:** `ESP32-S3 USB` (`/dev/ttyACM0`) · **Referência:** [05_PLANO_ACELERACAO_INFERENCIA_V11_ESP32S3.md](04_otimizacao_hardware_e_firmware/05_PLANO_ACELERACAO_INFERENCIA_V11_ESP32S3.md)  
**Objetivo:** substituir as células `*a medir*` das Tabelas **5.1** e **5.2** por medições reais do firmware atual com núcleos fixados.

- [ ] **3.1** Gravar firmware e LittleFS (`pio run -e esp32-s3-devkitm-1 -t upload` e `-t uploadfs`) e rodar **`T1`** (`/api/status` confirmando `192×192`, `6` classes, `worker_scratch_in_sram == true`) + **`T5`** (`/api/wifi/scan`, `/api/wifi/status` e Dashboard servido apenas em `.gz`).
- [ ] **3.2** Reexecutar `model_inference_tests/run_silicon_parity_v11.py` (**`T2`**) para atualizar [08_PARIDADE_SILICIO_PC_VS_ESP32S3_V11.md](05_testes_de_desempenho/08_PARIDADE_SILICIO_PC_VS_ESP32S3_V11.md) com os números oficiais de núcleos fixados (`~405 ms`, substituindo os `454,3 ms` da rodada SMP revertida).
- [ ] **3.3** Executar **`T3`** (`2 × 100` frames: `benchmark_mode=true` vs `false` com Dashboard aberto) validando `σ <= 3,0 ms` e diferença `< 3 ms` da telemetria oportunista.
- [ ] **3.4** Executar `scripts/profile_tasks.py` (**`T6`**) na Camada A (`[env:esp32-s3-devkitm-1]`) e na Camada B (`[env:esp32-s3-profile]`), preenchendo a **Tabela 5.2** (CPU %, Stack High-Water e Heap SRAM/PSRAM por task) e validando overhead `<= 1,5 ms`. *(Retornar ao ambiente de produção após coletar a Camada B.)*
- [ ] **3.5** Instrumentar `#ifdef ENABLE_TFLM_PROFILER` (**`M2.1`**) em `src/tflite_classifier.cpp` e publicar o ranking Top-10 operadores mais lentos da `MobileNetV2 α=0.35 @ 192×192` (desativando a flag ao concluir).

**Critério de Aceite:** `Inf. Média <= 408 ms`, `Match Top-1 >= 95,00%`, `sram_min_free >= 50 KB`, overhead `RunTimeStats <= 1,5 ms` e mapa de custo por operador publicado.

---

### Etapa 4 — Aceleração de Firmware Zero-Retreino (`M1` + `M2.3/M2.4`)
**Recursos:** `ESP32-S3 USB` · **Referência:** [05_PLANO_ACELERACAO_INFERENCIA_V11_ESP32S3.md](04_otimizacao_hardware_e_firmware/05_PLANO_ACELERACAO_INFERENCIA_V11_ESP32S3.md)  
**Objetivo:** reduzir a latência de inferência e decodificação sem alterar pesos do modelo, mantendo apenas mudanças com ganho comprovado.

- [ ] **4.1** Ablação controlada (`T1 + T3` a cada sub-etapa, mantendo rollback imediato):
  - `M1.1`: `DATA_CACHE_LINE_64B` (cache `32 KB`)
  - `M1.2`: `DATA_CACHE_64KB` + `DATA_CACHE_LINE_64B` (com degraus `{52, 48, 40, 32, 28} KB` no *scratch* se necessário)
  - `M1.3`: `CONFIG_COMPILER_OPTIMIZATION_ASSERTIONS_DISABLE=y`
  - `M1.4`: `CONFIG_ESPTOOLPY_FLASHMODE_QIO=y` (reverter para `DIO` caso falhe boot)
- [ ] **4.2** **Tuning de memória (`M2.3`):** redimensionar stacks com folga `>= 30%` guiado por `T6` e avaliar arena enxuta de produção (`768–1024 KB`) vs multi-modelo (`2432 KB`).
- [ ] **4.3** **Auditoria de decode JPEG (`M2.4`):** separar tempo de IDCT vs `BoxAccumulator` (`192×192`), buscando `< 115 ms` com paridade `T2 >= 95,00%`.

**Critério de Aceite:** meta `Inf. Média <= 340–365 ms`, `worker_scratch_in_sram == true`, `sram_min_free >= 24 KB` e `Match Top-1 == 95,00%`.

---

### Etapa 5 — Co-Design e Treinamento da Geração `v12` (`F1–F5` + `M3`)
**Recursos:** `GPU` + `QEMU` (Etapa 2) + `ESP32-S3 USB` · **Referências:** [09_AVALIACAO_ESTRATEGIA_V11_E_OPORTUNIDADES_DE_MELHORIA.md](02_engenharia_de_dados_e_modelos/09_AVALIACAO_ESTRATEGIA_V11_E_OPORTUNIDADES_DE_MELHORIA.md) e [05_PLANO_ACELERACAO_INFERENCIA_V11_ESP32S3.md](04_otimizacao_hardware_e_firmware/05_PLANO_ACELERACAO_INFERENCIA_V11_ESP32S3.md)  
**Objetivo:** atacar simultaneamente velocidade (`Conv1×1 → 1280`), gap F32→INT8, *worst-class* (`Mosaic`/`Yellow`) e generalização fora do domínio.

- [ ] **5.1** Criar `notebooks/cane_disease_esp32s3_v12.ipynb` focado apenas em **`α=0.35`**:
  - Corte da projeção final `Conv1×1` de **`1280 → 256/320` canais** (`M3.1`).
  - Comparativo controlado **`192×192` vs `160×160`** (`M3.2`), guiado pelo `MicroProfiler` da Etapa 3.5.
- [ ] **5.2** Adicionar augmentation fotométrica (brilho, saturação, matiz, *blur*, *random erasing*) + MixUp leve (`F1`) e treino multi-domínio nas classes verificadas na Etapa 1 (`F2`), calibrando o QAT para fechar o gap **F32→INT8 `<= 2,0 pp`** (`F3`).
- [ ] **5.3** Avaliar mecanismo explícito de rejeição OOD (`F4`: escore calibrado de energia/entropia vs 7ª classe `Background_OOD`, atualizando `LABELS[]` se virar 7 classes).
- [ ] **5.4** Protocolo *multi-seed* (`≥ 3` seeds, $\text{IC}_{95\%}$ e boxplots `M12` via `scripts/plot_class_distributions_and_extremes.py`), triagem em lote no QEMU e homologação final no ESP32-S3 físico (**`T2 + T3 + T4 P1 + T6`**).

**Critério de Aceite:** `D1 Top-1 >= 86,5%`, `D1 F1-Macro >= 86,5%`, `D1 ECE <= 3,0%`, `Gap F32→INT8 <= 2,0 pp`, `D2-B1 (verificado) >= +10 pp` vs `v11`, `AUROC OOD >= 85%` (alvo `F4`), falso alarme `Healthy→doença <= 20%`, sem regressão na pior classe (`Mosaic`/`Yellow`) e inferência `<= 270 ms` (ciclo `<= 400 ms`).

---

### Etapa 6 (Opcional) — Prova de Conceito com Runtime Nativo `ESP-DL` (`M4`)
**Recursos:** `PC Local` + `ESP32-S3 USB` · **Referência:** [05_PLANO_ACELERACAO_INFERENCIA_V11_ESP32S3.md](04_otimizacao_hardware_e_firmware/05_PLANO_ACELERACAO_INFERENCIA_V11_ESP32S3.md)  
**Objetivo:** avaliar se substituir o TFLite Micro pelo runtime nativo `espressif/esp-dl` traz ganho que justifique a manutenção adicional.

- [x] **6.1** Converter o modelo campeão (`v11` `01`) via `.tflite → ONNX → esp-ppq → .espdl` (`23/12/2026`: Mixed INT8 + 4× INT16, `500 KB`, `PPQ Acc = 91,67%`).
- [x] **6.2** Criar `[env:esp32-s3-espdl]` isolado implementando [`src/espdl_classifier.cpp`](../src/espdl_classifier.cpp) atrás de `src/tflite_classifier.h`.
- [x] **6.3** Comparar ponta a ponta contra TFLite Micro otimizado (`T1 + T2 + T3 + T6`: **`164,1 ms`** vs `371,6 ms` = **`-55,8%`**, `3,31 FPS`, `65,0 KB` SRAM mín., `T2 = 95,00%` match / `93,33%` Acc — **GO aprovado**; falta apenas `T4 P1` de `1.200` imagens).

**Critério de Aceite (Go / No-Go):** adoção apenas se reduzir a latência de inferência em **`>= 25%`**, mantiver `D1 Top-1`/`F1` dentro de **`± 1,0 pp`** e `sram_min_free >= 24 KB` em 1.200 inferências contínuas.

---

### Etapa 7 — Consolidação Documental Oficial, Piloto de Campo e TCC
**Recursos:** `PC Local` + `Campo`  
**Objetivo:** encerrar o ciclo técnico e acadêmico com documentação unificada e validação externa real.

- [ ] **7.1** Decidir promoção seletiva dos artefatos de `analise-teste/` para a estrutura oficial (`context/` no formato *Keep the Why*, diagramas HTML animados `dashmotion` e guias rápidos Diátaxis ligados aos relatórios profundos em `docs/`).
- [ ] **7.2** Executar teste piloto de campo (`M11`) com fotos reais capturadas sob iluminação natural variada (**meta:** acerto `>= 75%`).
- [ ] **7.3** Redigir e compilar a seção ou apêndice **`v11`/`v12`** em `tcc/` (monografia ABNT, `artigo_ifpe.tex` e/ou `academic_paper_ars`), atualizando métricas finais, `T6` e `M1–M4`.

**Critério de Aceite:** `0` citações indefinidas nos PDFs compilados, `0` links quebrados ou `file://` em `README.md` + `docs/` e resultados de campo registrados em CSV/relatório.

---

## 4. Ordem Prática Sugerida (Imediato)

- **Se o ESP32-S3 NÃO estiver conectado agora:** execute **`Etapa 0`** → **`Etapa 1 (Auditoria F0)`** → **`Etapa 2 (Fases 2.1–2.3 do QEMU em Docker)`**.
- **Quando o ESP32-S3 estiver conectado na USB:** execute **`Etapa 0`** → **`Etapa 3 (M0 + T2 + T3 + T6 + MicroProfiler)`** → **`Etapa 4 (Ablação M1 + Tuning M2)`**.
