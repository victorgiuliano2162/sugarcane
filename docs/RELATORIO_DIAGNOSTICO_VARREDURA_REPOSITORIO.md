# Relatório de Diagnóstico — Varredura Sistêmica do Repositório (`HEAD: 952da03`)

**Data:** 2026-12-03  
**Escopo Executado:** Fase Diagnóstica (somente leitura) das **Ondas 1, 2, 3, 4 e 6** de [PLANO_ANALISE_E_INTERVENCAO_REPOSITORIO.md](PLANO_ANALISE_E_INTERVENCAO_REPOSITORIO.md)  
**Metodologia Aplicada:** `systematic-debugging` (evidência e causa raiz sem suposições) + `verification-before-completion` (comandos frescos rodados e inspecionados).

---

## 1. Resumo Executivo das Verificações Rodadas

| Onda | Verificação Executada | Resultado | Status |
| :---: | :--- | :--- | :-: |
| **1** | `pio run` (build completo ESP32-S3) | `exit 0` (`24,61 s`, RAM `21,5%`, Flash `12,8%`), **porém expôs credenciais Wi-Fi no `sdkconfig` rastreado** | ⚠️ **P0** |
| **1** | Hash `managed_components/espressif__esp-nn/.component_hash` vs `dependencies.lock` | Match exato (`8411b307...`, `esp-nn 1.4.2` oficial — **sem patch manual frágil**) | ✅ **OK** |
| **2** | `cd frontend && npm run build` | `exit 0` (`1,68 s`, `index.js 82,71 kB gz`), porém bugs funcionais confirmados em `App.vue` + testes desacoplados | ⚠️ **P1** |
| **3** | `python3 -m py_compile model_inference_tests/*.py scripts/*.py` | `exit 0` (`PY_COMPILE_OK`), porém **`scripts/test_inference.py` quebra em runtime** e `hil_mavlink_simulator.py` está na taxonomia `v08` | 🚨 **P0** |
| **4** | Inspeção FlatBuffer/LiteRT nos **26 arquivos `.tflite`** (`data/` + `models/`) | 100% carregam; `MobileNetV2` (`v7–v11`): `0` ops faltantes; `CNN` (`v7–v8`): exige `MAX_POOL_2D` ausente no firmware | ⚠️ **P1** |
| **6** | Varredura de links em **47 arquivos `.md`** + logs LaTeX em `tcc/` | **`0` links Markdown quebrados**; **`55` citações indefinidas em `tcc/artigo_ifpe.log`**; `5` docs fora de `docs/README.md` | 🚨 **P0** |

---

## 2. Achados Críticos (`P0` — Corrigir Primeiro)

### `P0-1` · Credenciais Wi-Fi reais rastreadas no Git em `sdkconfig.esp32-s3-devkitm-1`
* **Evidência:** `git ls-files 'sdkconfig*'` confirma que [sdkconfig.esp32-s3-devkitm-1](../sdkconfig.esp32-s3-devkitm-1#L1103-L1105) está versionado no `HEAD`, contendo:
  * Linha 1103: `CONFIG_SUGARCANE_WIFI_STA_SSID` preenchido em texto claro;
  * Linha 1105: `CONFIG_SUGARCANE_WIFI_STA_PASS` preenchido em texto claro;
  * O próprio `pio run` imprime o alerta sobrescrevendo o `default ""` de [src/Kconfig.projbuild](../src/Kconfig.projbuild#L3-L14).
* **Causa Raiz:** O commit `61ddbac` (`29/11`) versionou o `sdkconfig.esp32-s3-devkitm-1` gerado localmente com credenciais preenchidas, revertendo o saneamento de segurança feito em `23/11`.
* **Intervenção Recomendada:** Zerar `CONFIG_SUGARCANE_WIFI_STA_SSID=""` e `CONFIG_SUGARCANE_WIFI_STA_PASS=""` no `sdkconfig.esp32-s3-devkitm-1` (mantendo credenciais locais apenas via NVS ou `sdkconfig.defaults.local` já listado no `.gitignore`) e rotacionar a senha na rede local.

---

### `P0-2` · `scripts/test_inference.py` quebra em execução local e remota (`--esp32`)
* **Evidência:** [scripts/test_inference.py](../scripts/test_inference.py) apresenta **4 falhas encadeadas** contra o estado atual do projeto (`data/model_mbnet_int8.tflite` = `v11` `224×224`, 6 classes, `.venv` com `ai_edge_litert`):
  1. **Modo `--esp32` (L94 vs L132):** `classify_esp32_async()` chama `asyncio.wait_for(...)` na linha 94, mas `import asyncio` só ocorre **como variável local dentro de `main()`** (linha 132) → **`NameError: name 'asyncio' is not defined`**.
  2. **Modo local — Resolução (L44/L65):** `preprocess_box_avg()` fixa `target_size=(160, 160)`, enquanto `data/model_mbnet_int8.tflite` exige `[1, 224, 224, 3]` → **`ValueError` de dimensão**.
  3. **Modo local — Classes (L22–26/L80):** `LABELS` fixa **11 classes (`v08`)**, enquanto o modelo ativo retorna `out=[1, 6]` → **`IndexError`**.
  4. **Modo local — Runtime (L29–36):** Tenta importar apenas `tflite_runtime` e `tensorflow.lite`, ignorando `ai_edge_litert` (runtime efetivo do `.venv`).
* **Intervenção Recomendada:** Mover `import asyncio` para o topo, suportar `ai_edge_litert`, ler `target_size` e `num_classes` dinamicamente de `input_details`/`output_details` e selecionar taxonomia `v11` (6 classes) ou `v08` (11 classes) automaticamente conforme o tensor de saída.

---

### `P0-3` · `tcc/artigo_ifpe.pdf` compilado com `55` citações indefinidas
* **Evidência:** Em `tcc/artigo_ifpe.log` (compilação de `28/11`), `grep -c "Citation .* undefined"` retornou **`55` ocorrências** (`freyre2004`, `mello2007`, `conab2024cana`, `warden2019`, `sandler2018`, etc.). Em contraste, `tcc/main_standalone.log` registrou **`0` citações indefinidas**.
* **Causa Raiz:** O PDF `tcc/artigo_ifpe.pdf` foi gerado sem completar o ciclo `pdflatex → biber → pdflatex → pdflatex` (ou houve falha na resolução do `biblatex`/`bibliografia.bib`).
* **Intervenção Recomendada:** Inspecionar `artigo_ifpe.bcf`/`artigo_ifpe.blg` e recompilar com `latexmk` / `biber` até atingir `0` citações indefinidas.

---

## 3. Achados Importantes (`P1` — Alta Prioridade)

### `P1-1` · Dashboard Vue 3 fabrica coordenadas de Recife quando GPS está sem fix (`0.0`)
* **Evidência:** Em [frontend/src/App.vue](../frontend/src/App.vue#L94-L96) e [frontend/src/App.vue](../frontend/src/App.vue#L169-L171), o operador `||` trata `0.0` (valor legítimo enviado pelo firmware sem fix GPS) como *falsy*, substituindo por `-8.05389, -34.88105, 24.5`. Além disso, L89–90 e L173–175 usam fallbacks legados `v08` (`283.4 ms`, `102.7 ms`, `'RedRot'`).
* **Nota de verificação (`systematic-debugging`):** Verificou-se a hipótese de duplicação de diagnóstico em `App.vue` L161 (`ws.onmessage`) — **refutada com evidência**: [tflite_classifier.cpp](../src/tflite_classifier.cpp#L325) envia `"status":"sucesso"` + `"resultados"`, sem `type:"diagnosis"`/`classe`/`class_name`, portanto não há duplicação de eventos no dashboard.
* **Intervenção Recomendada:** Trocar `||` por validação explícita (`Number.isFinite(...)` / `??`) respeitando `telemetry.gps.fix`, e remover valores mockados de fallback.

### `P1-2` · Simulador HIL e Gerador de Mapas ainda acoplados à taxonomia `v08` (11 classes)
* **Evidência:** [scripts/hil_mavlink_simulator.py](../scripts/hil_mavlink_simulator.py#L51-L60) e [scripts/generate_infestation_heatmaps.py](../scripts/generate_infestation_heatmaps.py#L39-L41) usam exclusivamente as 11 classes `v08` (`Healthy Leaves`, `Banded Chlorosis`, `Brown Spot`, `smut`, etc.), incompatíveis com as 6 classes `v11` retornadas pelo firmware atual (`Healthy`, `BacterialBlights`, `Mosaic`, `RedRot`, `Rust`, `Yellow`).
* **Intervenção Recomendada:** Suportar seleção de taxonomia (`--taxonomy v11|v08`, padrão `v11`) nos mapas de severidade e cores.

### `P1-3` · Inventário TFLite vs. `MicroMutableOpResolver<6>` e `kModelNumClasses = 6` (Impacto direto no Plano 10 QEMU)
* **Evidência (26 arquivos `.tflite` inspecionados):**
  * **100% dos MobileNetV2 (`v7` a `v11`)** usam apenas os 6 operadores já registrados (`CONV_2D`, `DEPTHWISE_CONV_2D`, `ADD`, `MEAN`, `FULLY_CONNECTED`, `SOFTMAX`) → **`unsupported_ops=[]`**.
  * **Modelos CNN (`models/v7/model_cnn_int8.tflite` e `models/v8/model_cnn_int8.tflite`)** exigem **`MAX_POOL_2D`**, que **não** está no `MicroMutableOpResolver<6>` ([tflite_classifier.cpp](../src/tflite_classifier.cpp#L259-L267)).
  * **Taxonomia fixa em compilação:** `models/v7–v10` têm `out=[1, 11]`, enquanto [tflite_classifier.h](../src/tflite_classifier.h#L5) fixa `kModelNumClasses = 6`. Se o lote QEMU incluir modelos `v07–v10` ou CNNs, o firmware precisa de validação de `output_tensor->dims` (e `AddMaxPool2D()` caso CNNs entrem no lote).

### `P1-4` · Teste unitário `test_image_math` desacoplado do código real + CI incompleto
* **Evidência:**
  * [test/test_image_math/test_main.cpp](../test/test_image_math/test_main.cpp#L4-L9) redefine `static int8_t quantize_box_channel(...)` localmente em vez de testar código compartilhado com [src/image_processor.cpp](../src/image_processor.cpp), e só declara `app_main()` (não roda nativamente no CI).
  * [.github/workflows/ci.yml](../.github/workflows/ci.yml) executa apenas `npm run build` e `pio run`, sem `pio test`, `py_compile` nem verificador de links Markdown.
* **Intervenção Recomendada:** Extrair a função pura para um header compartilhado (`include/image_math.h`), adicionar `[env:native]` no `platformio.ini` para `pio test -e native` e incluir `py_compile` + checagem de links no `ci.yml`.

### `P1-5` · Divergência de rotulagem em `models/v11/CAMPEAO_TEMPO_REAL_int8.tflite`
* **Evidência:** Ambos [CAMPEAO_ACURACIA_N16R8_int8.tflite](../models/v11/CAMPEAO_ACURACIA_N16R8_int8.tflite) e [CAMPEAO_TEMPO_REAL_int8.tflite](../models/v11/CAMPEAO_TEMPO_REAL_int8.tflite) têm o **mesmo MD5 (`e5cde85bed56`)** correspondente ao modelo `04` (`α=0.35 @ 224×224`).
* **Causa Raiz (confirmada em [RELATORIO_CONSOLIDADO_V11_6REDES.md](../models/v11/RELATORIO_CONSOLIDADO_V11_6REDES.md#L63-L71)):** No notebook de treino, a latência *estimada* do `224×224` (`~497 ms`) ficou abaixo do limiar `<= 550 ms`. Porém, no **silício real** ([09_BENCHMARK_MULTI_DATASET_6MODELOS_V11.md](05_testes_de_desempenho/09_BENCHMARK_MULTI_DATASET_6MODELOS_V11.md)), o `224×224` mediu `552,4 ms` (`795,9 ms` ciclo total), enquanto o `01` (`α=0.35 @ 192×192`, `md5=e41985e92f0e`) mediu `404,8 ms` (`544,3 ms` ciclo total) e é o real Campeão de Tempo Real no hardware.
* **Intervenção Recomendada:** Documentar explicitamente a distinção (ou atualizar o alias `CAMPEAO_TEMPO_REAL_int8.tflite` para o modelo `01`, conforme sua preferência).

---

## 4. Achados Secundários e Higiene (`P2`)

| ID | Local | Evidência | Intervenção Sugerida |
| :-: | :--- | :--- | :--- |
| **`P2-1`** | [docs/README.md](README.md) | **5 documentos existentes fora do índice:** `08_RASTREABILIDADE_TAXONOMIA...` (pasta 2) e `07`, `08`, `09`, `10` (pasta 5). *(Links existentes: `0` quebrados em 47 arquivos `.md`.)* | Indexar os 5 documentos + este relatório diagnóstico em `docs/README.md`. |
| **`P2-2`** | [00_INDICE_E_CRONOLOGIA_DE_BENCHMARKS.md](05_testes_de_desempenho/00_INDICE_E_CRONOLOGIA_DE_BENCHMARKS.md) & [05_ESTADO_ATUAL_LACUNAS_E_MATURIDADE.md](07_mapeamento_desenvolvimento_e_arquitetura/05_ESTADO_ATUAL_LACUNAS_E_MATURIDADE.md) | Parados pré-`v11` (`08/11` e `23/11`). Inclusive `05_ESTADO_ATUAL...` ainda aponta o falso alarme de "patch manual em `managed_components/`" (já superado pelo `esp-nn 1.4.2` oficial). | Atualizar ambos para o marco `v11` (`29/11–03/12`), preservando a cronologia histórica `v07–v08`. |
| **`P2-3`** | [model_inference_tests/](../model_inference_tests/) & [scripts/](../scripts/) | 8 scripts com caminhos absolutos `/home/victor/...` hardcoded. | Ler defaults via variáveis de ambiente (`SUGARCANE_D1_ROOT`, etc.) mantendo os caminhos atuais como fallback local — prepara o terreno para Docker/K8s. |
| **`P2-4`** | [data/www/](../data/www/) | Presença simultânea dos arquivos `.gz` (`92 KB`) e originais descomprimidos (`280 KB`) na partição LittleFS. | Ajustar `build_and_compress_frontend.py` para gravar apenas `.gz` se `web_server.cpp` servir exclusivamente gzip (verificar rota antes). |
| **`P2-5`** | [src/tflite_classifier.cpp](../src/tflite_classifier.cpp#L324-L367) | `written += snprintf(result_json + written, sizeof(result_json) - written, ...)` sem guarda contra truncamento (pode causar underflow de `size_t` se o buffer encher). | Adicionar clamp defensivo após cada `snprintf`. |
| **`P2-6`** | `sdkconfig.esp32s3` *(removido em `2026-12-18`)* | Arquivo legado de 89 KB rastreado no root sem ambiente correspondente no [platformio.ini](../platformio.ini) (o ambiente ativo usa `sdkconfig.esp32-s3-devkitm-1`). | Removido com aprovação explícita do autor. |
| **`P2-7`** | [tcc/](../tcc/) | `0` ocorrências de `v11`/`6 classes`/`BacterialBlights` nos `.tex` (escopo atual fechado em `v08`). | Confirmar se a monografia/artigo fecha em `v08` ou receberá seção/apêndice `v11`. |

---

## 5. Boas Notícias Confirmadas na Varredura ✅

1. **`pio run` compila limpo** (`exit 0`, RAM `21,5%`, Flash `12,8%`).
2. **`managed_components/espressif__esp-nn` é 100% oficial (`v1.4.2`, hash idêntico ao `dependencies.lock`)** — não existe mais risco de perder patch manual no CI ou em clone limpo!
3. **`frontend` compila limpo** (`npm run build`, `exit 0`, `1,68 s`).
4. **Todos os scripts `.py` compilam sem erro de sintaxe** (`PY_COMPILE_OK`).
5. **`README.md` já está atualizado com a `v11`** (commit `ca7ecaf`) e **todos os 47 arquivos Markdown têm `0` links quebrados**.
6. **`tcc/main_standalone.log` tem `0` citações indefinidas**.
7. **Todos os modelos MobileNetV2 (`v7` a `v11`) são 100% compatíveis** com os 6 operadores do `MicroMutableOpResolver` atual.
