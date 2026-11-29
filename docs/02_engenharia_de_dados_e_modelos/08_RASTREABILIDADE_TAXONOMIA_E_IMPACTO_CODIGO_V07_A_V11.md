# Rastreabilidade de Taxonomia de Classes, Arquiteturas e Impacto no Código (`v07` a `v11`)

**Projeto:** Diagnóstico Fitopatológico em Cana-de-Açúcar no ESP32-S3 (TinyML & Edge AI)  
**Hardware Alvo:** ESP32-S3 N16R8 (Xtensa LX7 Dual-Core @ 240 MHz, **16 MB Flash** com partição `/storage` LittleFS de **10 MB**, **8 MB Octal PSRAM @ 80 MHz DDR**, **512 KB SRAM interna**, coprocessador vetorial PIE SIMD `esp-nn`)  
**Data:** 2026-11-29  

---

## 1. Objetivo e Escopo

Este documento estabelece a **matriz completa de rastreabilidade** entre todas as redes neurais treinadas e planejadas do projeto (`v07` $\rightarrow$ `v11`), cobrindo:
1. A **taxonomia exata de saída** (`NUM_CLASSES` e ordenação alfabética ASCII de `LABELS[]`) de cada ciclo de dataset (`11 classes` em `v07–v10` vs. `6 classes` na `v11`);
2. O **catálogo de arquiteturas, resoluções espaciais e orçamento de memória/operadores** no **ESP32-S3 N16R8** (16 MB Flash / 8 MB Octal PSRAM);
3. O **mapa cirúrgico de alterações no código-fonte** (Firmware C++, Dashboard Vue 3, Simulador HIL MAVLink e Scripts de Avaliação) necessárias para operar cada variante sem erros de execução, *buffer overflow* ou desalinhamento de classes.

---

## 2. Rastreabilidade de Taxonomia de Classes (`Ciclo 1: v07–v10` vs. `Ciclo 2: v11`)

> [!IMPORTANT]
> **Regra da Ordenação Alfabética ASCII (`sorted()` / `tf.keras`):**  
> Tanto o pipeline `tf.keras` quanto nossos notebooks ordenam as classes em **ordem lexicográfica ASCII** a partir dos nomes literais das pastas de classe (`A–Z` precede `a–z`). Qualquer divergência de grafia, espaço ou maiúscula entre as pastas do dataset e o array `LABELS[]` no firmware C++ provoca **mapeamento incorreto de índices do vetor `Softmax`**!

### 2.1. Taxonomia Ciclo 1 (`v07`, `v08`, `v09`, `v10` — 11 Classes)

Dataset original (*Sugarcane leaf image dataset*, `5.389` imagens limpas pós-auditoria MD5 a partir da `v08`):

| Índice `Softmax` | Rótulo Literal (`LABELS[]`) | Patologia / Descrição PT-BR | Papel no Firmware (`anomaly_alert`) |
| :---: | :--- | :--- | :---: |
| `0` | `Banded Chlorosis` | Clorose em Faixas | Anomalia (`true`) |
| `1` | `Brown Spot` | Mancha Parda | Anomalia (`true`) |
| `2` | `BrownRust` | Ferrugem Marrom | Anomalia (`true`) |
| `3` | `Dried Leaves` | Folha Seca / Senescência | Anomalia (`true`) |
| `4` | `Grassy shoot` | Proliferação em Touceira | Anomalia (`true`) |
| **`5`** | **`Healthy Leaves`** | **Folha Sadia (Referência)** | **Sadia (`false`)** |
| `6` | `Pokkah Boeng` | Complexo Fusarium (*Pokkah Boeng*) | Anomalia (`true`) |
| `7` | `Sett Rot` | Podridão de Toletes | Anomalia (`true`) |
| `8` | `Viral Disease` | Virose / Mosaico | Anomalia (`true`) |
| `9` | `Yellow Leaf` | Vírus do Amarelinho | Anomalia (`true`) |
| `10` | `smut` | Carvão da Cana *(minúsculo $\rightarrow$ último em ASCII)* | Anomalia (`true`) |

---

### 2.2. Taxonomia Ciclo 2 (`v11` — 6 Classes, `akilesh253/sugarcane-plant-diseases-dataset`)

Novo dataset (~19.926 imagens organizadas em 6 subpastas sob `Sugarcane_leafs/`):

| Índice `Softmax` *(esperado ASCII)* | Pasta Típica no Dataset | Patologia / Descrição PT-BR | Correspondência com Ciclo 1 (`v07–v10`) | Papel no Firmware (`anomaly_alert`) |
| :---: | :--- | :--- | :--- | :---: |
| `0` | `Bacterial Blight` *(ou `BacterialBlights`)* | Escaldadura / Crestamento Bacteriano | **Nova patologia** *(ausente em `v07–v10`)* | Anomalia (`true`) |
| **`1`** | **`Healthy`** *(ou `Healthy Leaves`)* | **Folha Sadia (Referência)** | Equivalente a `Healthy Leaves` (índice `5` $\rightarrow$ **`1`**) | **Sadia (`false`)** |
| `2` | `Mosaic` | Virose do Mosaico | Correlata a `Viral Disease` | Anomalia (`true`) |
| `3` | `Red Rot` *(ou `RedRot`)* | Podridão-Vermelha (*Colletotrichum falcatum*) | **Nova patologia** *(ausente em `v07–v10`)* | Anomalia (`true`) |
| `4` | `Rust` | Ferrugem | Correlata a `BrownRust` | Anomalia (`true`) |
| `5` | `Yellow` *(ou `Yellow Leaf` / `YellowLeaf`)* | Vírus do Amarelinho | Equivalente a `Yellow Leaf` | Anomalia (`true`) |

> [!WARNING]
> **Patologias descontinuadas ao migrar para o Ciclo 2 (`v11`):**  
> As 7 classes `smut` (Carvão), `Pokkah Boeng`, `Banded Chlorosis`, `Brown Spot`, `Dried Leaves`, `Grassy shoot` e `Sett Rot` **não existem** neste dataset de 6 classes. Qualquer código que referencie `'smut'` ou `'BrownRust'` diretamente (como `App.vue`, `hil_mavlink_simulator.py` e `generate_infestation_heatmaps.py`) precisará ser atualizado ao adotar a `v11`.
>
> **Regra de Ouro na `v11`:** O notebook `cane_disease_esp32s3_v11.ipynb` deverá ler dinamicamente `class_names = sorted(...)` das pastas reais do `.zip` e gravar explicitamente no header `model_cane_disease.h` e no `report.md` o array literal `MODEL_LABELS[]` e a constante `HEALTHY_CLASS_LABEL` para evitar qualquer suposição de grafia.

---

## 3. Catálogo Completo de Redes (`v07` a `v11`) e Requisitos no ESP32-S3 N16R8

### Orçamento Físico Real do Hardware (ESP32-S3 N16R8)
- **Flash Total:** `16 MB` — Partição `/storage` (LittleFS) definida em [partitions.csv](file:///home/victor/projects/sugarcane/partitions.csv#L6) com **`10 MB`** (`10.240 KB`). Mesmo a maior variante (`α=0.75`, `~1,72 MB`) ocupa apenas **17,2%** da partição `/storage`.
- **PSRAM Externa:** **`8 MB` (`8.192 KB`) Octal PSRAM @ 80 MHz DDR** — Hoje sobram ~`7,0 MB` livres em operação. A soma máxima na pior variante (`α=0.75 @ 224×224`) é: `model_buffer` (`1,72 MB`) + `kTensorArenaSize` (`2,31 MB`) + `Double Buffer` (`2 × 147 KB = 294 KB`) + `BoxAccumulator` (`401 KB`) $\approx$ **`4,73 MB`**, restando **> `3,0 MB` livres** na PSRAM!
- **SRAM Interna DMA (`esp-nn`):** Limite rígido prático de **`48 KB`** contíguos para o *preferred scratch buffer* (`s_sram_scratch_buf`). Todas as variantes `MobileNetV2` (`α ∈ {0.35, 0.50, 0.75}`, `160/192/224`) ficam entre `23,9 KB` e `32,9 KB`, **100% dentro do limite de `48 KB`**.

### Matriz Consolidada de Redes (`v07` $\rightarrow$ `v11`)

| Versão | Variante / Rede | Entrada (`W×H×3`) | Classes | Ops TFLite (`Resolver`) | Flash `.tflite` | `TENSOR_SIZE` (`main.cpp`) | `BoxAcc` PSRAM | `kTensorArenaSize` Rec. | Scratch SRAM `esp-nn` | Latência Est. ESP32-S3 | Status no Firmware Atual (`v08` Base) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`v07`/`v08`** | CNN Custom (4 Blocos) | `160×160×3` | `11` | **`8` ops** (`+MAX_POOL_2D`, `+MUL`) | `1.206 KB` | `76.800 B` | `200 KB` | `~960 KB` | N/A *(sem Depthwise)* | > 600 ms | ❌ **Incompatível** (`Resolver<6>` falha em `AllocateTensors()`) |
| **`v07`/`v08`** | MobileNetV2 $\alpha=0.35$ | `160×160×3` | `11` | `6` ops *(padrão)* | `624 KB` | `76.800 B` | `200 KB` | **`800 KB`** | `23,9 KB` | **~283 ms** | ✅ **Plug-and-Play (Baseline Atual)** |
| **`v09`** | MobileNetV2 $\alpha=0.35$ | `160×160×3` | `11` | `6` ops *(padrão)* | `624 KB` | `76.800 B` | `200 KB` | `800 KB` | `23,9 KB` | ~283 ms | ✅ **Plug-and-Play** |
| **`v09`** | MobileNetV2 $\alpha=0.50$ | `160×160×3` | `11` | `6` ops *(padrão)* | `965 KB` | `76.800 B` | `200 KB` | `800 KB` | `27,3 KB` | ~463 ms | ⚠️ Ajustar `kDualCoreWorkerScratchSize` (`25→28 KB`) |
| **`v09`** | MobileNetV2 $\alpha=0.75$ | `160×160×3` | `11` | `6` ops *(padrão)* | `1.720 KB` | `76.800 B` | `200 KB` | `1.280 KB` | `32,9 KB` | ~973 ms | ⚠️ Ajustar `Arena` + `WorkerScratch` (`34 KB`) |
| **`v10`** | MobileNetV2 $\alpha=0.35$ | `192×192×3` | `11` | `6` ops *(padrão)* | `626 KB` | `110.592 B` | `288 KB` | `896 KB` | `23,9 KB` | ~379 ms | ⚠️ Ajustar `TARGET_W/H`, `TENSOR_SIZE`, `Arena` |
| **`v10`** | MobileNetV2 $\alpha=0.50$ | `192×192×3` | `11` | `6` ops *(padrão)* | `967 KB` | `110.592 B` | `288 KB` | `1.024 KB` | `27,3 KB` | ~621 ms | ⚠️ Ajustar `TARGET_W/H`, `TENSOR_SIZE`, `Arena`, `WorkerScratch` |
| **`v10`** | MobileNetV2 $\alpha=0.75$ | `224×224×3` | `11` | `6` ops *(padrão)* | `1.722 KB` | `150.528 B` | `392 KB` | `2.368 KB` | `32,9 KB` | ~1.740 ms | ⚠️ Ajustar `TARGET_W/H`, `TENSOR_SIZE`, `Arena`, `WorkerScratch` |
| **`v11`** | **MobileNetV2 $\alpha=0.35$** | **`192×192×3`** | **`6`** | `6` ops *(padrão)* | `~620 KB` | `110.592 B` | `288 KB` | **`896 KB`** | `~23,9 KB` | ~379 ms | 🔄 **Resolução `192` + Arena + Taxonomia 6 classes** |
| **`v11`** | **MobileNetV2 $\alpha=0.50$** | **`192×192×3`** | **`6`** | `6` ops *(padrão)* | `~960 KB` | `110.592 B` | `288 KB` | **`1.024 KB`** | `~27,3 KB` | ~621 ms | 🔄 **Resolução `192` + Arena + WorkerScratch + 6 classes** |
| **`v11`** | **MobileNetV2 $\alpha=0.75$** | **`192×192×3`** | **`6`** | `6` ops *(padrão)* | `~1.715 KB` | `110.592 B` | `288 KB` | **`1.728 KB`** | `~32,9 KB` | ~1.280 ms | 🔄 **Resolução `192` + Arena + WorkerScratch + 6 classes** |
| **`v11`** | **MobileNetV2 $\alpha=0.35$** | **`224×224×3`** | **`6`** | `6` ops *(padrão)* | `~620 KB` | `150.528 B` | `392 KB` | **`1.216 KB`** | `~23,9 KB` | ~515 ms | 🔄 **Resolução `224` + Arena + Taxonomia 6 classes** |
| **`v11`** | **MobileNetV2 $\alpha=0.50$** | **`224×224×3`** | **`6`** | `6` ops *(padrão)* | `~960 KB` | `150.528 B` | `392 KB` | **`1.344 KB`** | `~27,3 KB` | ~845 ms | 🔄 **Resolução `224` + Arena + WorkerScratch + 6 classes** |
| **`v11`** | **MobileNetV2 $\alpha=0.75$** | **`224×224×3`** | **`6`** | `6` ops *(padrão)* | `~1.715 KB` | `150.528 B` | `392 KB` | **`2.368 KB`** | `~32,9 KB` | ~1.740 ms | 🔄 **Resolução `224` + Arena + WorkerScratch + 6 classes** |

*(Nota: Os 6 operadores padrão registrados em `MicroMutableOpResolver<6>` são `CONV_2D`, `DEPTHWISE_CONV_2D`, `ADD`, `MEAN`, `FULLY_CONNECTED` e `SOFTMAX`. As estimativas de Arena e Scratch para a `v11` serão confirmadas com precisão exata pelo auditor FlatBuffer dentro do próprio notebook `v11` após a conversão TFLite.)*

---

## 4. Mapa Cirúrgico de Alterações de Código por Subsistema

### 4.1. Armazenamento de Modelo (`data/`)
* **[model_mbnet_int8.tflite](file:///home/victor/projects/sugarcane/data/model_mbnet_int8.tflite):** Substituir pelo arquivo `.tflite` escolhido e gravar na partição LittleFS com `pio run -t uploadfs`.
  * *Importante:* Em [tflite_classifier.cpp](file:///home/victor/projects/sugarcane/src/tflite_classifier.cpp#L112), o firmware lê o binário dinamicamente de `/storage/model_mbnet_int8.tflite` (não compila o array de `model_cane_disease.h` em Flash XIP). O `.h` gerado pelos notebooks serve hoje como registro de metadados (`MODEL_INPUT_WIDTH`, `MODEL_INPUT_HEIGHT`, `kTensorArenaSize`, `LABELS`) ou alternativa de embutimento direto.

---

### 4.2. Firmware C++ Embarcado (`src/`)

#### 1) [main.cpp](file:///home/victor/projects/sugarcane/src/main.cpp)
* **Linha 27 ([main.cpp](file:///home/victor/projects/sugarcane/src/main.cpp#L27)) — `TENSOR_SIZE`:**
  ```cpp
  static const size_t TENSOR_SIZE = 160 * 160 * 3; // -> 192 * 192 * 3 (110.592 B) ou 224 * 224 * 3 (150.528 B)
  ```
  > [!CAUTION]
  > **Risco de *Heap Buffer Overflow* na PSRAM:** Esta constante dimensiona tanto o *Double Buffer* alocado em [main.cpp](file:///home/victor/projects/sugarcane/src/main.cpp#L318-L324) quanto o `memcpy` em [main.cpp](file:///home/victor/projects/sugarcane/src/main.cpp#L202). Alterar `TARGET_W/H` em `image_processor.cpp` sem sincronizar `TENSOR_SIZE` em `main.cpp` causará corrupção de memória na PSRAM durante `decode_task` e envio de tensor truncado para o TFLite Micro!
* **Linha 240 ([main.cpp](file:///home/victor/projects/sugarcane/src/main.cpp#L240)) — Flag `anomaly_alert`:**
  ```cpp
  (strcmp(top_class, "Healthy Leaves") != 0) ? "true" : "false"
  ```
  * Se na `v11` a pasta sadia se chamar `"Healthy"`, manter `"Healthy Leaves"` fará **100% das folhas sadias** dispararem `anomaly_alert: true` no dashboard! Atualizar para a string literal exata da classe sadia.

#### 2) [image_processor.cpp](file:///home/victor/projects/sugarcane/src/image_processor.cpp)
* **Linhas 17–20 ([image_processor.cpp](file:///home/victor/projects/sugarcane/src/image_processor.cpp#L17-L20)) — Dimensões de Entrada:**
  ```cpp
  const int TARGET_W = 160; // -> 192 ou 224
  const int TARGET_H = 160; // -> 192 ou 224
  ```
* **Auditoria de Segurança de Tipos já Verificada:**
  * `s_src_to_dst_x` / `s_src_to_dst_y` ([image_processor.cpp](file:///home/victor/projects/sugarcane/src/image_processor.cpp#L47-L48)) são `uint8_t` (suportam índices `0..255`). Portanto `192` e `224` são **100% seguros sem mudar o tipo** *(atenção: se algum dia testar `>= 256`, será obrigatório promover para `uint16_t`)*.
  * `BoxAccumulator` ([image_processor.cpp](file:///home/victor/projects/sugarcane/src/image_processor.cpp#L32-L37)) usa `uint16_t` e alocação dinâmica em PSRAM (`TOTAL_TARGET_PIXELS * 8` bytes: `288 KB` em `192×192` e `392 KB` em `224×224`). Combinado ao IDCT adaptativo ([image_processor.cpp](file:///home/victor/projects/sugarcane/src/image_processor.cpp#L292-L301)), a soma máxima por célula permanece muito abaixo de `65.535` (sem overflow).

#### 3) [tflite_classifier.cpp](file:///home/victor/projects/sugarcane/src/tflite_classifier.cpp)
* **Linhas 21–26 ([tflite_classifier.cpp](file:///home/victor/projects/sugarcane/src/tflite_classifier.cpp#L21-L26)) — Taxonomia:**
  * Para `v07–v10`: manter `NUM_CLASSES = 11` e `LABELS[11]`.
  * Para `v11`: alterar para `NUM_CLASSES = 6` e `LABELS[6]` na exata ordem alfabética ASCII exportada pelo notebook `v11`.
* **Linha 34 ([tflite_classifier.cpp](file:///home/victor/projects/sugarcane/src/tflite_classifier.cpp#L34)) — `kTensorArenaSize`:**
  * Atualmente `800 * 1024` (800 KB). Atualizar conforme a tabela da Seção 3 (`896 KB` até `2.368 KB`, sempre múltiplo de 64 KB na PSRAM).
* **Linha 37 ([tflite_classifier.cpp](file:///home/victor/projects/sugarcane/src/tflite_classifier.cpp#L37)) — `s_top_label[32]`:**
  * Atualizar o valor inicial `"Healthy Leaves"` caso a classe sadia da `v11` seja `"Healthy"`.
* **Linhas 52–54 ([tflite_classifier.cpp](file:///home/victor/projects/sugarcane/src/tflite_classifier.cpp#L52-L54)) — Scratch Buffers em SRAM Interna:**
  * `kPreferredSramScratchSize = 48 * 1024`: **não precisa alterar** para nenhuma MobileNetV2 (pico máximo `32,9 KB` em `α=0.75`).
  * `kDualCoreWorkerScratchSize = 25 * 1024`: suficiente para `α=0.35` (`23,9 KB`). Para `α=0.50` (`27,3 KB`) e `α=0.75` (`32,9 KB`), recomenda-se elevar para `34 * 1024` (garantindo que a alocação ocorra antes da inicialização do Wi-Fi, enquanto há SRAM interna contígua livre).
* **Linhas 129–135 ([tflite_classifier.cpp](file:///home/victor/projects/sugarcane/src/tflite_classifier.cpp#L129-L135)) — `MicroMutableOpResolver<6>`:**
  * **Zero alterações** para qualquer variante MobileNetV2 (`v07` a `v11`, em `160`, `192` ou `224`).
  * Apenas se algum dia embarcar a CNN Customizada (`v07`/`v08`), elevar para `MicroMutableOpResolver<8>` adicionando `resolver.AddMaxPool2D()` e `resolver.AddMul()`.

---

### 4.3. Frontend Dashboard Web Vue 3 (`frontend/src/` + Compressão para `data/www/`)

Ao migrar para a taxonomia de **6 classes (`v11`)**, atualizar os 4 arquivos abaixo e recompilar:

1. **[App.vue](file:///home/victor/projects/sugarcane/frontend/src/App.vue#L99)** (linhas `99`, `162`, `168`):
   * Atualizar `cols[5] !== 'Healthy Leaves'` e `className !== 'Healthy Leaves'` para reconhecer a classe sadia da `v11` (ou aceitar ambos `['Healthy Leaves', 'Healthy']`), e trocar o fallback `'smut'` (linha `162`).
2. **[LiveInferenceCard.vue](file:///home/victor/projects/sugarcane/frontend/src/components/LiveInferenceCard.vue#L113-L123):**
   * Adicionar ao mapa de traduções PT-BR as classes da `v11` (`Bacterial Blight`, `Healthy`, `Mosaic`, `Red Rot`, `Rust`, `Yellow` / `Yellow Leaf`).
3. **[MapViewer.vue](file:///home/victor/projects/sugarcane/frontend/src/components/MapViewer.vue#L77-L87)** e **[linha 222](file:///home/victor/projects/sugarcane/frontend/src/components/MapViewer.vue#L222):**
   * Adicionar as cores hexadecimais das 6 classes na paleta do Leaflet e atualizar `const isAnomaly = p.class_name !== 'Healthy Leaves'`.
4. **[InspectionsTable.vue](file:///home/victor/projects/sugarcane/frontend/src/components/InspectionsTable.vue#L136-L146):**
   * Adicionar as cores das badges das 6 classes na tabela de inspeções.
5. **[TelemetryCards.vue](file:///home/victor/projects/sugarcane/frontend/src/components/TelemetryCards.vue#L83-L84)** *(cosmético)*:
   * Atualizar os textos ilustrativos estáticos `Dec: ~102ms` e `Inf: ~283ms` para refletir o modelo ativo.
6. **Build & Upload:** Após editar qualquer arquivo Vue, executar [build_and_compress_frontend.py](file:///home/victor/projects/sugarcane/scripts/build_and_compress_frontend.py) para atualizar `data/www/*.gz` antes do `pio run -t uploadfs`.

---

### 4.4. Simulador HIL MAVLink e Scripts de Avaliação Python (`scripts/` e `model_inference_tests/`)

1. **[hil_mavlink_simulator.py](file:///home/victor/projects/sugarcane/scripts/hil_mavlink_simulator.py#L50-L68):**
   * Atualizar `LABELS_11`, pesos de severidade e as reboleiras sintéticas nas linhas `110–148`, `307`, `441–443` e `495–509` (substituindo, por exemplo, focos de `smut` / `BrownRust` por `Red Rot` / `Rust` / `Bacterial Blight`).
2. **[generate_infestation_heatmaps.py](file:///home/victor/projects/sugarcane/scripts/generate_infestation_heatmaps.py#L498-L535):**
   * Atualizar os filtros de geração dos mapas focados (`classe_predita == "smut"` e `"BrownRust"`).
3. **[test_inference.py](file:///home/victor/projects/sugarcane/scripts/test_inference.py#L22-L25):**
   * Atualizar apenas a lista `LABELS` (o script já lê a resolução `160/192/224` dinamicamente do tensor de entrada do `.tflite`).
4. **Scripts de Bancada em `model_inference_tests/`** ([run_evaluation.py](file:///home/victor/projects/sugarcane/model_inference_tests/run_evaluation.py), [run_evaluation_dualcore.py](file:///home/victor/projects/sugarcane/model_inference_tests/run_evaluation_dualcore.py), [run_evaluation_espnn_sram.py](file:///home/victor/projects/sugarcane/model_inference_tests/run_evaluation_espnn_sram.py), [run_evaluation_all_dataset.py](file:///home/victor/projects/sugarcane/model_inference_tests/run_evaluation_all_dataset.py)):
   * Atualizar os caminhos das pastas do dataset e o array `LABELS` ao avaliar modelos `v11` no ESP32-S3 via WebSocket.

---

## 5. Checklist Matricial Rápido por Cenário de Migração

| Alteração Necessária | Cenário A: `v10` (11 cls) `@192` ou `@224` | Cenário B: `v11` (6 cls) `@192` | Cenário C: `v11` (6 cls) `@224` | Extra se $\alpha \in \{0.50, 0.75\}$ |
| :--- | :---: | :---: | :---: | :---: |
| Trocar `data/model_mbnet_int8.tflite` + `uploadfs` | ✅ | ✅ | ✅ | ✅ |
| `src/image_processor.cpp`: `TARGET_W`, `TARGET_H` | `192` / `224` | `192` | `224` | — |
| `src/main.cpp`: `TENSOR_SIZE` *(evita overflow!)* | `192²×3` / `224²×3` | `192²×3` | `224²×3` | — |
| `src/tflite_classifier.cpp`: `kTensorArenaSize` | `896`–`2368 KB` | `896`–`1728 KB` | `1216`–`2368 KB` | Conforme Seção 3 |
| `src/tflite_classifier.cpp`: `kDualCoreWorkerScratchSize` | `25 KB` (`α=0.35`) | `25 KB` (`α=0.35`) | `25 KB` (`α=0.35`) | **`34 KB`** |
| `src/tflite_classifier.cpp`: `NUM_CLASSES` e `LABELS[]` | ❌ *(mantém 11)* | ✅ *(6 classes)* | ✅ *(6 classes)* | — |
| `src/main.cpp` + Vue: string `Healthy` (`anomaly_alert`) | ❌ *(mantém)* | ✅ *(se mudar nome)* | ✅ *(se mudar nome)* | — |
| Frontend Vue: traduções/cores + `build_and_compress` | ❌ *(mantém)* | ✅ | ✅ | — |
| Scripts HIL / Heatmaps / Avaliação Python | ❌ *(mantém)* | ✅ | ✅ | — |
| `MicroMutableOpResolver<6>` | ❌ *(inalterado)* | ❌ *(inalterado)* | ❌ *(inalterado)* | ❌ *(inalterado)* |

> [!TIP]
> **Status da Adequação `v11` (Implementado e Compilado em 2026-11-29):**  
> As constantes `kModelNumClasses = 6`, `kHealthyClassLabel = "Healthy"`, `kMaxModelInputDim = 224` e `kMaxModelTensorBytes = 150.528` já foram centralizadas em [tflite_classifier.h](file:///home/victor/projects/sugarcane/src/tflite_classifier.h), com resolução dinâmica lida do tensor TFLite em [image_processor.cpp](file:///home/victor/projects/sugarcane/src/image_processor.cpp) e [main.cpp](file:///home/victor/projects/sugarcane/src/main.cpp), além de suporte a **hot-swap autenticado (`select_model`)** em [web_server.cpp](file:///home/victor/projects/sugarcane/src/web_server.cpp).

---

## 6. Dimensionamento de *Tile-Batching* na SRAM Interna (`esp-nn`) e Etapa de Planejamento de Batch nos Treinos

### 6.1. Ajuste de *Tile-Batching* na SRAM Interna do ESP32-S3 (`esp-nn` Dual-Core)

No TFLite Micro embarcado, a inferência opera com `batch_size = 1` frame, mas o coprocessador SIMD **`esp-nn`** particiona cada camada em **sub-batches/tiles na SRAM interna** para evitar acessos repetitivos à PSRAM externa. A auditoria direta dos kernels C em `managed_components/espressif__esp-nn/` revelou duas fórmulas exatas que governam o pico de SRAM:

1. **OC-Panel Batching em `Conv2D 1×1`** (`esp_nn_conv_esp32s3.c:689, 699`):
   $$\text{SRAM}_{\text{Conv1x1}} = 24 \times C_{\text{in,max}} + 16.384 + 64\text{ bytes}$$
   * $\alpha=0,35$ ($C_{\text{in,max}} = 336$): **`24.512 B` (`23,94 KB`)**
   * $\alpha=0,50$ ($C_{\text{in,max}} = 480$): **`27.968 B` (`27,31 KB`)**
   * $\alpha=0,75$ ($C_{\text{in,max}} = 720$): **`33.728 B` (`32,94 KB`)**

2. **Strip-Tiling de 3 Linhas em `DepthwiseConv2D 3×3`** (`esp_nn_depthwise_conv_s8_esp32s3.c:965, 985-990`):
   $$\text{SRAM}_{\text{DW3x3, Core 0}} = 3 \times (W_{\text{pad}} \times C) + 16\text{ bytes}, \qquad \text{SRAM}_{\text{DW3x3, Core 1}} = \text{SRAM}_{\text{DW3x3, Core 0}} + 9C + 16\text{ bytes}$$
   * Em **$\alpha=0,75 @ 224\times 224$** (`block_1`: $W_{\text{pad}} = 114, C = 144$), o pico atinge **`50.576 B` (`49,39 KB`) no Core 1** e **`49.264 B` (`48,11 KB`) no Core 0** — **ultrapassando os `48 KB` + `25 KB` do firmware anterior (`v08`)** e forçando *fallback* silencioso para a PSRAM externa (`esp_nn_multicore.c:133`)!
   * **Correção aplicada em [tflite_classifier.cpp](file:///home/victor/projects/sugarcane/src/tflite_classifier.cpp):** Pré-alocação no boot (antes da fragmentação da pilha Wi-Fi) de **`52 KB`** (`preferred_scratch_buffer`, *fallbacks* `48/40 KB`) + **`50 KB`** (`esp_nn_dual_core_scratch`, *fallbacks* `36/28/25 KB`), garantindo execução **100% em SRAM interna** para todas as 6 variantes da `v11`.

### 6.2. Etapa Obrigatória no Planejamento de Treinos Futuros (`v12+`)

Antes de iniciar qualquer novo ciclo de treinamento no Google Colab, deve-se incluir formalmente a etapa **"Auditoria Pré-Treino de Batch (GPU) $\times$ Tile-Batching (SRAM ESP32-S3)"**:

1. **Planejamento de `BATCH_SIZE` e *Learning Rate* na GPU (Colab Pro A100/L4):**
   * Escolher `BATCH_SIZE` coerente com a memória VRAM e a resolução (`64` para `192×192` e `224×224` em A100/L4; `32` se `>= 256×256` ou GPU T4) ajustando o *learning rate* pela regra de escalonamento linear ($\text{LR} \propto \text{BATCH\_SIZE} / 32$) e mantendo `TF32` ativo (nunca `mixed_float16` global com `tfmot`).
2. **Checagem Prévia de Pico de *Strip-Tiling* na SRAM Interna:**
   * Antes de treinar novas resoluções ou multiplicadores $\alpha > 0,75$, calcular $\max(24 C_{\text{in}} + 16448,\; 3 W_{\text{pad}} C + 9C + 32)$ para garantir que o pico fique dentro de `~52 KB` por núcleo na SRAM interna do ESP32-S3 (ou prever o impacto de *fallback* em PSRAM na latência).
3. **Agrupamento Anti-Leakage por ID Numérico de Folha `(N)` em Datasets Pré-Aumentados:**
   * Como a auditoria de `D1` (`Sugarcane Plant Diseases Dataset`) revelou prefixos explícitos de 6 transformações sobre o mesmo ID físico `(N)` (`cropped_`, `flipped_horiz_`, `flipped_vert_`, `resized_`, `rotated_`, `zoomed_`), em ciclos futuros (`v12+`) incluir regex específica para extrair o ID canônico `(N)` além do `dHash` $D_4$.

