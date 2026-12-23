# Relatório da Prova de Conceito (`M4`): Runtime Nativo `ESP-DL` vs. `TFLite Micro + esp-nn` no ESP32-S3

**Data:** `2026-12-23`  
**Veredito Go / No-Go:** ✅ **GO APROVADO COM FOLGA** (**`2,26×` mais rápido**, **`-55,8%`** na inferência, **`+24,3 KB`** SRAM livre, **`+890 KB`** PSRAM livre, **`-3,0 °C`** mais frio e **`93,33%`** de acurácia em `T2`!)  
**Hardware:** Espressif ESP32-S3 N16R8 (`240 MHz`, `Octal PSRAM 80 MHz DDR`, `DCACHE 64 KB / LINE 64 B`, `ASSERTIONS_DISABLE`, `DIO`)  
**Modelo Avaliado:** Campeão `01` (`MobileNetV2 α=0.35 @ 192×192`, 6 classes `v11`)  
**Artefatos:** [`scripts/espdl/Dockerfile`](../../scripts/espdl/Dockerfile) · [`scripts/espdl/convert_and_quantize_v11.py`](../../scripts/espdl/convert_and_quantize_v11.py) · [`src/espdl_classifier.cpp`](../../src/espdl_classifier.cpp) · [`07_COMPARATIVO_TFLITE_MICRO_VS_ESP_DL.md`](../04_otimizacao_hardware_e_firmware/07_COMPARATIVO_TFLITE_MICRO_VS_ESP_DL.md)

---

## 1. Comparativo Direto em Silício Real (`TFLite Micro` vs. `ESP-DL`)

Todas as medições abaixo foram executadas no mesmo ESP32-S3 físico, com as mesmas otimizações de hardware (`M1.3` + `M2.3`), o mesmo pipeline JPEG (`image_processor.cpp`) e exatamente as mesmas imagens de `D1`:

| Métrica | `TFLite Micro` Baseline (`M0`) | `TFLite Micro` Otimizado (`M1.3+M2.3`) | **`ESP-DL` Nativo (`M4`, Mixed INT8+4×INT16)** | Ganho `ESP-DL` vs. `M1.3+M2.3` |
| :--- | :---: | :---: | :---: | :---: |
| **Inferência (`T3`, `100` frames)** | `404,97 ± 0,39 ms` | `371,57 ± 0,54 ms` | **`164,08 ± 0,27 ms`** (`Min 164` / `Max 165 ms`) | **`-207,49 ms` (`-55,84%` / `2,26×`)** |
| **Decode JPEG (`T3`, `100` frames)** | `145,59 ms` | `138,14 ms` | **`138,33 ms`** | Neutro (`+0,19 ms`) |
| **Ciclo On-Chip (`Inf + Dec`)** | `550,56 ms` (`1,82 FPS`) | `509,71 ms` (`1,96 FPS`) | **`302,41 ms` (`3,31 FPS`)** | **`-207,30 ms` (`+68,5% FPS`)** |
| **Tempo total lote `100` frames (wall)** | `69,49 s` | `70,08 s` | **`44,83 s`** | **`-25,25 s` (`-36,0%`)** |
| **Paridade `T2` (`60` imgs, PC TFLite ↔ ESP32)** | `57/60` (`95,00%`) | `57/60` (`95,00%`) | **`57/60` (`95,00%`)** | **Idêntica (`95,00%`)** |
| **Acurácia `T2` no Silício (`60` imgs `D1`)** | `90,00%` (`54/60`) | `90,00%` (`54/60`) | **`93,33%` (`56/60`)** *(PC TFLite: `91,67%`)* | **`+3,33 pp`** |
| **`MAE` Probabilidades (`T2`)** | `0,0179` | `0,0179` | `0,0391` | `+0,0212` *(esperado: PTQ `esp-ppq` vs QAT)* |
| **Tamanho do Modelo em `/storage`** | `617,4 KB` (`.tflite`) | `617,4 KB` (`.tflite`) | **`500,0 KB` (`.espdl`)** | **`-117,4 KB` (`-19,0%`)** |
| **SRAM Interna Mínima Livre** | `52,6 KB` boot / `30,0 KB`* | `40,7 KB` (`41.715 B`) | **`65,0 KB` (`66.527 B`)** | **`+24,3 KB` (`+59,5%` folga)** |
| **PSRAM Livre (fim do lote)** | `3,31 MB` | `3,35 MB` (`3.507 KB`) | **`4,19 MB` (`4.397 KB`)** | **`+890 KB` (`+25,4%`)** |
| **Temperatura Máxima (`T3` / `T2`)** | `67,3–68,3 °C` | `64,3 °C` | **`61,3 °C`** (`T3`) / `62,3 °C` (`T2`) | **`-3,0 °C` mais frio** |
| **Balanceamento Dual-Core (`T6`)** | `Core 1: 60,7%` / `worker Core 0: 16,9%` | `Core 1: 49,2%` / `worker Core 0: 12,6%` | **`dl_mc0 (Core 0): 12,97%` / `dl_mc1 (Core 1): 12,85%`** | **Simetria `50,2% / 49,8%`** |

---

## 2. Verificação dos Critérios de Aceite (Go / No-Go)

Critérios previamente definidos em [`07_COMPARATIVO_TFLITE_MICRO_VS_ESP_DL.md`](../04_otimizacao_hardware_e_firmware/07_COMPARATIVO_TFLITE_MICRO_VS_ESP_DL.md):

| Critério | Meta | Medido em Silício (`ESP-DL`) | Status |
| :--- | :---: | :---: | :-: |
| **Redução de latência vs. TFLite Micro otimizado** | `>= 25%` (`<= 279 ms`) | **`-55,84%` (`164,08 ms`)** | ✅ **Superado** |
| **Qualidade (`D1` dentro de `± 1,0 pp`)** | `>= 89,00%` (em `T2`) | **`93,33%`** (`+3,33 pp`, `Match = 95,00%`) | ✅ **Superado** |
| **Estabilidade e SRAM mínima** | `>= 24 KB`, zero *panics* | **`65,0 KB`**, `160` inferências contínuas sem erro | ✅ **Superado** |
| **Reprodutibilidade da conversão** | Pipeline determinístico | Docker `sugarcane-esp-ppq` + `convert_and_quantize_v11.py` | ✅ **Aprovado** |

> **Observação de próximo passo:** o teste de estresse completo **`T4 P1` (`1.200` imagens nos regimes `D1`, `D2-B1`, `D2-B3` sob a régua `F0`)** deve ser executado para formalizar `F1-Macro`, `ECE` e `AUROC OOD` desagregado no `ESP-DL` antes de promovê-lo como ambiente padrão.

---

## 3. Registro de Erros, Causas Raiz, Correções e Resultados

Durante a implementação da PoC `M4`, **4 erros técnicos reais** ocorreram — cada um foi diagnosticado, corrigido e validado com evidência:

| # | Erro Observado | Causa Raiz | Correção Aplicada | Resultado Obtido |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **Colapso de acurácia no PTQ 8-bit padrão do `esp-ppq`:** `Match = 11/60 (18,33%)`, `PPQ Acc = 16,67%`, `MAE = 0,2696`. *(Mesmo com o ONNX Float32 reconstruído tendo `59/60 = 98,33%`, `Acc = 91,67%`, `MAE = 0,0050`.)* | O TFLite INT8 usa quantização *per-channel*, enquanto o `esp-ppq` para `esp32s3` usa quantização simétrica potência-de-2 (*power-of-2*). O relatório `Layerwise quantization error` do `esp-ppq` identificou explosão de erro SNR em 4 camadas `DEPTHWISE_CONV_2D`: **`conv_1` (`224,2%`)**, `conv_55` (`24,1%`), `conv_51` (`9,4%`) e `conv_37` (`5,7%`). | Testadas 3 estratégias: **A)** `equalization=True` em 8-bit puro (`16,67%`, falhou); **B)** *mixed-precision* **`INT16`** apenas nas 4 *depthwise* críticas (`dispatching_override`); **C)** `Eq + Mixed INT16` (`90,00%`, `MAE 0,0301`). Adotada a **Estratégia B**. | Recuperação total da qualidade: **`PPQ Acc = 91,67%`** (`Match = 55/60`), e no silício ESP32-S3 **`93,33%`** (`Match = 57/60 = 95,00%`) com latência de apenas **`164,1 ms`**. |
| **2** | **Falha no CMake do `espressif/esp-dl`:** `ModuleNotFoundError: No module named 'yaml'` ao executar `managed_components/espressif__esp-dl/spec/generate.py`. | O ambiente Python isolado do PlatformIO para ESP-IDF 5.5.4 (`/home/victor/.platformio/penv/.espidf-5.5.4`) não traz `pyyaml` pré-instalado, mas o gerador de especificações de operadores do `esp-dl 3.x` depende de `import yaml`. | Instalação de `pyyaml 6.0.5` diretamente no `site-packages` do venv `.espidf-5.5.4` (`pip install --target ... pyyaml`). | `spec/generate.py` executou sem erros e todo o componente `espressif/esp-dl` compilou integralmente. |
| **3** | **Erro de boot no ESP32-S3:** `E Conv: Invalid 2-D Conv params (filter_rank=4, pads=4, dilations=0, strides=2)` seguido de `Guru Meditation Error: LoadProhibited`. | Ao construir os nós `Conv` em ONNX no script [`convert_and_quantize_v11.py`](../../scripts/espdl/convert_and_quantize_v11.py), o atributo `dilations=[1, 1]` foi omitido. `onnxruntime` e `esp-ppq` assumem `[1, 1]` por padrão, mas o carregador C++ de `Conv` no `ESP-DL` exige o vetor `dilations` explicitamente serializado no `.espdl`. | Adição explícita de `dilations=[1, 1]` em todos os nós `Conv` no conversor ONNX, regeneração de `01_model_mbnet_a035_r192_mixed16.espdl` e novo `uploadfs`. | Todos os 101 operadores do `.espdl` foram carregados sem nenhum erro de parsing ou *panic*. |
| **4** | **Falha de alocação SRAM interna no boot:** `Failed to alloc 64.00KB internal RAM, largest available internal RAM block size 50.00KB` → `MemoryManagerGreedy: root_alloc failed`. | `dl::Model` foi instanciado inicialmente com `max_internal_size = 80 KB`. Com `DCACHE 64 KB` + Wi-Fi + mDNS já inicializados, o maior bloco contíguo livre em SRAM interna era de `50 KB`, impedindo uma alocação única de `64 KB`. | Consulta dinâmica a `heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL \| MALLOC_CAP_8BIT)` em [`src/espdl_classifier.cpp`](../../src/espdl_classifier.cpp), definindo `internal_budget = 24 KB` quando há `>= 48 KB` contíguos (ou `0` caso contrário). | Boot 100% estável, `sram_min_free = 65,0 KB` (`66.527 B`), `psram_free = 4,19 MB` e inferência em **`164,08 ± 0,27 ms`**. |

*(Nota de compilação menor também corrigida: em `esp-dl 3.x`, `tensor->exponent` tem tipo `dl::ExponentInfo`, exigindo cast explícito `(int)` em operadores ternários `?:` e macros `DL_SCALE`.)*

---

## 4. Como Reproduzir

### 4.1. Conversão `.tflite → .onnx → .espdl` (Docker Python 3.11)
```bash
docker build -t sugarcane-esp-ppq:latest -f scripts/espdl/Dockerfile scripts/espdl/

docker run --rm --user $(id -u):$(id -g) -e HOME=/tmp \
  -v "$(pwd):/workspace" \
  -v "$SUGARCANE_D1_ROOT:/datasets/d1:ro" \
  sugarcane-esp-ppq:latest \
  python3 scripts/espdl/convert_and_quantize_v11.py \
    --d1-root /datasets/d1 \
    --out-dir models/v11/espdl \
    --calib-per-class 20 --val-per-class 10

cp models/v11/espdl/01_model_mbnet_a035_r192_mixed16.espdl data/model_mbnet_int8.espdl
```

### 4.2. Build e Flash do Ambiente Isolado `[env:esp32-s3-espdl]`
```bash
pio run -e esp32-s3-espdl -t upload --upload-port /dev/ttyUSB0
pio run -e esp32-s3-espdl -t uploadfs --upload-port /dev/ttyUSB0
```

Para retornar ao runtime `TFLite Micro + esp-nn` sem perder o LittleFS (ambos `.tflite` e `.espdl` coexistem em `/storage/`):
```bash
pio run -e esp32-s3-devkitm-1 -t upload --upload-port /dev/ttyUSB0
```
