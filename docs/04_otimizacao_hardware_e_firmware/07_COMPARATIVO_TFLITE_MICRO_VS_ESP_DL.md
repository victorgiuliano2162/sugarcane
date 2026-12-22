# Comparativo Arquitetural: `TFLite Micro + esp-nn` vs. `ESP-DL` no ESP32-S3

**Data:** `2026-12-22`  
**Status:** Estudo Técnico e Roteiro da Prova de Conceito (**Marco M4**)  
**Referências:** [`05_PLANO_ACELERACAO_INFERENCIA_V11_ESP32S3.md`](05_PLANO_ACELERACAO_INFERENCIA_V11_ESP32S3.md) · [`06_GUIA_MICROPROFILER_CAMADAS_TFLM_ESP32S3.md`](06_GUIA_MICROPROFILER_CAMADAS_TFLM_ESP32S3.md) · [`src/tflite_classifier.h`](../../src/tflite_classifier.h)

---

## 1. Visão Geral das Duas Abordagens

Atualmente o projeto Sugarcane executa redes INT8 no ESP32-S3 N16R8 utilizando **`TensorFlow Lite Micro` + `esp-nn 1.4.2`**, alcançando **`371,6 ms`** de inferência no modelo campeão `MobileNetV2 α=0.35 @ 192×192` (`M1.3 + M2.3`, ciclo `509,7 ms` / `1,96 FPS`).

A alternativa em estudo (**`M4`**) é o **`ESP-DL`**, biblioteca oficial de *deep learning* embarcado da própria Espressif, projetada especificamente para o conjunto de instruções vetoriais **PIE 128-bit** e para a hierarquia **SRAM/Octal PSRAM** do ESP32-S3.

```mermaid
flowchart LR
    subgraph TFLM["Abordagem Atual: TFLite Micro + esp-nn"]
        T1["Keras / TensorFlow\n(QAT INT8)"] --> T2[".tflite\n(FlatBuffer)"]
        T2 --> T3["ESP32-S3:\nMicroInterpreter\n+ esp-nn 1.4.2\n(371,6 ms)"]
    end

    subgraph ESPDL["Alternativa (M4): ESP-DL Nativo"]
        E1["Modelo Float32\n(Keras/PyTorch)"] --> E2["ONNX\n(tf2onnx)"]
        E2 --> E3["esp-ppq\n(Calibração + Quantização)"]
        E3 --> E4[".espdl\n(Grafo compilado)"]
        E4 --> E5["ESP32-S3:\nesp-dl Runtime\n(PIE 128-bit, meta 200-270 ms)"]
    end
```

---

## 2. Ferramentas e Cadeia de Produção

| Etapa | `TFLite Micro + esp-nn` (Atual) | `ESP-DL` (PoC `M4`) |
| :--- | :--- | :--- |
| **Treino / Exportação** | TensorFlow / Keras (`tfmot` QAT) → `.tflite` direto | Keras/TF → `tf2onnx` → `.onnx` (ou PyTorch → `.onnx`) |
| **Quantização** | **QAT** (Quantization-Aware Training) no próprio TF | **PTQ** (ou QAT exportado em Float) via **`esp-ppq`** (calibração com dataset representativo, INT8 por canal/camada ou *mixed-precision* INT8/INT16) |
| **Formato no LittleFS** | `.tflite` (`617 KB` no campeão `01`) | `.espdl` (pode também ser embutido na Flash ou carregado de `/storage`) |
| **Componente ESP-IDF** | `espressif/esp-tflite-micro` + `espressif/esp-nn` (`1.4.2`) | `espressif/esp-dl` (API C++ `dl::Model`) |
| **Execução / Kernels** | Interpretador FlatBuffer + kernels `esp-nn` com Fork-Join Dual-Core (`Core 1` + worker `Core 0`) | Runtime nativo Espressif com **fusão de operadores**, layout de memória otimizado para PIE e escalonamento próprio (alocação estática + scratch SRAM) |
| **Validação de Paridade no PC** | `ai_edge_litert.interpreter` (`run_silicon_parity_v11.py`) | `esp-ppq` / `onnxruntime` (comparando saída quantized simulada no PC ↔ saída real `.espdl` no ESP32-S3) |
| **Perfilamento por camada** | `SugarcaneOpProfiler` (`#ifdef ENABLE_TFLM_PROFILER`) | Utilitários de perfilamento nativos de `dl::Model` / `esp_timer_get_time()` |

---

## 3. Prós e Contras Objetivos

| Critério | `TFLite Micro + esp-nn` (Atual) | `ESP-DL` (Proposta `M4`) |
| :--- | :--- | :--- |
| **Latência de inferência** | **`371,6 ms`** (`α=0.35 @ 192×192`, `M1.3+M2.3`). Já próximo do teto do interpretador sem mudar o modelo. | **Potencial de `-25%` a `-45%`** *(hipótese a medir em silício)*, especialmente em `OP[00..04]` (`175 ms` hoje), por melhor layout de memória, *padding* e fusão de ops. |
| **Uso de memória** | `Arena = 642 KB` PSRAM + `102 KB` scratch SRAM (`52+50`). `40,7 KB` SRAM mínima livre. | Alocação planejada de tensores em tempo de conversão; tende a reduzir fragmentação e tráfego em PSRAM. Suporta carregar pesos direto da Flash (*zero-copy* em alguns modos). |
| **Acurácia / Quantização** | Preserva exatamente o **QAT do Keras/TF**, que historicamente fecha melhor o gap `F32 → INT8`. | **`esp-ppq`** usa PTQ avançado (KL, *layerwise equalization*, opção *mixed-precision* INT8/INT16 nas camadas sensíveis). **Risco:** pode perder ou ganhar `0,5–2,0 pp` dependendo da calibração. |
| **Simplicidade do pipeline** | **Alta.** Sai direto do notebook `.ipynb` para `/storage/model_mbnet_int8.tflite`. | **Média.** Adiciona duas etapas extras no PC: `Keras → ONNX → esp-ppq → .espdl`. |
| **Hot-swap via Web (`/api/upload-model`)** | **Maduro e validado** com os 6 modelos `v11`. | **A validar:** precisa testar carregamento dinâmico de `.espdl` via LittleFS no backend alternativo. |
| **Portabilidade** | **Excelente.** Roda no ESP32-S3, QEMU, host PC (`ai_edge_litert`) e outros MCUs ARM/RISC-V. | **Acoplado à Espressif** (ESP32-S3 / ESP32-P4). Não roda diretamente em outros fabricantes. |
| **Custo de manutenção** | **Baixo** — já está implementado, auditado e testado (`T2 = 95,00%`). | **Médio** — manter um ambiente isolado `[env:esp32-s3-espdl]` atrás da interface [`tflite_classifier.h`](../../src/tflite_classifier.h) até provar vantagem clara. |
| **Compatibilidade com `v12`** | Suporta qualquer grafo dentro dos 7 ops registrados no `MicroMutableOpResolver<7>`. | Suporta operadores padrão de visão (Conv2D, DWConv, Add, GAP, FC, Softmax, MaxPool, HardSwish/SiLU), facilitando testar variantes `v12` (incluindo MobileNetV3/EfficientNet-Lite se desejado). |

---

## 4. Pontos de Atenção Específicos para o Nosso Projeto

1. **Pré-processamento JPEG (`image_processor.cpp`):** o `ESP-DL` frequentemente espera entrada com *scale/zero_point* e layout específicos (podendo ser `int8` ou `int16` e NHWC/NCxHWx). O backend alternativo deve **reaproveitar `image_processor.cpp` intacto** (ajustando apenas a conversão/offset de entrada se necessário) para manter comparação justa!
2. **Comparação maçã-com-maçã:** antes de medir `ESP-DL` vs. `TFLite Micro`, devemos travar a **auditoria `F0`** (protocolo único de `D1`/`D2-B1`/`D3`/`OOD`) para que os dois runtimes sejam avaliados exatamente sobre as **mesmas imagens e métricas**.
3. **Sem substituir o caminho estável antes da prova:** a PoC deve viver em `[env:esp32-s3-espdl]` isolado no [`platformio.ini`](../../platformio.ini), mantendo `[env:esp32-s3-devkitm-1]` 100% funcional.

---

## 5. Critério de Decisão (Go / No-Go) para Adoção do `ESP-DL`

Adotar o `ESP-DL` como runtime principal **apenas se** todos os critérios abaixo forem cumpridos em silício real sobre o mesmo modelo (`01` `v11` ou vencedor `v12`):

- [ ] **Velocidade:** redução líquida de inferência **`>= 25%`** frente ao TFLite Micro otimizado (`M1.3 + M2.3` = `371,6 ms` → meta **`<= 279 ms`**).
- [ ] **Qualidade:** `D1 Top-1` e `D1 F1-Macro` dentro de **`± 1,0 pp`** do `.tflite` equivalente (sem regressão severa na pior classe `Mosaic`/`Yellow`).
- [ ] **Estabilidade e Memória:** `sram_min_free >= 24 KB` e zero *leaks* / *panics* em **1.200 inferências contínuas** (`T4 P1`).
- [ ] **Reprodutibilidade:** script de conversão `Keras → ONNX → esp-ppq → .espdl` documentado e determinístico.

---

## 6. Roteiro Prático da PoC (`M4`)

1. **Concluir Auditoria `F0` primeiro** (fixa a régua científica de `D1`, `D2-B1`, `D3` e `OOD`).
2. **Exportar o modelo campeão `01`** (`MobileNetV2 α=0.35 @ 192×192`) para `ONNX` (`tf2onnx`) e quantizar via **`esp-ppq`** com conjunto representativo de calibração de `D1`. *(Testar também se `esp-ppq` consegue importar direto o `.tflite` ou apenas Float32→ONNX.)*
3. **Criar `[env:esp32-s3-espdl]`** no `platformio.ini` com `espressif/esp-dl` e implementar um adaptador fino atrás de [`src/tflite_classifier.h`](../../src/tflite_classifier.h) (mantendo `web_server.cpp`, `image_processor.cpp`, `main.cpp` e Dashboard Vue 3 inalterados).
4. **Executar a bateria comparativa** (`T1`, `T2` adaptado `ONNX/PPQ ↔ ESP-DL`, `T3` `2×100` frames e `T4 P1` `1.200` imagens).
5. **Decidir Go / No-Go** e registrar os resultados em um relatório dedicado em `docs/05_testes_de_desempenho/`.
