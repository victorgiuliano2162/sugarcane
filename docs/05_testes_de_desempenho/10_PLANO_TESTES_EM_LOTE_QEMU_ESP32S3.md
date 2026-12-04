# Plano de Testes em Lote de Arquiteturas no ESP32-S3 via QEMU

**Status:** 🟡 **Em Planejamento (Aguardando Decisões do Usuário)**  
**Data:** 2026-12-03  
**Hardware Alvo Emulado:** Espressif ESP32-S3 N16R8 (Xtensa LX7 Dual-Core, 16 MB Flash, 8 MB PSRAM, partição LittleFS `/storage` de 10 MB)  
**Referências do Repositório:** [platformio.ini](file:///home/victor/projects/sugarcane/platformio.ini) · [partitions.csv](file:///home/victor/projects/sugarcane/partitions.csv) · [sdkconfig.defaults](file:///home/victor/projects/sugarcane/sdkconfig.defaults) · [main.cpp](file:///home/victor/projects/sugarcane/src/main.cpp) · [tflite_classifier.cpp](file:///home/victor/projects/sugarcane/src/tflite_classifier.cpp) · [run_evaluation_v11_multi_dataset.py](file:///home/victor/projects/sugarcane/model_inference_tests/run_evaluation_v11_multi_dataset.py)

---

## 1. Diagnóstico do Cenário Atual

* **Firmware e Build:** Projeto baseado em ESP-IDF gerenciado via PlatformIO ([platformio.ini](file:///home/victor/projects/sugarcane/platformio.ini)), configurado para ESP32-S3 N16R8 com tabela de partições customizada ([partitions.csv](file:///home/victor/projects/sugarcane/partitions.csv)) contendo `factory` (4 MB) e `storage` LittleFS (10 MB).
* **Infraestrutura de Teste Existente:** O firmware já suporta *hot-swap* de modelos `.tflite` via comando WebSocket `select_model` ([tflite_classifier.cpp](file:///home/victor/projects/sugarcane/src/tflite_classifier.cpp)) e telemetria detalhada de memória (`arena_used_bytes`, *scratch buffers* em SRAM, `sram_min_free_bytes`, `psram_free_bytes`). O orquestrador [run_evaluation_v11_multi_dataset.py](file:///home/victor/projects/sugarcane/model_inference_tests/run_evaluation_v11_multi_dataset.py) já automatiza envio sequencial, `--resume` em CSV e geração de relatórios.
* **Ambiente Local:** `pio` e `docker` estão disponíveis na máquina; o binário `qemu-system-xtensa` da Espressif ainda não está instalado.

---

## 2. Alinhamento Crítico: O que o QEMU Valida (e o que NÃO Valida)

O fork da Espressif (`espressif/qemu`, máquina `-M esp32s3`) é um **emulador funcional**, não um simulador *cycle-accurate*. É fundamental separar o que pode ser validado no QEMU do que ainda exigirá validação final no silício físico.

| O que o QEMU valida com alta fidelidade ✅ | O que o QEMU NÃO mede com fidelidade ⚠️ |
| :--- | :--- |
| **Acurácia e Paridade Numérica Real:** Executa o binário Xtensa exato (`JPEGDEC` + `BoxAvg` + `TFLite Micro` + `esp-nn`), permitindo validar acurácia Top-1/Top-2, F1, matriz de confusão, ECE e OOD em lote. | **Latência real em milissegundos (`infer_ms`, `decode_ms`):** O tempo de relógio depende da CPU do host, sem modelar *wait states* da Octal PSRAM 80 MHz DDR, faltas de cache ou throughput real do silício. |
| **Orçamento de Memória e Estabilidade:** Valida `arena_used_bytes`, alocação de *scratch buffers* em SRAM interna (`52 KB + 50 KB`), `sram_min_free_bytes`, uso de PSRAM, operadores faltantes no `MicroMutableOpResolver` e detecção de *OOM* / *Guru Meditation*. | **Temperatura do chip e Wi-Fi/RF:** O sensor térmico interno (`driver/temperature_sensor.h`) e o rádio Wi-Fi não são emulados. |
| **Paralelismo em Lote e CI:** Permite subir múltiplas instâncias do QEMU simultaneamente no PC (ex.: 1 por arquitetura), acelerando triagens de várias redes sem depender da placa física conectada. | **Gargalos de barramento SPI/Cache:** Não substitui o benchmark final de latência e estabilidade térmica no ESP32-S3 físico. |

> [!TIP]
> **Estratégia recomendada:** Usar o QEMU como **filtro rápido e paralelo em lote** (viabilidade de memória, compatibilidade de operadores TFLite Micro, estabilidade e acurácia/paridade) e levar **apenas as arquiteturas finalistas** para medição de latência real no ESP32-S3 físico.

---

## 3. Como Fazer o Firmware Atual Rodar no QEMU (Sem Quebrar o Hardware Real)

A abordagem recomendada é criar um **perfil isolado de build** no [platformio.ini](file:///home/victor/projects/sugarcane/platformio.ini) (`[env:esp32s3-qemu]`) com um arquivo dedicado `sdkconfig.qemu` e a diretiva de compilação `-D QEMU_MODE=1`, mantendo o ambiente da placa física (`[env:esp32-s3-devkitm-1]`) 100% intacto.

### 3.1. Adaptações Pontuais no Firmware

1. **Rede — Substituir Wi-Fi por `open_eth` (Ethernet Emulada):**
   * O QEMU do ESP32-S3 **não emula Wi-Fi**, mas emula nativamente o controlador **OpenCores Ethernet (`open_eth`)**, com driver oficial no ESP-IDF integrado ao LwIP.
   * Ao iniciar o QEMU com `-nic user,model=open_eth,hostfwd=tcp::8081-:80`, o servidor HTTP/WebSocket atual ([web_server.cpp](file:///home/victor/projects/sugarcane/src/web_server.cpp)) fica acessível diretamente em `http://127.0.0.1:8081` e `ws://127.0.0.1:8081/ws`.
   * **Benefício:** Reaproveita quase integralmente os scripts de avaliação existentes ([run_evaluation_v11_multi_dataset.py](file:///home/victor/projects/sugarcane/model_inference_tests/run_evaluation_v11_multi_dataset.py) e [run_silicon_parity_v11.py](file:///home/victor/projects/sugarcane/model_inference_tests/run_silicon_parity_v11.py)), bastando apontar `--host 127.0.0.1:8081`.
   * *(Alternativa mais enxuta: um harness CLI via UART/Serial sem LwIP/HTTP, útil se o objetivo for apenas inferência pura sem testar a pilha WebSocket).*

2. **Periféricos Físicos Não Emulados (sob `#ifdef QEMU_MODE`):**
   * **Wi-Fi (`wifi_init_auto()`):** Substituído por inicialização `open_eth` com IP estático ou DHCP do SLIRP do QEMU.
   * **Sensor Térmico (`init_temp_sensor()`):** Desabilitado em modo QEMU, retornando valor nominal fixo (ex.: `25.0 °C`) para não disparar o *throttling* térmico (`temp > 75.0f`) em [main.cpp](file:///home/victor/projects/sugarcane/src/main.cpp#L281-L284).
   * **GPS NEO-6M (`gps_neo6m_init()`) e mDNS:** Desabilitados sob `QEMU_MODE` para evitar tarefas e logs desnecessários.

3. **PSRAM e Kernels `esp-nn` (SIMD/Dual-Core):**
   * Configurar `sdkconfig.qemu` com o modo de PSRAM compatível com a versão do `espressif/qemu` utilizada (versões `esp-develop-9.x` suportam ESP32-S3 com PSRAM e instruções vetoriais PIE).
   * Validar no *smoke test* (Fase 3) se todos os opcodes PIE usados por `esp-nn` (Conv2D, DepthwiseConv2D) executam com paridade exata; em caso de divergência de alguma instrução no emulador, o fallback controlado é desativar apenas a otimização específica no perfil QEMU e documentar.

4. **Geração da Imagem Única de Flash (16 MB):**
   * O QEMU carrega uma imagem binária contígua de Flash (`flash_image.bin`, 16 MB).
   * O empacotamento é feito automaticamente com `esptool.py merge_bin`, combinando:
     * `bootloader.bin`
     * `partitions.bin`
     * `firmware.bin`
     * `littlefs.bin` (gerado sob demanda para cada arquitetura/lote com os respectivos arquivos `.tflite`).

---

## 4. Arquitetura Proposta para Testes em Lote

Um orquestrador em Python (ex.: `scripts/qemu_batch_runner.py`) consome um **manifesto de arquiteturas** (JSON/YAML) contendo o caminho do `.tflite`, resolução esperada, taxonomia de classes, dataset/amostra e limites de memória.

```mermaid
flowchart LR
    MAN["Manifesto de Arquiteturas\n(modelo .tflite, res, classes, dataset)"] --> BUILD["Gerador de LittleFS\n+ merge_bin (16 MB)"]
    BUILD --> Q1["QEMU Instância 1\n(Porta 8081 - Arq A)"]
    BUILD --> Q2["QEMU Instância 2\n(Porta 8082 - Arq B)"]
    BUILD --> QN["QEMU Instância N\n(Porta 808N - Arq N)"]
    Q1 --> EVAL["Cliente WebSocket\n(envio de lote + coleta JSON)"]
    Q2 --> EVAL
    QN --> EVAL
    EVAL --> OUT["CSVs + Relatório Comparativo\n(Acc, F1, OOD, Arena, SRAM, Status)"]
```

### 4.1. Dois Modos de Execução Suportados

1. **Modo Hot-Swap (1 instância QEMU):**
   * Empacota múltiplos modelos `.tflite` na mesma imagem LittleFS (até o limite de 10 MB) e alterna entre eles via `select_model`, replicando exatamente o fluxo da bateria `v11`.
2. **Modo Multi-Instância Paralelo ($N$ instâncias QEMU):**
   * Gera uma imagem `littlefs.bin` + `flash_image.bin` específica por arquitetura (sem limite acumulado de 10 MB entre modelos) e executa $N$ instâncias em paralelo em portas distintas (`8081..808N`).
   * Cada instância tem monitoramento de log serial para capturar automaticamente *panics*, falhas de `AllocateTensors()`, operadores ausentes no `MicroMutableOpResolver` e *timeouts*.

### 4.2. Caminho Evolutivo: Docker Local → Orquestração com Kubernetes

Para evitar retrabalho ao escalar para múltiplos nós ou pipelines distribuídos, a imagem Docker (`sugarcane-qemu-runner`) será desenhada desde o início como **stateless e parametrizável por variáveis de ambiente** (`MODEL_INDEX` / `JOB_COMPLETION_INDEX`, `MANIFEST_PATH`, `DATASET_PROFILE`, `OUTPUT_DIR`):

* **Compatibilidade nativa com Pods sem privilégios:** Como `qemu-system-xtensa` opera em emulação pura de espaço de usuário (TCG), **não requer `/dev/kvm`, nested virtualization nem `--privileged`**.
* **Isolamento de rede por Pod:** Dentro de cada Pod, o QEMU expõe `open_eth` em `127.0.0.1:8080` e o cliente avaliador Python executa no mesmo Pod (ou *sidecar*), eliminando a necessidade de `Service` ou gerenciamento manual de portas.
* **Orquestração via Kubernetes `Indexed Job` (`completionMode: Indexed`):**
  * `completions: N` (uma tarefa por arquitetura do manifesto) e `parallelism: K` (limite de execução simultânea conforme CPU/RAM do cluster);
  * **Configuração e Dados:** Manifesto em `ConfigMap`; datasets/modelos montados via `PVC` (`ReadOnlyMany`) ou baixados de armazenamento de objetos (MinIO/S3); CSVs e logs seriais persistidos em `PVC` compartilhado (`ReadWriteMany`) ou S3;
  * **Resiliência e Governança:** `activeDeadlineSeconds` para encerrar arquiteturas travadas, `backoffLimit` para retentativas e `resources.requests/limits` para previsibilidade de CPU/RAM (~100–250 MB de RAM por instância QEMU);
  * **Consolidação (*Fan-In*):** Um Job final (ou DAG no Argo Workflows) agrega todos os CSVs individuais no relatório comparativo consolidado.

```mermaid
flowchart TD
    DOCKER["Imagem Autocontida\nsugarcane-qemu-runner\n(Validada em Docker Local)"] --> K8S["Kubernetes Indexed Job\n(completionMode: Indexed)"]
    CM["ConfigMap\nManifesto de Arquiteturas"] --> K8S
    PVC_IN["PVC / S3\nDatasets + Modelos .tflite"] --> K8S
    K8S --> P0["Pod 0 (Index 0)\nQEMU :8080 + Avaliador"]
    K8S --> P1["Pod 1 (Index 1)\nQEMU :8080 + Avaliador"]
    K8S --> PN["Pod N-1 (Index N-1)\nQEMU :8080 + Avaliador"]
    P0 --> PVC_OUT["PVC / S3\nCSVs + Logs Seriais"]
    P1 --> PVC_OUT
    PN --> PVC_OUT
    PVC_OUT --> AGG["Job Agregador\nRelatório Comparativo Consolidado"]
```

---

## 5. Roteiro de Implementação em Fases

| Fase | Objetivo | Entregáveis | Critério de Sucesso |
| :---: | :--- | :--- | :--- |
| **1** | **Infraestrutura QEMU (Docker)** | `Dockerfile` (`sugarcane-qemu-runner`) com `qemu-system-xtensa` para `esp32s3`, `mklittlefs`, `esptool` e ambiente Python, parametrizável por variáveis de ambiente. | Boot limpo de imagem de teste ESP32-S3 dentro do container Docker sem `--privileged`. |
| **2** | **Perfil `esp32s3-qemu`** | `[env:esp32s3-qemu]` no `platformio.ini`, `sdkconfig.qemu` e guardas `#ifdef QEMU_MODE` (`open_eth`, bypass de Wi-Fi/Temp/GPS). | Firmware compila sem afetar `[env:esp32-s3-devkitm-1]`. |
| **3** | **Smoke Test & Paridade** | Execução de 1 modelo `v11` no QEMU (Docker) com 10–60 imagens de `D1`. | `/api/status` responde via `127.0.0.1:8080`; LittleFS monta; `esp-nn` roda sem panic; paridade Top-1/probabilidades compatível com PC/silício. |
| **4** | **Orquestrador de Lote (Docker)** | Script `qemu_batch_runner.py` + manifesto de arquiteturas + empacotamento automático de `littlefs.bin`/`merge_bin` + execução paralela via Docker. | Sobe $N$ containers em paralelo, executa avaliação, captura falhas de boot/OOM e gera CSVs + resumo consolidado. |
| **5** | **Validação da Bateria em Docker** | Execução completa do lote inicial em Docker local + triagem de viabilidade (Memória, Estabilidade, Acurácia, F1, ECE, OOD). | Pipeline Docker 100% reproduzível e validado de ponta a ponta antes de ir para Kubernetes. |
| **6** | **Implantação e Validação em Kubernetes** | Manifestos YAML (`k8s/`: `ConfigMap`, `PVC`, `Job` com `completionMode: Indexed`, Job agregador) + teste de validação em cluster local (`k3s`/`kind`) e/ou cluster alvo. | $N$ Pods executam em paralelo respeitando `parallelism`, `resources` e `activeDeadlineSeconds`, sem privilégios extras, produzindo os mesmos CSVs e relatório consolidado da Fase 5. |

---

## 6. Decisões em Aberto (Para Alinhamento)

Antes de iniciar qualquer alteração no projeto, precisamos definir estes pontos:

1. **Escopo de Arquiteturas:** Quais modelos/arquiteturas entram no primeiro lote?
   * *(Ex.: os 6 modelos `v11` em [models/v11/](file:///home/victor/projects/sugarcane/models/v11/), comparativo histórico `v07–v10`, ou novas arquiteturas candidatas — MobileNetV3, EfficientNet-Lite, CNNs customizadas, variantes `v12`?)*
2. **Objetivo Principal do Lote:**
   * Triagem técnica (cabe na Arena/SRAM, operadores TFLite suportados, sem *crash*) e/ou avaliação estatística completa em lote (acurácia, F1, paridade, OOD)?
3. **Ambiente de Execução:** ✅ **Definido:** Validação inicial em **Docker** (Fases 1–5) seguida de implantação e validação em **Kubernetes (`Indexed Job`)** (Fase 6).
4. **Canal de Comunicação com o Firmware:**
   * **`open_eth` + WebSocket** *(reaproveita [web_server.cpp](file:///home/victor/projects/sugarcane/src/web_server.cpp) e os scripts Python atuais)* ou **Harness CLI via UART** *(mais leve, sem pilha LwIP/HTTP)*?
5. **Alvo do Cluster Kubernetes (Fase 6):**
   * Validação inicial em cluster local (`k3s` ou `kind`) na própria máquina, ou você já possui um cluster Kubernetes/homelab disponível?
