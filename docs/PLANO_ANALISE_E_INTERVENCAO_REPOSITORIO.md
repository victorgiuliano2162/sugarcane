# Plano de Análise e Intervenção Sistêmica do Repositório — Projeto Sugarcane

**Status:** 🟡 **Pronto para Execução por Ondas (Aguardando Priorização do Usuário)**  
**Data:** 2026-12-03  
**Base Metodológica:** [systematic-debugging](../.agents/skills/systematic-debugging/SKILL.md) + [verification-before-completion](../.agents/skills/verification-before-completion/SKILL.md)  
**Contexto Anterior:** Continuidade pós-`v11` da auditoria histórica concluída em [PLANO_DE_CORRECAO_AUDITORIA.md](PLANO_DE_CORRECAO_AUDITORIA.md) (que auditou até `v08–v10` em `27/11/2026`, antes da integração da `v11` em `29/11/2026`).

---

## 1. Princípios Operacionais da Varredura

Toda onda de análise e intervenção seguirá duas leis de engenharia sem exceção:

1. **Causa Raiz antes de Correção (`systematic-debugging`):**
   * Nenhum problema encontrado será "remendado" pelo sintoma.
   * Fluxo obrigatório por anomalia: **Reproduzir/Evidenciar → Rastrear Causa Raiz (`root-cause-tracing`) → Formular Hipótese Única → Intervir com Defesa em Profundidade (`defense-in-depth`)**.
2. **Evidência Fresca antes de Concluir (`verification-before-completion`):**
   * Nenhuma onda ou subitem será marcado como concluído sem executar o **comando de verificação completo após a última edição**, inspecionar a saída integral e confirmar `exit code = 0`.
   * Nenhum arquivo é excluído sem listagem explícita de caminho/motivo e aprovação prévia.

---

## 2. Papel das Novas Skills nas Áreas de Documentação

Sim — `systematic-debugging` e `verification-before-completion` são **muito úteis** nas áreas de documentação ([README.md](../README.md), [docs/](./) e [tcc/](../tcc/)), desde que usadas no **papel certo** em complementaridade às skills acadêmicas já instaladas:

| Dimensão da Documentação | Skill Ideal | O que ela faz na prática |
| :--- | :--- | :--- |
| **Integridade factual e divergência numérica** | **`systematic-debugging`** | Quando um número diverge entre CSV bruto, relatório `.md`, `README.md`, código C++ e tabela `.tex`, rastreia a **fonte da verdade** (`root-cause-tracing`) e descobre *onde* a divergência nasceu em vez de "ajustar no olho". |
| **Verificação objetiva de fechamento** | **`verification-before-completion`** | Bloqueia declarar documentação "atualizada" sem checagem automatizada: **0 links quebrados**, **0 arquivos fantasma**, **0 métricas omitidas** em unificações, e **compilação LaTeX limpa** (sem erros ou referências indefinidas `??`). |
| **Redação, narrativa, ABNT e revisão crítica** | **`academic-paper` / `academic-paper-reviewer`** | Mantém o protagonismo em escrita científica, coesão argumentativa, normas ABNT, revisão de literatura e simulação de banca/revisores. |

> [!IMPORTANT]
> **Princípio de Preservação Histórica:** Relatórios datados da era `v07`/`v08` (ex.: Benchmarks 1–8) são registros históricos e **não devem ser reescritos com dados `v11`** — a intervenção documental corrige apenas **documentos vivos/consolidadores** (`README.md`, `docs/README.md`, índices cronológicos, estado de maturidade e `tcc/`) e links/contradições reais.

---

## 3. Mapa das 6 Ondas de Varredura e Intervenção

```mermaid
flowchart TD
    O1["Onda 1 · Firmware ESP32-S3 & Build\n(src/, managed_components/, platformio.ini)"] --> O2["Onda 2 · Frontend Vue 3, Testes & CI\n(frontend/, test/, .github/workflows/)"]
    O2 --> O3["Onda 3 · Scripts Python, Benchmark & HIL\n(model_inference_tests/, scripts/)"]
    O3 --> O4["Onda 4 · Modelos, Notebooks & Gap v11→v12\n(models/, notebooks/, data/)"]
    O4 --> O5["Onda 5 · Infra QEMU + Docker + Kubernetes\n(Plano 10 — Fases 1 a 6)"]
    O5 --> O6["Onda 6 · Documentação Viva & TCC\n(README.md, docs/, tcc/)"]
```

*(As ondas podem ser executadas nessa sequência ou priorizadas conforme sua urgência — por exemplo, rodar Onda 6 + Onda 2 imediatamente enquanto prepara a Onda 5.)*

---

### Onda 1 — Firmware ESP32-S3, Memória e Reprodutibilidade do Build
* **Alvos:** [src/](../src/), [platformio.ini](../platformio.ini), [partitions.csv](../partitions.csv), [sdkconfig.defaults](../sdkconfig.defaults), [managed_components/](../managed_components/), [data/](../data/).
* **Análise (`systematic-debugging`):**
  1. Auditar consistência da migração `v11` em todo `src/` (ex.: resquícios de taxonomia `v08` como `"Healthy Leaves"` em [main.cpp](../src/main.cpp#L273), limites de `kMaxModelTensorBytes`, `kTensorArenaSize` e *scratch buffers* `52 KB + 50 KB`).
  2. Verificar se o patch manual em `managed_components/espressif__esp-nn/src/convolution/esp_nn_conv_esp32s3.c` está preservado, documentado e protegido contra sobrescrita em rebuild limpo.
  3. Conferir alinhamento entre o conteúdo real de [data/](../data/) e o que o firmware carrega no boot (`model_mbnet_int8.tflite` vs `/storage/v11/...`).
  4. Revisar segurança de memória, *race conditions* (`s_ws_mutex`, `s_csv_mutex`, `s_classifier_mutex`) e *warnings* de compilação.
* **Intervenções Previstas:**
  * Sanear inconsistências de causa raiz no firmware sem alterar o comportamento validado em silício.
  * Criar mecanismo reprodutível (patch versionado / verificação no build) para a customização em `esp-nn`.
* **Gate (`verification-before-completion`):**
  * `pio run` concluído com `exit 0` e zero erros;
  * Registro atualizado de uso de Flash/RAM e checagem automática de integridade do patch `esp-nn`.

---

### Onda 2 — Frontend Vue 3, Suíte de Testes Unitários e Pipeline CI
* **Alvos:** [frontend/](../frontend/), [test/test_image_math/](../test/test_image_math/), [scripts/build_and_compress_frontend.py](../scripts/build_and_compress_frontend.py), [.github/workflows/ci.yml](../.github/workflows/ci.yml).
* **Análise (`systematic-debugging`):**
  1. Verificar em `frontend/src/App.vue` o bug já sinalizado em [05_ESTADO_ATUAL_LACUNAS_E_MATURIDADE.md](07_mapeamento_desenvolvimento_e_arquitetura/05_ESTADO_ATUAL_LACUNAS_E_MATURIDADE.md) (`||` convertendo `lat=0.0` sem fix GPS para coordenada hardcoded, em vez de `??`) e checar se o dashboard está compatível com as **6 classes `v11`** + seletor de modelo `select_model`.
  2. Auditar [test_main.cpp](../test/test_image_math/test_main.cpp): hoje reimplementa a função localmente em vez de importar/testar a rotina real de [image_processor.cpp](../src/image_processor.cpp).
  3. Auditar duplicação `.gz` vs arquivos descomprimidos gerados em `data/www/` pelo script de build do frontend.
  4. Auditar lacunas do [.github/workflows/ci.yml](../.github/workflows/ci.yml) (sem validação de testes unitários nem checagem sintática dos scripts Python).
* **Intervenções Previstas:**
  * Corrigir bug de coordenadas GPS (`??`) e alinhar labels/UI com `v11`.
  * Extrair/vincular função pura testável entre `image_processor` e `test_image_math`.
  * Expandir `ci.yml` com checagem Python (`py_compile`), validação de links/estrutura e execução de testes unitários.
* **Gate (`verification-before-completion`):**
  * `npm run build` em `frontend/` com `exit 0`;
  * Execução real dos testes unitários com contagem de `pass/fail` = 0 falhas;
  * `python3 -m py_compile` em todos os `.py` do repositório com `exit 0`.

---

### Onda 3 — Scripts Python de Benchmark, Paridade e Simulação HIL
* **Alvos:** [model_inference_tests/](../model_inference_tests/), [scripts/](../scripts/).
* **Análise (`systematic-debugging`):**
  1. Varrer todos os scripts em busca de caminhos absolutos hardcoded, dependências implícitas do `.venv`, *waits* frágeis (`time.sleep` sem checagem de condição — aplicando `condition-based-waiting.md`) e compatibilidade com o JSON retornado pelo firmware `v11`.
  2. Identificar scripts legados (`v07`/`v08`) vs ativos (`v11`) e verificar se algum deles ainda gera cabeçalhos ou métricas inconsistentes.
* **Intervenções Previstas:**
  * Parametrizar caminhos/hosts via CLI/variáveis de ambiente (preparando reuso direto no QEMU/Docker/K8s).
  * Substituir esperas cegas por polling com condição e timeout explícito.
* **Gate (`verification-before-completion`):**
  * `py_compile` + invocação `--help` em todos os scripts CLI sem exceções;
  * Teste controlado (dry-run / unit test) das funções de cálculo de métricas (Top-1, F1, ECE, AUROC OOD) e parsing JSON.

---

### Onda 4 — Modelos, Inventário `.tflite` e Diagnóstico Controlado `v11 → v12`
* **Alvos:** [models/](../models/), [notebooks/](../notebooks/), [data/](../data/).
* **Análise (`systematic-debugging`):**
  1. Auditar via script todos os `.tflite` existentes (`v7` a `v11` e `data/`): tamanho, MD5, shape de entrada/saída, parâmetros de quantização (`scale`, `zero_point`) e lista exata de operadores TFLite comparada ao `MicroMutableOpResolver<6>` de [tflite_classifier.cpp](../src/tflite_classifier.cpp#L43).
  2. Estruturar a investigação de causa raiz (1 hipótese por vez) dos achados críticos de [09_AVALIACAO_ESTRATEGIA_V11](02_engenharia_de_dados_e_modelos/09_AVALIACAO_ESTRATEGIA_V11_E_OPORTUNIDADES_DE_MELHORIA.md):
     * **Hipótese A:** Origem do gap F32 → Int8 (`-3,1` a `-6,0 pp`) — calibração `representative_data_gen`, duração/LR do QAT ou camadas específicas sensíveis à quantização.
     * **Hipótese B:** Origem da queda em `D2-B1` (`9,5%–21%`) — separar ruído de mapeamento taxonômico vs. *domain shift* fotométrico/fundo.
* **Intervenções Previstas:**
  * Gerar tabela auditada de compatibilidade de operadores/memória para todos os `.tflite` do repositório (insumo direto para o manifesto da Onda 5).
  * Definir protocolo experimental isolado para `v12` (mudança de 1 variável por experimento).
* **Gate (`verification-before-completion`):**
  * Script de inspeção FlatBuffer/TFLite rodado sobre todos os `.tflite` confirmando shapes, MD5 e operadores suportados.

---

### Onda 5 — Testes em Lote via QEMU + Docker + Kubernetes
* **Alvos:** [10_PLANO_TESTES_EM_LOTE_QEMU_ESP32S3.md](05_testes_de_desempenho/10_PLANO_TESTES_EM_LOTE_QEMU_ESP32S3.md) (Fases 1 a 6).
* **Análise & Intervenção:**
  * Executar o Plano 10 de forma incremental: `Dockerfile` (`sugarcane-qemu-runner`) → perfil `[env:esp32s3-qemu]` (`open_eth` + bypass de periféricos) → smoke test & paridade → orquestrador de lote Docker → validação completa em Docker → manifestos e validação em Kubernetes (`Indexed Job`).
  * Aplicar `systematic-debugging` em qualquer falha de `open_eth`, PSRAM ou opcode PIE `esp-nn` no QEMU, e `condition-based-waiting` no readiness check de `/api/status`.
* **Gate (`verification-before-completion`):**
  * Cada fase do Plano 10 só é liberada mediante evidência executada (boot limpo, paridade Top-1/probabilidades medida, lote Docker sem panics e `Indexed Job` concluído com `Succeeded`).

---

### Onda 6 — Auditoria de Documentação Viva, Índices e Produção Acadêmica (`tcc/`)
* **Alvos:** [README.md](../README.md), [docs/README.md](README.md), [docs/](./), [tcc/](../tcc/).
* **Defasagens já identificadas na pré-inspeção (pós-`v11`):**
  1. [README.md](../README.md) ainda descreve `v08` como estado atual da arquitetura (`11 classes`, `800 KB` Arena, `48 KB` scratch, `models/v7..v10`, sem mencionar `v11` nem os benchmarks `07–09` / plano `10`).
  2. [docs/README.md](README.md) omite `08_RASTREABILIDADE_TAXONOMIA_E_IMPACTO_CODIGO_V07_A_V11.md` na seção 2 e omite `07`, `08`, `09` e `10` na seção 5.
  3. [00_INDICE_E_CRONOLOGIA_DE_BENCHMARKS.md](05_testes_de_desempenho/00_INDICE_E_CRONOLOGIA_DE_BENCHMARKS.md) para no Teste 8 (`08/11`, `v08`), sem incorporar a paridade e a bateria `v11` (`29/11`).
  4. [05_ESTADO_ATUAL_LACUNAS_E_MATURIDADE.md](07_mapeamento_desenvolvimento_e_arquitetura/05_ESTADO_ATUAL_LACUNAS_E_MATURIDADE.md) está datado de `23/11` (pré-`v11`).
  5. [tcc/](../tcc/) foi compilado pela última vez em `28/11` (antes da bateria `v11` de `29/11`) — precisa de checagem de escopo (se a monografia/artigo fecha em `v08` ou incorpora `v11`) e verificação de consistência numérica.
* **Intervenções Previstas:**
  * Rodar auditoria automatizada de **todos os links Markdown** em `README.md` e `docs/` (detectando links quebrados ou arquivos removidos).
  * Reconciliar índices e documentos consolidadores separando claramente a linha histórica (`v07–v08`, 11 classes) da evolução atual (`v11`, 6 classes, hot-swap).
  * Checar consistência numérica `.csv` ↔ `.md` ↔ `.tex` (acionando `academic-paper` / `academic-paper-reviewer` para qualquer edição de texto científico em `tcc/`).
* **Gate (`verification-before-completion`):**
  * Script verificador de links e referências retornando **`0` links quebrados**;
  * Conferência numérica automatizada contra os CSVs brutos (`0` divergências);
  * Se `tcc/` for editado: compilação LaTeX com `exit 0` e verificação de ausência de `LaTeX Warning: Reference ... undefined` / `??`.

---

## 4. Ordem Sugerida de Execução (Modo Varredura)

Para maximizar segurança e ganho rápido:

1. **Fase Diagnóstica (Somente Leitura — 1 passada completa):** Executar as checagens de análise das **Ondas 1, 2, 3, 4 e 6** gerando um **Relatório de Achados Priorizados (P0/P1/P2)** com evidência exata (arquivo, linha, saída de comando) antes de alterar código.
2. **Intervenções Cirúrgicas (P0 → P1):** Corrigir os achados aprovados onda por onda, fechando cada uma com seu gate de `verification-before-completion`.
3. **Expansão (Onda 5 — QEMU/Docker/K8s):** Iniciar o Plano 10 sobre uma base já 100% limpa, testada e verificada.
