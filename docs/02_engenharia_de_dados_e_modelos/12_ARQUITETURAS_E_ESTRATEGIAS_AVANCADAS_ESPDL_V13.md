# Arquiteturas Alternativas e Estratégias Avançadas para `ESP-DL` (ESP32-S3) — Guia `v13`

**Data:** `2026-12-24`  
**Contexto:** Complementa [`11_PROTOCOLO_MESCLAGEM_CURADORIA_V13_D1_D2.md`](11_PROTOCOLO_MESCLAGEM_CURADORIA_V13_D1_D2.md), comparando opções de *backbone* e técnicas de treinamento/calibração/quantização compatíveis com o runtime **`ESP-DL`** validado em silício (`01_a035_r160 Full_INT16`: **`155,08 ms` / `3,63 FPS`**; `02_a035_r192 Full_INT16`: **`233,22 ms` / `2,74 FPS`**).

---

## 1. Arquiteturas Alternativas para ESP32-S3 (`ESP-DL`)

| Arquitetura | Operadores-chave | Prós | Contras / Riscos no `ESP-DL` | Prioridade |
| :--- | :--- | :--- | :--- | :---: |
| **`MobileNetV2` (`α=0.35`)** *(atual)* | `Conv`, `Depthwise`, `ReLU6`, `Add` | Validada em silício (`155 ms` / `233 ms`); `Full_INT16` com `MAE = 0,0012–0,0022`; ótimo equilíbrio acurácia × latência; ampla base comparativa `v11`/`v12` | Gargalo de latência concentrado em `OP[00..04]` (`~47%` do tempo no `TFLM`); menor capacidade intrínseca que redes grandes | **Referência** |
| **`MobileNetV1` (`α=0.50 / 0.75`)** | `Conv`, `Depthwise`, `ReLU` | Grafo **totalmente linear** (sem *skip connections* `Add`); menor pressão de buffers intermediários em SRAM; quantização muito previsível | Costuma ter acurácia ligeiramente inferior à `V2` no mesmo orçamento de parâmetros | Média |
| **`ShuffleNetV2` (`0.5× / 1.0×`)** | `Conv`, `Depthwise`, `ReLU`, `Concat`, `ChannelShuffle` | `ReLU` puro; excelente relação MACs/acurácia; boa estabilidade numérica | `ChannelShuffle` (`Reshape` + `Transpose` + `Reshape`) precisa ser validado no `esp-ppq`/`ESP-DL` — pode gerar cópias de memória caras | Média |
| **`EfficientNet-Lite0`** | `Conv`, `Depthwise`, `ReLU6`, `Add` (sem `SE`) | Projetada para *edge*; costuma superar `MobileNetV2 α=0.35` em texturas e lesões finas (`Mosaic`/`Rust`) | **~2–3× mais MACs** que `MobileNetV2 α=0.35` → latência tende a ultrapassar `350–500 ms` no ESP32-S3 | Baixa (se meta é FPS) |
| **`MobileNetV3-Small`** | `Conv`, `Depthwise`, `HardSwish`, `SE` | Alta acurácia por parâmetro; atenção de canal (`SE`) ajuda em sintomas localizados | `HardSwish` e blocos `SE` (`GlobalAvgPool + Mul`) geram LUTs e maior sensibilidade à quantização potência-de-2 no `ESP-DL`; exige validação empírica no silício | Média-Baixa |

> **Conclusão prática sobre backbones:** para o ESP32-S3 N16R8, trocar a `MobileNetV2 α=0.35` por outra rede tende a trazer ganhos modestos (ou até piora de latência/SRAM), enquanto o **maior retorno** hoje vem de **dados (`D1 + D2-B1`)** e das **estratégias de custo zero em inferência** abaixo.

---

## 2. Estratégias Avançadas (Ponto 2) — Prós, Contras e Custo Real

### 2.1 *Knowledge Distillation* (Professor → Aluno)
Treina-se primeiro um modelo **professor** robusto no Colab (ex.: `ConvNeXt-Small`, `ResNet-50` ou `EfficientNet-B2`) em `D1 + D2-B1`, e em seguida a **`MobileNetV2 α=0.35`** aprende combinando os rótulos reais (*hard labels*) com a distribuição suave do professor (*soft labels*, `KLDivLoss` com temperatura `τ`).

- **Prós:**
  - **Custo ZERO no ESP32-S3:** a arquitetura final, o tamanho `.espdl` e a latência (`155 ms` / `233 ms`) permanecem idênticos.
  - Melhora comprovada de **generalização *lab-to-field***, suavizando fronteiras de decisão (ajuda muito quando `BacterialBlights`/`RedRot` só existem em `D1`).
  - Forte potencial para melhorar também calibração (`ECE`) e separação OOD.
  - Excelente contribuição metodológica/comparativa para o TCC (`v13 baseline` vs `v13 + KD`).
- **Contras:**
  - Exige treinar 1 modelo professor extra no Colab (adiciona ~`10–25 min` de GPU em `A100`/`L4`, feito **apenas uma vez** para servir ambos os alunos `160` e `192`).
  - Introduz 2 hiperparâmetros extras (`τ` da destilação e peso `α_kd` entre *hard* e *soft loss*).
- **Custo no silício:** **`0 ms` / `0 B`**.
- **Referência:** Hinton, G., Vinyals, O., & Dean, J. (2015). *Distilling the Knowledge in a Neural Network.* arXiv:1503.02531.

### 2.2 *Temperature Scaling* (Calibração Pós-Treino)
Ajusta **1 único escalar positivo `T`** sobre os *logits* (`logits / T` antes do `Softmax`) minimizando a *Negative Log-Likelihood* (`NLL`) no conjunto de validação (`val`), sem alterar nenhum peso do backbone.

- **Prós:**
  - **Simplicidade máxima:** leva segundos após o treino.
  - Reduz diretamente o **`ECE`** (*Expected Calibration Error*) e tende a estabilizar limiares de confiança/rejeição.
  - **Truque limpo para `ESP-DL`:** basta dividir `head.weight` e `head.bias` por `T` **antes** de exportar o `.onnx` — o modelo já sai calibrado **sem nenhuma alteração no firmware C++** e com **`0 ms`** de custo!
- **Contras:**
  - Não altera o `Top-1` (a ordem relativa dos *logits* permanece a mesma).
  - Sozinho não corrige *overfitting* de domínio (`D2-B1`) nem erros graves de classificação.
- **Custo no silício:** **`0 ms` / `0 B`** (absorvido na camada `head`).
- **Referência:** Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). *On Calibration of Modern Neural Networks.* ICML 2017, PMLR 70:1321–1330.

### 2.3 Score OOD por Energia / *Max-Logit* (`Energy-Based OOD`)
Em vez de usar apenas Entropia de Shannon ou `MSP` sobre probabilidades `Softmax`, avalia-se o *Energy Score* `E(x) = -log(sum(exp(logit_i)))` (ou `-max(logit_i)`) diretamente sobre os *logits* crus da camada linear final.

- **Prós:**
  - Frequentemente supera `MSP`/Entropia na separação **in-domain × OOD** (`AUROC` e `FPR@95%TPR`), pois o `Softmax` satura e perde a magnitude absoluta da ativação.
  - Não exige novo treinamento nem dados OOD para o método *baseline*.
  - Na avaliação offline em PyTorch é **trivial** (basta não aplicar `Softmax`).
- **Contras:**
  - **Para rodar *on-chip* no ESP32-S3:** requer exportar o `.onnx`/`.espdl` **sem o nó `Softmax` final** (saída = 6 *logits* crus) e calcular `Softmax` + `Energy` em C++ em `src/espdl_classifier.cpp` (6 floats, custo `< 0,01 ms`).
  - Exige cuidado para manter compatibilidade com o contrato JSON atual do dashboard/WebSocket.
- **Custo no silício:** **`< 0,01 ms`** (se habilitado no firmware).
- **Referência:** Liu, W., Wang, X., Owens, J., & Li, Y. (2020). *Energy-based Out-of-distribution Detection.* NeurIPS 2020.

### 2.4 *QAT* (*Quantization-Aware Training*) em `INT8`
Simula a quantização simétrica potência-de-2 (`ESP-DL INT8`) via *FakeQuant* nas etapas finais do fine-tuning em PyTorch, permitindo que os pesos se adaptem ao arredondamento de 8 bits.

- **Prós:**
  - Única forma confiável de rodar **`INT8` puro** na `MobileNetV2 α=0.35` sem o colapso severo visto no `v12` (`22%–26%`).
  - Pode reduzir a latência do `02_a035_r192` de **`233 ms` (`Full_INT16`)** para **`~155–165 ms` (`INT8`)** e o tamanho `.espdl` de `904 KB` para `~500 KB`.
  - Reduz também a pressão de SRAM interna (hoje em `31,4 KB` no `Full_INT16` vs `47,5 KB` no `Mixed4`).
- **Contras:**
  - **Maior complexidade de engenharia:** exige acoplar o grafo `esp-ppq` ao loop de treino PyTorch (`torch.autograd` com *Straight-Through Estimator* / export compatível), com risco de instabilidade de gradiente e bugs difíceis de depurar no Colab.
  - Pode não superar `Full_INT16` em acurácia — o `Full_INT16` já entrega `MAE = 0,0012–0,0022` e `155 ms` no `160×160`.
  - No `01_a035_r160`, o ganho de velocidade sobre os `155 ms` do `Full_INT16` tende a ser menor que no `192×192`.
- **Custo no silício:** **Positivo** (potencial `-60` a `-75 ms` no `192×192` e `+16 KB` de SRAM livre).

---

## 3. Matriz de Viabilidade para a Geração `v13`

| Estratégia | Esforço de Implementação | Custo Extra no Colab | Impacto no Silício | Decisão Recomendada |
| :--- | :---: | :---: | :---: | :--- |
| **`Temperature Scaling` (absorvido no `head`)** | **Muito baixo** (`~20` linhas) | `< 10 s` | `0 ms` / `0 B` | **Incluir já na `v13`** |
| **`Energy` / `Max-Logit` (métrica offline + logits `.pt`/`.onnx` salvos)** | **Muito baixo** (`~15` linhas offline) | `0 s` | `0 ms` (offline) / `< 0,01 ms` (opcional C++) | **Incluir já na avaliação `v13`** (opcional no firmware depois) |
| **`Knowledge Distillation` (`ConvNeXt-Small`/`ResNet-50` → `MobileNetV2`)** | **Baixo-Médio** (`~100` linhas) | `+10–25 min` (1× professor) | `0 ms` / `0 B` | **Incluir já na `v13`** (comparando *sem KD* vs *com KD*!) |
| **`QAT INT8` (`esp-ppq`)** | **Alto** (acoplamento no loop PyTorch) | `+15–30 min` / modelo | `-60 a -75 ms` no `192` | **Deixar para `v13.1` / experimento isolado** (só se precisar de `192×192` abaixo de `200 ms`) |

> **Recomendação científica (ablation limpo para o TCC):**  
> 1. **`v13-base`:** `D1 + D2-B1` (6 classes) + `Temperature Scaling` + avaliação `Energy/MSP/Entropia` → mede o ganho **puro dos dados**.  
> 2. **`v13-KD`:** mesmos dados/split + *Knowledge Distillation* a partir de um professor forte (`ConvNeXt-Small` ou `ResNet-50`) → mede o ganho **puro da destilação**.  
> 3. **`v13.1-QAT` (opcional):** somente sobre o vencedor (`v13-base` ou `v13-KD`), caso queira acelerar o `192×192` de `233 ms` para `~160 ms`.
