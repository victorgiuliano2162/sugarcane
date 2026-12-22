# Avaliação Crítica da Estratégia `v11` e Oportunidades de Melhoria de Desempenho (Roadmap `v12`)

**Projeto:** Diagnóstico Fitopatológico em Cana-de-Açúcar no ESP32-S3 (TinyML & Edge AI)  
**Hardware Alvo:** ESP32-S3 N16R8 (Xtensa LX7 Dual-Core @ 240 MHz, 16 MB Flash, 8 MB Octal PSRAM @ 80 MHz, 512 KB SRAM interna)  
**Data:** 2026-11-29  
**Fontes analisadas:** [cane_disease_esp32s3_v11.ipynb](../../notebooks/cane_disease_esp32s3_v11.ipynb) · [RELATORIO_CONSOLIDADO_V11_6REDES.md](../../models/v11/RELATORIO_CONSOLIDADO_V11_6REDES.md) · [09_BENCHMARK_MULTI_DATASET_6MODELOS_V11.md](../05_testes_de_desempenho/09_BENCHMARK_MULTI_DATASET_6MODELOS_V11.md) · [07_PLANO_BATERIA_MULTI_DATASET_6MODELOS_V11.md](../05_testes_de_desempenho/07_PLANO_BATERIA_MULTI_DATASET_6MODELOS_V11.md) · CSVs brutos em [`dados/`](../05_testes_de_desempenho/dados/) · [run_evaluation_v11_multi_dataset.py](../../model_inference_tests/run_evaluation_v11_multi_dataset.py)

---

## 1. Objetivo e Escopo

Este documento (i) **audita a estratégia de treino e avaliação da `v11`** (6 redes: `α ∈ {0.35, 0.50, 0.75}` × `{192, 224}`), (ii) **diagnostica por que o desempenho no ESP32-S3 é bom no domínio de treino (`D1`) e fraco fora dele (`D2-B1`)**, e (iii) **propõe um roadmap priorizado e verificável de melhorias** (`v12`).

> [!NOTE]
> **Convenção de evidência.** Cada afirmação é marcada como **[Medido]** (derivada dos CSVs/relatórios do repositório, reproduzível), **[Código]** (lida no notebook/scripts) ou **[Hipótese]** (plausível, **ainda não testada** — exige o experimento indicado). Estimativas de ganho esperado são hipóteses, não resultados.

---

## 2. Resumo Executivo

| # | Achado | Tipo | Impacto |
| :-: | :--- | :-: | :-: |
| 1 | A estratégia de treino é **sólida e reprodutível** no domínio `D1` (anti-leakage por grupo, `4` estágios, QAT com loss desacoplada). Paridade PC↔silício confirmada. | Medido | ✅ Manter |
| 2 | **Gap F32→Int8 de `-3,1` a `-6,0` pp** no teste cego: a quantização ainda custa mais que qualquer diferença entre arquiteturas. | Medido | 🔴 Alto |
| 3 | O `AUROC OOD` de `~60–68%` do benchmark `09` é **subestimado por construção**: mistura `D2-B1` (domain shift, `AUROC ≈ 52%`) com `D1` (`≈ 85%`). Em domínio, o detector por confiança/entropia já é razoável. | Medido | 🟠 Médio (métrica) |
| 4 | **`D2-B1` (`9,5–21%`) não é só falta de capacidade**: é *domain shift* **e** provável **ruído de rótulo na equivalência de classes** (`BrownRust ≠ Rust`, `Viral Disease ≠ Mosaic`). Antes de coletar dados, é preciso validar o próprio bloco. | Medido + Hipótese | 🔴 Alto |
| 5 | Augmentation da `v11` **não cobre variação fotométrica/fundo** (sem brilho, saturação, matiz, *blur*, *cutout*, fundo sintético). | Código | 🔴 Alto |
| 6 | **Calibração colapsa fora do domínio**: confiança média ~`0,65` em `D2-B1` com acerto ~`15%`. | Medido | 🟠 Médio |
| 7 | **Aumentar `α` não ajuda** (`α=0.75` perde para `α=0.35` em `D1`, com `3×` a latência). Capacidade **não** é o gargalo. | Medido | ✅ Descartar `α≥0.50` |
| 8 | `D3 ≈ 94%` com as mesmas 5 classes **pode** indicar sobreposição de origem com `D1` (não é necessariamente generalização real). | Hipótese | 🟠 Médio (validade) |

---

## 3. Auditoria da Estratégia de Treino `v11`

### 3.1. O que está correto e deve ser mantido

| Decisão `v11` | Evidência | Avaliação |
| :--- | :--- | :---: |
| **Anti-leakage em 3 camadas** (MD5 + prefixo + `dHash` invariante a $D_4$ + `GroupStratifiedSplit` 80/10/10) | `19086` imagens limpas → `12520` grupos (razão `1,52`); `0%` de vazamento de grupo [Medido] | ✅ Excelente — evita acurácia inflada (~99%) |
| **`interpolation="area"`** = *Box Averaging* do firmware | Paridade PC↔ESP32 de `95–98%` no Top-1 [Medido] | ✅ Manter |
| **Loss desacoplada no QAT** (Focal+$p^{0.75}$ → CE `smooth=0.02`, pesos neutros) | Evita a degradação de `-7,5…-12,5%` das `v08–v10` [Código/Docs] | ✅ Manter |
| **Protocolo em 4 estágios** (Warmup → 2A → *Clean Cooldown* 2B → QAT) | Acurácia Int8 `87,5–90,2%` | ✅ Manter |
| **Regularização escalonada por `α`** | Sem sinal de *overfit* em `D1` | ✅ Manter (mas ver §7) |
| **Grade `3α × 2 res`** | Dá o mapa Pareto completo | ✅ Mas **fechar a grade** (§3.3) |

### 3.2. Paridade treino ↔ silício (validação do pipeline de inferência)

**[Medido]** O Teste Cego do notebook (`1910` imgs) e o `D1` no silício (`360` imgs) concordam:

| Modelo | Int8 no Teste Cego (PC) | `D1 Top-1` no ESP32-S3 | Δ |
| :--- | :-: | :-: | :-: |
| `α=0.35 @ 192` | 89,90% | 87,50% | -2,40 pp |
| `α=0.50 @ 192` | 87,70% | 87,22% | -0,48 pp |
| `α=0.75 @ 192` | 87,54% | 86,67% | -0,87 pp |
| `α=0.35 @ 224` | 90,16% | 90,28% | +0,12 pp |
| `α=0.50 @ 224` | 89,69% | 89,44% | -0,25 pp |
| `α=0.75 @ 224` | 89,58% | 87,50% | -2,08 pp |

> [!IMPORTANT]
> **Significância estatística.** Com `n=360`, o erro-padrão de uma acurácia ~`88%` é ≈ `1,7 pp` (IC95% ≈ ±`3,4 pp`). As diferenças `D1` entre as 6 redes (`86,7–90,3%`) **estão praticamente dentro do ruído**. Só se pode afirmar com segurança que **`α=0.35 @ 224` não é pior que as demais** — não que seja estritamente melhor. A escolha final deve ser decidida por **custo (latência/arena)** e **robustez**, não por décimos de ponto em `D1`.

### 3.3. Lacunas da estratégia

| # | Lacuna | Tipo | Consequência |
| :-: | :--- | :-: | :--- |
| L1 | **Augmentation apenas geométrica + contraste** (`RandomFlip`, `RandomRotation`, `RandomZoom`, `RandomContrast`, `RandomTranslation` p/ `α≥0.50`). Sem brilho, saturação, matiz, balanço de branco, *blur*, JPEG, *cutout*/*random erasing*. | Código | Rede aprende cor/iluminação/fundo do `D1` como atalho. |
| L2 | **Augmentation *moderada* em `0,65×`** por detecção de pré-augmentação offline. Faz sentido contra *over-augmentation* **geométrica**, mas reduz também a variação fotométrica que seria útil. | Código | Aumenta o risco de *domain shift*. |
| L3 | **`α=0.35` sem MixUp e sem ruído** (`mixup_prob=0`, `noise_std=0`). | Código | O modelo de maior interesse embarcado é o menos regularizado contra shift. |
| L4 | **Um único domínio de treino** (`D1`, Kaggle `akilesh253`, pré-aumentado). | Medido | Sem exposição a câmera/luz/fundo de campo. |
| L5 | **Validação = mesma distribuição que treino** (split por grupo do `D1`). `EarlyStopping`/`ReduceLROnPlateau` escolhem o *checkpoint* otimizando o domínio de origem. | Código | Não há sinal de robustez na seleção de modelo. |
| L6 | **Sem classe/mecanismo de rejeição** treinado (OOD só por confiança *a posteriori*). | Código | `AUROC` limitado fora do domínio. |
| L7 | **Seed única (`42`)** e sem IC. | Código | Diferenças entre redes não são comprováveis (ver [04_ROBUSTEZ_ESTATISTICA_E_SEMENTES_ALEATORIAS.md](04_ROBUSTEZ_ESTATISTICA_E_SEMENTES_ALEATORIAS.md)). |
| L8 | **QAT curto e com `lr` baixo** (`1e-5`, 18–20 épocas, `patience=5`, `start_from_epoch=4`), com quantização por *default* do `tfmot`. | Código | Gap F32→Int8 residual de `-3…-6 pp`. |

---

## 4. Análise Quantitativa dos Resultados

### 4.1. Gap Float32 → Int8 (maior perda "recuperável")

**[Medido]** — [RELATORIO_CONSOLIDADO_V11_6REDES.md](../../models/v11/RELATORIO_CONSOLIDADO_V11_6REDES.md):

| Rede | Acc F32 | Acc Int8 | Δ | F1 Int8 |
| :--- | :-: | :-: | :-: | :-: |
| `α=0.35 @ 192` | 93,04% | 89,90% | -3,14 | 88,77% |
| `α=0.50 @ 192` | 92,20% | 87,70% | -4,50 | 86,44% |
| `α=0.75 @ 192` | 93,56% | 87,54% | -6,02 | 86,02% |
| `α=0.35 @ 224` | 94,03% | 90,16% | -3,87 | 88,93% |
| `α=0.50 @ 224` | 93,40% | 89,69% | -3,72 | 88,67% |
| `α=0.75 @ 224` | 94,14% | 89,58% | -4,55 | 88,30% |

* O **teto Float32 é ~`93–94%`** — a quantização consome `3–6 pp`, **mais que a diferença entre `α=0.35` e `α=0.75`**.
* Redes **maiores perdem mais** na quantização (`α=0.75 @ 192`: `-6,02`), contrariando a expectativa de que mais capacidade ajuda.
* **[Hipótese]** Causas prováveis: calibração `representative_data_gen` restrita ao split de validação; ativações `ReLU6` + `DepthwiseConv` com faixas dinâmicas por-tensor; QAT curto.

### 4.2. Recall por classe — onde está o erro em `D1`

**[Medido]** (teste cego, Int8):

| Classe | `α=0.35 @ 224` | Pior caso entre as 6 redes | Observação |
| :--- | :-: | :-: | :--- |
| `BacterialBlights` | 99,4% | 98,8% | Saturada |
| `Healthy` | 93,9% | 93,6% | OK |
| `RedRot` | 90,4% | 86,2% | Moderada |
| `Rust` | 91,5% | 84,8% | Moderada |
| **`Yellow`** | **82,9%** | **70,9%** | 🔴 Fraca |
| **`Mosaic`** | **74,5%** | **72,0%** | 🔴 Fraca |

Os erros de `D1` se concentram em **`Mosaic` e `Yellow`** — ambas **sintomas foliares cromáticos/difusos** (clareamento, padrão mosqueado), justamente os mais sensíveis a iluminação, balanço de branco e à **perda de textura fina** pelo *Box Averaging* a `192/224` px. É um forte indício de que **augmentation fotométrica** e **resolução efetiva** importam mais que `α`.

### 4.3. Desempenho por bloco de avaliação

**[Medido]** (CSVs `v11_0*_P1.csv`):

| Bloco | Acurácia | Confiança média | Leitura |
| :--- | :-: | :-: | :--- |
| `D1` (360) | 86,7–90,3% | ~0,88–0,90 | Calibrado em domínio |
| `D3` (230) | 88,3–94,3% | ~0,92–0,94 | Suspeitamente alto (§5.3) |
| **`D2-B1` (400)** | **9,5–21,0%** | **~0,62–0,69** | Colapso + **superconfiança** (`~65%` de confiança com `~15%` de acerto) |
| `D2-B2` (120) | 0% (afinidade, não há gabarito) | ~0,65–0,74 | Só informativo |
| `D2-B3` (90) | 0% (por definição OOD) | ~0,63–0,69 | Alvo de rejeição |

Para 4 classes, o acaso é `25%`: **9,5–16,5% está *abaixo* do acaso**, o que **não é compatível com "pouca generalização"** e sim com **erro sistemático** (viés de predição ou rótulo trocado) — veja §5.

---

## 5. Diagnóstico do `D2-B1` (Cross-Domain) — Antes de Coletar Dados

### 5.1. Matriz de confusão `D2-B1` (`α=0.35`, `100` imgs/classe)

**[Medido]** — linha = classe esperada em `D2`; coluna = predição do modelo `v11`.

`α=0.35 @ 224×224` (Top-1 `16,5%`):

| Esperado ↓ / Predito → | `BacterialBlights` | `Healthy` | `Mosaic` | `RedRot` | `Rust` | `Yellow` | Acerto |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `Healthy` | 34 | **7** | 0 | 49 | 8 | 2 | **7%** |
| `Mosaic` | 7 | 53 | **0** | 16 | 0 | 24 | **0%** |
| `Rust` | 5 | 29 | 0 | 46 | **1** | 19 | **1%** |
| `Yellow` | 8 | 10 | 0 | 24 | 0 | **58** | **58%** |

`α=0.35 @ 192×192` (Top-1 `21,0%`): `Healthy→RedRot 60`, `Rust→RedRot 43`, `Rust→Yellow 37`, `Mosaic→Yellow 50`, `Yellow→Yellow 68`.

### 5.2. Interpretação

1. **O modelo nunca prediz `Mosaic` em `D2`** (`0/100` em `224`). O `Mosaic` do `D1` e a classe equivalente de `D2` (`Viral Disease`) **não compartilham aparência visual**.
2. **`Healthy` de `D2` é classificada majoritariamente como doença** (`RedRot` e `BacterialBlights`), com apenas `7%` de acerto. Isto é **o pior sinal prático**: para o usuário, folha sadia gera *falso alerta*.
3. **Só `Yellow` generaliza** (`58–68%`), pois o sintoma amarelo é cromaticamente robusto.
4. **`RedRot` é um "buraco negro" de predição**: absorve `Healthy`, `Rust`, `Yellow` e `OOD` (`29–52` das `90` imagens OOD). O `D2` **não tem** a classe `RedRot`, então o modelo a usa como "doença genérica/desconhecida".
5. **O `D3` (mesmos nomes de classe) acerta `94%`**, portanto **não há bug de ordem de rótulos** nem de pré-processamento (ordem alfabética, RGB/BGR, normalização) — o pipeline de inferência está correto. **[Medido]**

> [!WARNING]
> **A equivalência do bloco `D2-B1` está *assumida*, não *verificada*.** [run_evaluation_v11_multi_dataset.py](../../model_inference_tests/run_evaluation_v11_multi_dataset.py) trata como equivalentes `Healthy Leaves↔Healthy`, `BrownRust↔Rust`, `Viral Disease↔Mosaic` e `Yellow Leaf↔Yellow`. **`BrownRust` (ferrugem-marrom, *Puccinia melanocephala*) e `Rust` do `D1` podem ser patologias/estágios distintos**, e `Viral Disease` é um guarda-chuva de sintomas (mosaico, estria, amarelecimento) mais amplo que `Mosaic`. Parte dos `~84%` de "erro" pode ser **erro de rótulo do protocolo**, não do modelo. **[Hipótese forte — verificar visualmente antes de tomar decisão de dados.]**

### 5.3. Validade de `D3` (risco de sobreposição com `D1`)

**[Hipótese]** `D3` ("sugar-cane/archive") tem as mesmas 5 classes de `D1` e atinge `94%` sem qualquer adaptação. Isso é consistente com **mesma origem/fotos repetidas** (datasets Kaggle de cana frequentemente se derivam uns dos outros). Se houver sobreposição, `D3` **não mede generalização**. O teste é barato: calcular `dHash` invariante a $D_4$ (já implementado no notebook) entre `D1` e `D3` e reportar a fração de quase-duplicatas.

---

## 6. Re-análise do `AUROC OOD`

**[Medido]** — recalculado dos CSVs brutos com a confiança máxima (e a entropia) como escore; positivo = em-distribuição, negativo = `D2-B3` (`Sett Rot`, `smut`, `Dried Leaves`, `90` imgs):

| Rede | `AUROC` do benchmark `09` (mistura) | `D1 vs OOD` (confiança) | `D1 vs OOD` (entropia) | `D3 vs OOD` | **`D2-B1 vs OOD`** |
| :--- | :-: | :-: | :-: | :-: | :-: |
| `α=0.35 @ 192` | 67,85% | 85,0% | 86,2% | 91,5% | 52,7% |
| `α=0.50 @ 192` | 59,80% | 81,6% | 81,5% | 87,1% | 40,1% |
| `α=0.75 @ 192` | 63,64% | 84,2% | 86,8% | 90,8% | 45,1% |
| `α=0.35 @ 224` | 67,47% | 84,2% | 85,7% | 90,3% | 52,4% |
| `α=0.50 @ 224` | 63,29% | 84,3% | 84,8% | 91,2% | 44,4% |
| `α=0.75 @ 224` | 67,67% | 86,2% | 88,0% | 91,5% | 51,2% |

**Conclusões:**
1. O `AUROC` de `60–68%` do benchmark `09` é **uma média entre dois regimes**: em domínio, a rejeição por confiança/entropia chega a **`~85%`**; sob *domain shift* (`D2-B1`), é **`~50%` (acaso)** — porque o próprio modelo **não sabe** que `D2-B1` está fora do domínio (superconfiança).
2. **A entropia supera (ou empata com) a confiança máxima** em todas as redes (+`0,5` a `+2,6 pp`; empate em `α=0.50 @ 192`) — ganho gratuito, sem custo no firmware (o campo `entropia_shannon` já é reportado).
3. Rejeição seletiva em `D1` (**[Medido]**, `α=0.35 @ 224`): aceitando só `confiança ≥ 0,80`, o modelo **mantém `80%` das amostras com `98,3%` de acerto**; com `≥ 0,90`, `74%` das amostras com `98,9%`. **Existe um limiar operacional imediato** (ver §7, M7).

> [!TIP]
> Recomenda-se **reportar `AUROC` por regime** (`D1 vs OOD` e `D2-B1 vs OOD`) no próximo benchmark, em vez de um número único que mascara dois comportamentos distintos.

---

## 7. Oportunidades de Melhoria — Backlog Priorizado

Legenda: **Esforço** (B/M/A), **Ganho esperado** (hipótese), **Custo no firmware** (latência/memória no ESP32-S3).

| ID | Melhoria | Ataca | Esforço | Ganho esperado (hipótese) | Custo firmware |
| :-: | :--- | :-: | :-: | :--- | :-: |
| **M0** | **Auditar `D2-B1` e `D3`** (inspeção visual de amostras + `dHash` `D1×D3`; renomear/excluir classes não equivalentes) | Validade da métrica | **B** | Define o *baseline real* de generalização | Nenhum |
| **M1** | **Augmentation fotométrica e de fundo** (`RandomBrightness`, saturação/matiz, balanço de branco, *gamma*, *blur*, ruído ISO, recompressão JPEG, *cutout*/*random erasing*; opcional: *copy-paste* sobre fundos de campo) | Domain shift; `Mosaic`/`Yellow` | B–M | Maior alavanca em `D2`; melhora `Mosaic`/`Yellow` em `D1` | Nenhum |
| **M2** | **Diversidade de domínio no treino**: incorporar `D2` (e `D3` após M0) ao treino com **split por fonte** (treinar em `D1+D3`, validar em `D2`, ou *leave-one-domain-out*) | Domain shift | M | O único caminho com ganho **estrutural** em campo | Nenhum |
| **M3** | **Seleção de checkpoint por validação multi-domínio** (média/pior caso entre `val(D1)` e `val(D2)`) em vez de só `val_loss` do `D1` | Viés de seleção (L5) | B | Evita escolher modelos *overfit* ao domínio | Nenhum |
| **M4** | **Reduzir o gap F32→Int8**: (a) calibrar `representative_data_gen` com `≥500` amostras **de treino + multi-domínio**; (b) QAT mais longo com `lr` cosseno e *warm restart*; (c) *per-channel* nos `DepthwiseConv`; (d) testar *clipping* de `ReLU6`/*range regularization*; (e) destilação F32→Int8 (*self-distillation*) | Gap `-3…-6 pp` | M | Recuperar `+1…3 pp` Int8 (limitado pelo teto F32 de `93–94%`) | Nenhum (mesmo grafo) |
| **M5** | **Treino de rejeição (OOD-aware)**: classe `Outros/Desconhecido` com `Sett Rot`, `smut`, `Dried Leaves`, solo, palha, mão, céu; ou *Outlier Exposure*/regularização de entropia | `AUROC OOD`, falso alerta | M | Elevar `AUROC` fora do domínio; reduzir `Healthy→doença` | `+1` neurônio de saída (desprezível) |
| **M6** | **Calibração pós-treino**: *temperature scaling* em validação multi-domínio e/ou `label_smoothing` maior no QAT | Superconfiança | B | ECE fora de domínio ↓; torna limiares úteis | Escala nos logits (trivial) |
| **M7** | **Política de decisão no firmware**: rejeitar/“incerto” quando `entropia > τ` ou `confiança < 0,80`; Top-2 + “reenvie a foto” | Falso alerta; UX | B | `98%` de acerto em `~80%` das amostras em `D1` (§6) | Comparação escalar |
| **M8** | **Rebalanceamento de ênfase `Mosaic`/`Yellow`** (*class weights* só nelas ou *hard-example mining*) e **resolução efetiva** (crop central ou 2º *crop* de maior detalhe) | Recall `70–85%` | M | `+3…6 pp` de recall nas duas classes | Se 2º *crop*: `+1` inferência (`≈ +550 ms`) |
| **M9** | **Multi-seed (`≥3`) com IC95%** para as 2 finalistas (`α=0.35 @ 192/224`) | Validade estatística (L7) | M (tempo de GPU) | Decisão final defensável | Nenhum |
| **M10** | **Aumentar `n` dos blocos de avaliação** (`D1`: `60→≥150`/classe; `D2-B1`: após M0) | Largura do IC | B | IC95% de ±3,4 pp → ±2 pp | Tempo de bancada (~`2×`) |
| **M11** | **Teste em campo**: fotos reais com a câmera do ESP32 (OV2640 / a usada no projeto) sob luz variada | Validade externa | M | Único teste que reflete o uso real | Nenhum |
| **M12** | **Visualização por classe (boxplots) e análise de melhores/piores casos (além da média)**: script reutilizável (`scripts/plot_class_distributions_and_extremes.py`) aplicado primeiro aos CSVs `v11` (baseline) e integrado ao treino/teste `v12` — boxplots por classe de $p(y_{\text{true}})$, margem de decisão, entropia, gap F32→INT8 por amostra, latências (`decode_ms`/`inferencia_ms`) e Recall/F1 multi-seed; tabelas de quantis (`Min`, `P5`, `Q1`, `Mediana`, `Q3`, `P95`, `Max`, `IQR`), destaque de `worst-class`, taxa de erros de alta confiança (`conf ≥ 0,80`) e galeria visual Top-K melhores / piores / fronteira | Diagnóstico fino de `Mosaic`/`Yellow`, quantização e superconfiança (`D2-B1`) | B | Torna visíveis caudas de erro, regressões na pior classe e falhas críticas que médias agregadas mascaram | Nenhum (offline / pós-processamento) |

### 7.1. O que **não** vale a pena (evidência contra)

| Ideia | Evidência contra |
| :--- | :--- |
| Aumentar `α` (`0.50`, `0.75`) | `D1` não melhora (`86,7–87,5%` @ 192; `87,5–89,4%` @ 224), `D2-B1` não melhora, quantização perde mais (`-4,5…-6,0 pp`), latência `2,4–3×` maior ([09_BENCHMARK](../05_testes_de_desempenho/09_BENCHMARK_MULTI_DATASET_6MODELOS_V11.md)). |
| Coletar apenas **mais imagens do mesmo `D1`** | `D1` já tem teto Float32 `~94%` e o shift é de domínio, não de volume. |
| Trocar de arquitetura **antes** de M0–M4 | Os gargalos medidos (shift, quantização, equivalência de rótulos) independem da arquitetura. |
| `MobileNetV3`/`EfficientNet-Lite` agora | Risco de operadores não suportados em `MicroMutableOpResolver<6>` ([06_ESTUDO_COMPARATIVO](06_ESTUDO_COMPARATIVO_VERSOES_MOBILENET_E_VIABILIDADE_ESP32S3.md)); só reavaliar se M1–M5 saturarem. |

---

## 8. Roadmap Proposto `v12` (Ordem de Execução)

```mermaid
flowchart LR
    A["M0: Auditar D2-B1 e D3<br/>(1 dia, sem treino)"] --> B["M10 + M7: Reavaliar<br/>com n maior e limiar"]
    B --> C["M1 + M3: Aug. fotométrica<br/>+ seleção multi-domínio"]
    C --> D["M2: Treino multi-domínio<br/>(split por fonte)"]
    D --> E["M4 + M6: Gap Int8 e calibração"]
    E --> F["M5: Classe Desconhecido"]
    F --> G["M9 + M11: Multi-seed<br/>e teste em campo"]
```

| Fase | Entregável | Critério de aceite (mensurável) |
| :-: | :--- | :--- |
| **F0** | Relatório de auditoria de `D2-B1`/`D3` + novo mapa de classes equivalentes + **baseline visual `v11` (`M12`: boxplots por classe e ranking de melhores/piores casos dos CSVs `v11`)** | Nova acurácia `D2-B1` **recalculada** só com classes verificadas; fração de quase-duplicatas `D1×D3` reportada; baseline de quantis (`P5/P50/P95/Min/Max`) e erros `conf ≥ 0,80` gerado |
| **F1** | Notebook `v12` com M1 + M3 + **M12 nativo** (apenas as 2 finalistas: `α=0.35 @ 192/224`, ou variantes enxutas do [Plano de Aceleração](../04_otimizacao_hardware_e_firmware/05_PLANO_ACELERACAO_INFERENCIA_V11_ESP32S3.md)) | `D2-B1 (verificado)` ↑ ≥ `+10 pp` vs. `v11`; `D1 Int8` ≥ `v11 − 1 pp`; **boxplots por classe + galeria Top-K melhores/piores/fronteira** sem regressão na pior classe (`Mosaic`/`Yellow`) |
| **F2** | Treino multi-domínio (M2) | Acurácia *leave-one-domain-out* `≥ 60%` nas classes equivalentes verificadas; `worst-group accuracy` reportada além da média |
| **F3** | M4 + M6 | Gap F32→Int8 ≤ `2 pp` (com boxplot do $\Delta p_i$ por classe e auditoria dos piores *flips* F32→Int8); ECE fora de domínio ≤ `15%` |
| **F4** | M5 | `AUROC (D1+D2 vs OOD)` ≥ `85%`; `Healthy→doença` em `D2` ≤ `20%`; queda mensurável nos erros de alta confiança (`conf ≥ 0,80`) |
| **F5** | M9 + M11 | Média ± IC95% + **boxplots por classe entre `3` seeds** (destacando `Min`/`Max` e `worst-class`); acerto em campo ≥ `75%` |

> [!NOTE]
> **Observabilidade em Silício (CPU e Memória por Task):** A validação embarcada da `v12` em ESP32-S3 incorpora adicionalmente a suite **T6** do [05_PLANO_ACELERACAO_INFERENCIA_V11_ESP32S3.md](../04_otimizacao_hardware_e_firmware/05_PLANO_ACELERACAO_INFERENCIA_V11_ESP32S3.md) (tempo de CPU por task via `RunTimeStats` sob demanda + Stack High-Water Mark + Heap SRAM/PSRAM por task em build de perfilamento `[env:esp32-s3-profile]`), garantindo que nenhuma evolução do modelo ou pipeline introduza contenção de CPU ou regressão de memória por task.

> [!IMPORTANT]
> **Restrições de hardware preservadas.** M1–M7 e M9–M11 **não alteram o grafo**: `.tflite` com os mesmos 6 operadores, arena `838 KB` e latência `~552 ms` (`α=0.35 @ 224`) inalteradas. Somente M5 acrescenta 1 saída (`NUM_CLASSES=7`), exigindo as atualizações de `LABELS[]` listadas em [08_RASTREABILIDADE_TAXONOMIA_E_IMPACTO_CODIGO_V07_A_V11.md](08_RASTREABILIDADE_TAXONOMIA_E_IMPACTO_CODIGO_V07_A_V11.md).

---

## 9. Recomendação de Modelo para Continuar

| Cenário | Modelo | Justificativa |
| :--- | :--- | :--- |
| **Base para o `v12`** | **`α=0.35 @ 224×224`** | Melhor `D1` (`90,28%`), melhor `D3`, gap Int8 `-3,87`, arena `838 KB`, `~552 ms`. |
| **Alternativa de baixa latência** | `α=0.35 @ 192×192` | `~405 ms`, arena `642 KB`; **melhor `AUROC OOD`/`D2-B1`** do lote; `D1` estatisticamente equivalente (`n=360`). |
| **Descartar** | `α=0.50`, `α=0.75` (ambas as resoluções) | Sem ganho mensurável com `1,3–3×` de custo. |

---

## 10. Limitações Desta Análise

* **Amostra do benchmark pequena** (`P1`: `1200` imgs/modelo) → IC95% largos; diferenças < `3 pp` não são conclusivas.
* **Não foi feita inspeção visual** das imagens de `D2`/`D3` neste documento; as hipóteses sobre rótulos e sobreposição (§5.2–5.3) precisam do M0.
* **Ganhos esperados** (coluna do §7) são estimativas de engenharia, não medições.
* `D2-B2` não possui gabarito de acurácia (`0%` por construção); só se interpreta por afinidade/entropia.
* Uma única *seed* (`42`) em todas as redes.

---

## 11. Reprodução dos Números Deste Documento

Os valores de §4.3, §5.1 e §6 foram recalculados dos CSVs em [`docs/05_testes_de_desempenho/dados/`](../05_testes_de_desempenho/dados/) (colunas `bloco`, `classe_esperada`, `classe_predita`, `confianca`, `entropia_shannon`, `correto_top1`). O `AUROC` foi calculado como a probabilidade de que uma amostra em-distribuição tenha escore maior que uma OOD (estatística de Mann-Whitney, empates = `0,5`), usando `confianca` (ou `-entropia_shannon`) como escore.
