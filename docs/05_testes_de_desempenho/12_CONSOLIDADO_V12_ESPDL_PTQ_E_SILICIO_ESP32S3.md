# Consolidado `v12` — PyTorch + `ESP-DL`: Varredura PTQ, Shootout em Silício e `T4 P1` (`1.200` imgs)

**Data:** `2026-12-24`  
**Hardware:** `ESP32-S3 N16R8` (`/dev/ttyUSB0`, `192.168.1.166`, `DCACHE 64KB / LINE 64B / ASSERTIONS_DISABLE / DIO`)  
**Firmware:** `[env:esp32-s3-espdl]` com suporte a entrada `INT8` / `INT16` / `FLOAT` via `classifier_load_input_i8(...)` e hot-swap `.espdl` via `POST /api/upload-model`.

---

## 1. Alterações de Firmware Necessárias para `Full_INT16`

Durante a preparação dos modelos `Full_INT16` gerados pelo `esp-ppq`, identificou-se que o tensor de entrada (`s_input_tensor`) passa de `DATA_TYPE_INT8` (`1 B`/elem.) para `DATA_TYPE_INT16` (`2 B`/elem.). Sem conversão explícita, `main.cpp` descartava todos os frames por divergência de `sizeof`.

- **Correção aplicada:**
  - [`src/tflite_classifier.h`](../../src/tflite_classifier.h), [`src/tflite_classifier.cpp`](../../src/tflite_classifier.cpp), [`src/espdl_classifier.cpp`](../../src/espdl_classifier.cpp) e [`src/main.cpp`](../../src/main.cpp): adicionada `classifier_load_input_i8(const int8_t* src, size_t bytes)` que converte `int8` (`v * 2^-7`) para `int16` (`v * 2^(-7 - exponent)`) com saturação em `[-32768, 32767]`, mantendo `classifier_get_input_bytes()` igual a `W * H * 3` (zero alocação extra).
- **Detalhe WebSocket (`benchmark_mode`):** o parser `strstr` em `src/web_server.cpp` exige `"auth_token":"sugarcane"` sem espaço após `:`. Corrigido nos scripts Python com `separators=(",", ":")`.

---

## 2. Varredura PTQ em Docker (`esp-ppq`, Split Estrito `train → test`)

Foram avaliadas `12` configurações × `4` modelos (`48/48` `status=ok`), calibrando exclusivamente em `train` (`150` imgs) e avaliando exclusivamente em `test` (`300` imgs) de [`split_manifest_v12.json`](../../models/v12/v12_sugarcane_espdl_pytorch/split_manifest_v12.json).  
Relatório completo e gráficos: [`v12_quant_advanced/RELATORIO_QUANTIZACAO_AVANCADA_V12.md`](v12_quant_advanced/RELATORIO_QUANTIZACAO_AVANCADA_V12.md).

| Modelo | `Float32` | `INT8_KL` | Melhor `Mixed_INT16` | `Full_INT16` | Gap `F16` | `MAE F16` | `Match F16` | KB `F16` |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `01_a035_r160` | `89,67%` | `26,00%` | `Top12_KL`: `88,67%` (`527,8 KB`) | **`90,33%`** | **`+0,66 pp`** | `0,0018` | `99,33%` | `904,3` |
| `02_a035_r192` | `92,00%` | `24,67%` | `SNR>0.1`: `85,00%` (`532,5 KB`) | **`92,33%`** | **`+0,33 pp`** | `0,0016` | `99,67%` | `904,3` |
| `03_a050_r192` | `87,67%` | `50,33%` | `Top4_KL`: `86,67%` (`808,0 KB`) | **`87,67%`** | **`+0,00 pp`** | `0,0012` | **`100,00%`** | `1.481,0` |
| `04_a035_r224` | `92,33%` | `22,00%` | `Depthwise`: `80,67%` (`555,1 KB`) | **`91,67%`** | **`-0,66 pp`** | `0,0022` | `99,33%` | `905,5` |

---

## 3. Shootout em Silício Real (`8/8` Modelos, `60` imgs `test`)

Relatório completo: [`v12_silicon_shootout/RELATORIO_SHOOTOUT_V12_SILICIO.md`](v12_silicon_shootout/RELATORIO_SHOOTOUT_V12_SILICIO.md).

| Modelo | Res. | KB | Top-1 (`60` test) | F1 | Inf. (ms) | Dec. (ms) | Ciclo (ms) | FPS | SRAM min (KB) | Temp (°C) |
| :--- | :-: | :-: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`01_a035_r160_Full_INT16`** | `160` | `904,3` | **`91,67%`** | **`91,42%`** | **`155,12 ± 0,37`** | **`108,4`** | **`263,5`** | **`3,80`** | `41,7` | `63,4` |
| `01_a035_r160_Mixed16_Top12` | `160` | `527,8` | `85,00%` | `85,04%` | `192,42 ± 0,53` | `108,5` | `300,9` | `3,32` | `41,7` | `62,2` |
| **`02_a035_r192_Full_INT16`** | `192` | `904,3` | `86,67%` | `86,60%` | `233,33 ± 0,73` | `122,5` | `355,8` | `2,81` | `41,7` | `65,1` |
| `02_a035_r192_Mixed16_SNR01` | `192` | `532,5` | `80,00%` | `80,03%` | `266,17 ± 0,56` | `122,4` | `388,5` | `2,57` | `41,7` | `64,3` |
| `03_a050_r192_Mixed16_Top4` | `192` | `808,0` | `85,00%` | `85,12%` | `191,15 ± 0,40` | `122,4` | `313,6` | `3,19` | `41,7` | `65,5` |
| `03_a050_r192_Full_INT16` | `192` | `1.481,0` | `83,33%` | `83,06%` | `328,85 ± 1,39` | `122,2` | `451,1` | `2,22` | `41,7` | `66,3` |
| `04_a035_r224_Full_INT16` | `224` | `905,5` | `85,00%` | `84,66%` | `324,68 ± 0,54` | `151,5` | `476,2` | `2,10` | `31,4` | `67,2` |
| `04_a035_r224_Mixed16_DW` | `224` | `555,1` | `86,67%` | `86,42%` | `365,55 ± 0,59` | `151,5` | `517,1` | `1,93` | `31,4` | `66,6` |

**Descoberta empírica central:** em todos os modelos `α=0.35`, **`Full_INT16` foi `-33` a `-41 ms` mais rápido que `Mixed_INT16` (`10–17` ops)**, pois elimina as conversões repetidas `INT8 ↔ INT16` entre camadas no `ESP-DL`.

---

## 4. Comparativo Final `T4 P1` (`1.200` imagens) sob Régua `F0`

| Modelo / Runtime | `D1` Top-1 (`*`) | `D1` F1 (`*`) | `ECE D1` | `D2-B1` (ext.) | `AUROC` In-Dom. | `FPR95` In-Dom. | Inf. (ms) | Dec. (ms) | Ciclo (ms) | FPS | SRAM min | PSRAM min | `T_max` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `TFLM v11_01_a035_r192` (`M0`) | `87,50%` | `87,56%` | **`2,42%`** | **`21,00%`** | `86,25%` | **`36,11%`** | `404,79 ± 1,01` | `139,53` | `544,32` | `1,84` | `54,2 KB` | `3,30 MB` | **`46,3°C`** |
| `ESP-DL v11_01_a035_r192 Mixed4` | `83,06%` | `83,02%` | `3,30%` | `14,25%` | `83,32%` | `45,00%` | `164,16 ± 0,38` | `132,02` | `296,18` | `3,38` | `47,5 KB` | **`4,19 MB`** | `67,3°C` |
| **`ESP-DL v12_01_a035_r160 Full_INT16`** | `95,28%` | `95,28%` | `3,70%` | `8,00%` | `83,44%` | `71,94%` | **`155,08 ± 0,31`** | **`120,59`** | **`275,67`** | **`3,63`** | `31,4 KB` | `3,75 MB` | `67,3°C` |
| **`ESP-DL v12_02_a035_r192 Full_INT16`** | `93,61%` | `93,58%` | `4,25%` | `11,25%` | **`88,52%`** | `40,83%` | `233,22 ± 0,60` | `132,16` | `365,38` | `2,74` | `31,4 KB` | `3,39 MB` | `68,3°C` |

> **`(*)` Ressalva metodológica importante:** o bloco `D1` do manifesto legado `T4 P1` sorteia imagens de todo o `D1`, contendo sobreposição com o conjunto de treino do `v12`. Portanto, para comparação justa de acurácia *in-domain* **sem vazamento**, valem os valores do split estrito `test` (`300` imgs, seção 2): **`02_a035_r192 Full_INT16 = 92,33%`** e **`01_a035_r160 Full_INT16 = 90,33%`**. Já o bloco **`D2-B1`** é 100% externo e nunca visto por nenhum modelo.

---

## 5. Conclusões & Próximo Passo (`v13`)

1. **Aceleração e fidelidade no silício validadas:** `ESP-DL Full_INT16` zerou a perda de quantização (`MAE = 0,0012–0,0022`, `Match = 99,3–100%`) e, em `01_a035_r160`, atingiu **`155,08 ms` / `3,63 FPS`** (`2,61×` mais rápido que `TFLM M0`, **`0` leaks** em `1.200` frames).
2. **`02_a035_r192 Full_INT16`** obteve o melhor equilíbrio *in-domain* + OOD (`92,33%` no `test` estrito, **`AUROC In-Domain = 88,52%`** — superando inclusive o `TFLM v11`), com `233,22 ms` / `2,74 FPS`.
3. **Por que `v13` (dados/augmentação/OOD) é o próximo passo de maior impacto:** no **`D2-B1` (100% externo)**, todos os modelos treinados apenas em `D1` colapsam (`8,0%`–`21,0%`), e o `v12` em PyTorch caiu ainda mais que o `v11` (`8–11%` vs `21%`) — sinal claro de que **generalização de campo exige refino do dataset/augmentação** (mais variação de enquadramento, fundo e iluminação) na próxima geração `v13`.
4. **Nota térmica:** `ESP-DL` mantém os 2 núcleos em uso contínuo, elevando `T_max` para `~67–68°C` (vs `46,3°C` no `TFLM` em carga contínua).

---

## 6. Arquivos Gerados

- [`docs/05_testes_de_desempenho/dados/v12_01_a035_r160_full_int16_P1.csv`](dados/v12_01_a035_r160_full_int16_P1.csv) (`1.200` linhas)
- [`docs/05_testes_de_desempenho/dados/v12_02_a035_r192_full_int16_P1.csv`](dados/v12_02_a035_r192_full_int16_P1.csv) (`1.200` linhas)
- [`docs/05_testes_de_desempenho/v12_silicon_shootout/`](v12_silicon_shootout/)
- [`docs/05_testes_de_desempenho/v12_quant_advanced/`](v12_quant_advanced/)
- [`docs/05_testes_de_desempenho/v12_quant_benchmark/`](v12_quant_benchmark/)
