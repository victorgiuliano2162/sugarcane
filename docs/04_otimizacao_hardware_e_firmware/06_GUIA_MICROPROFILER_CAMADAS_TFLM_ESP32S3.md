# Guia de Perfilamento Camada-a-Camada (`MicroProfiler` TFLite Micro no ESP32-S3)

**Data de Referência:** `2026-12-22`  
**Modelo Perfilado:** `01_model_mbnet_a035_r192_int8.tflite` (`MobileNetV2 α=0.35 @ 192×192`, 6 classes `v11`)  
**Firmware de Medição:** Configuração **`M1.3`** (`CPU 240 MHz`, `Octal PSRAM 80 MHz DDR`, `DCACHE 64 KB / LINE 64 B`, `ASSERTIONS_DISABLE`, núcleos fixados: `inference_task` Core 1 + `esp_nn_worker` Core 0)  
**Código Relacionado:** [`src/tflite_classifier.cpp`](../../src/tflite_classifier.cpp) · [`05_PLANO_ACELERACAO_INFERENCIA_V11_ESP32S3.md`](05_PLANO_ACELERACAO_INFERENCIA_V11_ESP32S3.md)

---

## 1. Ferramentas Utilizadas

A análise combinou **duas ferramentas complementares** — uma no silício (tempo real por operador) e outra no PC (geometria/shapes de cada camada):

| Etapa | Ferramenta / API | Onde roda | Papel |
| :--- | :--- | :---: | :--- |
| **Medição de tempo por operador** | **`tflite::MicroProfilerInterface`** (`tensorflow/lite/micro/micro_profiler_interface.h`) + classe `SugarcaneOpProfiler` em [`src/tflite_classifier.cpp`](../../src/tflite_classifier.cpp) | **ESP32-S3 físico** | Intercepta `BeginEvent(tag)` / `EndEvent(handle)` de cada um dos 65 operadores dentro de `interpreter->Invoke()`, registrando o tempo exato em microssegundos (`µs`). |
| **Relógio de alta resolução** | **`esp_timer_get_time()`** (ESP-IDF) | **ESP32-S3 físico** | Contador monotônico de 64 bits com resolução de `1 µs`, baixo overhead e imune a *wrap-around* de 32 bits. |
| **Ativação isolada sem overhead em produção** | Flag condicional **`#ifdef ENABLE_TFLM_PROFILER`** via `PLATFORMIO_BUILD_FLAGS` | Build PlatformIO | Mantém o binário de produção 100% limpo; o profiler só é compilado durante rodadas de diagnóstico. |
| **Extração dos *shapes* e filtros** | **`ai_edge_litert.interpreter.Interpreter`** (`_get_ops_details()` e `get_tensor_details()`) | **PC local (`.venv`)** | Lê o arquivo `.tflite` FlatBuffer e extrai, para cada índice `OP[i]`, as dimensões de entrada, peso/filtro e saída. |
| **Disparo e captura** | **`websockets` + `Pillow` (Python `.venv`)** + **`pyserial` (`python3` sistema)** | **PC ↔ ESP32-S3** | Envia 2 imagens JPEG Baseline via `ws://<IP>/ws` (a 1ª aquece caches; a 2ª é analisada) e lê o dump serial `/dev/ttyUSB0`. |

> **Nota sobre fidelidade:** o `MicroProfiler` mede cada operador no **hardware real**, incluindo *cache misses*, *wait states* da Octal PSRAM e paralelismo Fork-Join `esp-nn`. Por isso a soma interna (`369,80 ms`) bate com extrema precisão com a inferência média sem profiler (`371,57 ms` — diferença de `< 1,8 ms` atribuível ao envio/serial/variação entre frames).

---

## 2. Como Reproduzir o Perfilamento Passo a Passo

### Passo 1 — Compilar e gravar com `ENABLE_TFLM_PROFILER=1`
A instrumentação já está pronta e protegida por `#ifdef ENABLE_TFLM_PROFILER` em [`src/tflite_classifier.cpp`](../../src/tflite_classifier.cpp):

```bash
PLATFORMIO_BUILD_FLAGS="-D ENABLE_TFLM_PROFILER=1" \
  pio run -e esp32-s3-devkitm-1 -t upload --upload-port /dev/ttyUSB0
```

O `SugarcaneOpProfiler` imprime automaticamente os logs das **3 primeiras inferências** após o boot no formato:

```text
I (...) TFLITE_CLASSIFIER: === TFLM MICROPROFILER (65 ops, soma=369.80 ms) ===
I (...) TFLITE_CLASSIFIER: OP[00] CONV_2D              :   64762 us (17.51%)
...
I (...) TFLITE_CLASSIFIER: === FIM TFLM MICROPROFILER ===
```

### Passo 2 — Capturar a serial e disparar 2 inferências via WebSocket
Em um terminal, inicie a captura serial passiva (`dtr=False`, `rts=False` para não resetar a placa):

```bash
python3 -c "
import serial, time
s = serial.Serial()
s.port, s.baudrate, s.dtr, s.rts, s.timeout = '/dev/ttyUSB0', 115200, False, False, 0.2
s.open()
t0 = time.time()
with open('microprofiler_raw.log', 'w') as f:
    while time.time() - t0 < 12:
        d = s.read(8192)
        if d:
            f.write(d.decode('utf-8', errors='replace'))
            f.flush()
s.close()
" &
```

Logo em seguida, envie 2 imagens Baseline JPEG de `D1` para `ws://<IP>/ws` (substitua `192.168.1.159` pelo IP atual da placa):

```bash
.venv/bin/python -c "
import asyncio, io, json, os, time, websockets
from PIL import Image
HOST = '192.168.1.159'
D1 = '/home/victor/Documents/datasets/Sugarcane Plant Diseases Dataset/Sugarcane_leafs/Healthy'
img_path = os.path.join(D1, sorted(os.listdir(D1))[0])
buf = io.BytesIO()
Image.open(img_path).convert('RGB').save(buf, format='JPEG', quality=95, progressive=False)
jb = buf.getvalue()
async def go():
    async with websockets.connect(f'ws://{HOST}/ws', max_size=None) as ws:
        for _ in range(2):
            await ws.send(jb)
            while True:
                m = json.loads(await asyncio.wait_for(ws.recv(), timeout=20))
                if m.get('status') == 'sucesso' or 'resultados' in m:
                    break
            await asyncio.sleep(0.8)
asyncio.run(go())
"
wait
```

### Passo 3 — Cruzar os tempos da serial com os *shapes* do `.tflite`
O script abaixo lê o último dump de `microprofiler_raw.log` (execução aquecida), agrega por tipo de operador e cruza cada `OP[i]` com os *shapes* reais via `ai_edge_litert`:

```bash
.venv/bin/python - <<'EOF'
import re
from collections import defaultdict
from ai_edge_litert.interpreter import Interpreter

MODEL = 'models/v11/todos_os_6_modelos/01_model_mbnet_a035_r192_int8.tflite'
LOG = 'microprofiler_raw.log'

interp = Interpreter(model_path=MODEL)
interp.allocate_tensors()
ops_det = interp._get_ops_details()
td = {t['index']: t for t in interp.get_tensor_details()}

last = open(LOG).read().split('=== TFLM MICROPROFILER')[-1].split('=== FIM')[0]
times = {}
agg = defaultdict(lambda: [0, 0])
for line in last.splitlines():
    m = re.search(r'OP\[(\d+)\]\s+(\S+)\s*:\s*(\d+)\s*us', line)
    if m:
        idx, tag, us = int(m.group(1)), m.group(2), int(m.group(3))
        times[idx] = (tag, us)
        agg[tag][0] += 1
        agg[tag][1] += us

tot_us = sum(u for _, u in times.values())
print(f'Total: {len(times)} ops | {tot_us/1000:.2f} ms\n')
print('--- AGREGADO POR TIPO ---')
for tag, (cnt, us) in sorted(agg.items(), key=lambda x: -x[1][1]):
    print(f'{tag:20s} | count={cnt:2d} | {us/1000:7.2f} ms | {100*us/tot_us:5.2f}%')

def fmt(s):
    return '×'.join(str(x) for x in (s[1:] if len(s) >= 2 and s[0] == 1 else s))

print('\n--- TOP-10 MAIS LENTOS ---')
for i, (tag, us) in sorted(times.items(), key=lambda x: -x[1][1])[:10]:
    op = ops_det[i]
    in_s = fmt(td[op['inputs'][0]]['shape'].tolist())
    out_s = fmt(td[op['outputs'][0]]['shape'].tolist())
    print(f'OP[{i:02d}] {tag:18s} {in_s:14s} -> {out_s:14s} | {us/1000:6.2f} ms ({100*us/tot_us:5.2f}%)')
EOF
```

### Passo 4 — Voltar ao firmware de produção limpo
**Obrigatório após concluir a coleta**, para remover o profiler do binário embarcado:

```bash
pio run -e esp32-s3-devkitm-1 -t upload --upload-port /dev/ttyUSB0
```

> **Atenção:** o `SugarcaneOpProfiler` suporta até `128` operadores (`kMaxEvents = 128`). Para arquiteturas maiores, basta aumentar essa constante.

---

## 3. Resultados Consolidados (`MobileNetV2 α=0.35 @ 192×192`, `M1.3`)

### 3.1. Agregado por Tipo de Operador

| Tipo de Operador | Quantidade | Tempo Total | `%` da Rede |
| :--- | :-: | :---: | :---: |
| **`CONV_2D`** | `35` | **`267,45 ms`** | **`72,32%`** |
| **`DEPTHWISE_CONV_2D`** | `17` | **`91,36 ms`** | **`24,70%`** |
| `ADD` | `10` | `8,26 ms` | `2,23%` |
| `MEAN` | `1` | `2,19 ms` | `0,59%` |
| `SOFTMAX` | `1` | `0,39 ms` | `0,10%` |
| `FULLY_CONNECTED` | `1` | `0,16 ms` | `0,04%` |
| **Total** | **`65`** | **`369,80 ms`** | **`100,00%`** |

### 3.2. Principais Descobertas Arquiteturais

1. **O gargalo está no início da rede (alta resolução espacial), não no final:**
   - **`OP[00]` (`CONV_2D 3×3`, `192×192×3 → 96×96×16`):** **`64,76 ms` (`17,51%`)**. Apesar de ter poucos pesos (`432`), executa em `9.216` posições espaciais, escreve `147 KB` de saída e possui `in_ch = 3` (subótimo para o alinhamento SIMD 16-wide do `esp-nn`).
   - **`OP[03]` (`CONV_2D 1×1`, `96×96×8 → 96×96×48`):** **`62,76 ms` (`16,97%`)**. Escreve **`442 KB`** (`96×96×48`) de ativações na Octal PSRAM — maior tráfego de escrita do modelo.
   - Os **5 primeiros operadores (`OP[00..04]`)** juntos somam **`175,13 ms` (`47,36%`)** da inferência inteira.
   - Os **11 primeiros operadores (`OP[00..10]`, resoluções `192`/`96`/`48`)** somam **`234,35 ms` (`63,37%`)**.
2. **A projeção final `1280` canais não é gargalo de latência:**
   - **`OP[61]` (`6×6×112 → 6×6×1280`):** **`10,18 ms` (`2,75%`)**. Cortá-la para `256` ou `320` canais economiza apenas `~7–8 ms` em tempo (seu efeito principal é reduzir ~143 KB de pesos em Flash, o que não é restrição com `10 MB` de LittleFS e `3,35 MB` de PSRAM livre).
3. **Implicação direta para a `v12` e para o `ESP-DL`:**
   - Em modelo (`v12`): reduzir a resolução de entrada (`192×192 → 160×160`, **`-30,6%`** de área) e/ou aliviar o stem e a expansão `OP[03]` tem impacto muito maior que encurtar a cabeça final.
   - Em runtime (`ESP-DL`): fundir/otimizar o stem e as camadas `96×96` / `48×48` via PIE 128-bit tende a trazer os maiores ganhos (ver [`07_COMPARATIVO_TFLITE_MICRO_VS_ESP_DL.md`](07_COMPARATIVO_TFLITE_MICRO_VS_ESP_DL.md)).

---

## 4. Tabela Completa dos 65 Operadores (`OP[00]`–`OP[64]`)

| Op | Tipo | Entrada (`H×W×C`) | Filtro / Peso | Saída (`H×W×C`) | Tempo | `%` da Rede |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: |
| `OP[00]` | `CONV_2D` | `192×192×3` | `16×3×3×3` | `96×96×16` | `64.76 ms` | `17.51%` |
| `OP[01]` | `DEPTHWISE_CONV_2D` | `96×96×16` | `3×3×16` | `96×96×16` | `18.35 ms` | `4.96%` |
| `OP[02]` | `CONV_2D` | `96×96×16` | `8×1×1×16` | `96×96×8` | `12.50 ms` | `3.38%` |
| `OP[03]` | `CONV_2D` | `96×96×8` | `48×1×1×8` | `96×96×48` | `62.76 ms` | `16.97%` |
| `OP[04]` | `DEPTHWISE_CONV_2D` | `96×96×48` | `3×3×48` | `48×48×48` | `16.76 ms` | `4.53%` |
| `OP[05]` | `CONV_2D` | `48×48×48` | `8×1×1×48` | `48×48×8` | `4.72 ms` | `1.28%` |
| `OP[06]` | `CONV_2D` | `48×48×8` | `48×1×1×8` | `48×48×48` | `15.53 ms` | `4.20%` |
| `OP[07]` | `DEPTHWISE_CONV_2D` | `48×48×48` | `3×3×48` | `48×48×48` | `13.95 ms` | `3.77%` |
| `OP[08]` | `CONV_2D` | `48×48×48` | `8×1×1×48` | `48×48×8` | `4.79 ms` | `1.30%` |
| `OP[09]` | `ADD` | `48×48×8` | `—` | `48×48×8` | `2.21 ms` | `0.60%` |
| `OP[10]` | `CONV_2D` | `48×48×8` | `48×1×1×8` | `48×48×48` | `15.54 ms` | `4.20%` |
| `OP[11]` | `DEPTHWISE_CONV_2D` | `48×48×48` | `3×3×48` | `24×24×48` | `4.64 ms` | `1.26%` |
| `OP[12]` | `CONV_2D` | `24×24×48` | `16×1×1×48` | `24×24×16` | `1.79 ms` | `0.48%` |
| `OP[13]` | `CONV_2D` | `24×24×16` | `96×1×1×16` | `24×24×96` | `7.96 ms` | `2.15%` |
| `OP[14]` | `DEPTHWISE_CONV_2D` | `24×24×96` | `3×3×96` | `24×24×96` | `6.66 ms` | `1.80%` |
| `OP[15]` | `CONV_2D` | `24×24×96` | `16×1×1×96` | `24×24×16` | `2.41 ms` | `0.65%` |
| `OP[16]` | `ADD` | `24×24×16` | `—` | `24×24×16` | `1.07 ms` | `0.29%` |
| `OP[17]` | `CONV_2D` | `24×24×16` | `96×1×1×16` | `24×24×96` | `7.87 ms` | `2.13%` |
| `OP[18]` | `DEPTHWISE_CONV_2D` | `24×24×96` | `3×3×96` | `24×24×96` | `6.64 ms` | `1.80%` |
| `OP[19]` | `CONV_2D` | `24×24×96` | `16×1×1×96` | `24×24×16` | `2.43 ms` | `0.66%` |
| `OP[20]` | `ADD` | `24×24×16` | `—` | `24×24×16` | `1.09 ms` | `0.29%` |
| `OP[21]` | `CONV_2D` | `24×24×16` | `96×1×1×16` | `24×24×96` | `7.82 ms` | `2.11%` |
| `OP[22]` | `DEPTHWISE_CONV_2D` | `24×24×96` | `3×3×96` | `12×12×96` | `1.91 ms` | `0.52%` |
| `OP[23]` | `CONV_2D` | `12×12×96` | `24×1×1×96` | `12×12×24` | `0.83 ms` | `0.22%` |
| `OP[24]` | `CONV_2D` | `12×12×24` | `144×1×1×24` | `12×12×144` | `3.19 ms` | `0.86%` |
| `OP[25]` | `DEPTHWISE_CONV_2D` | `12×12×144` | `3×3×144` | `12×12×144` | `2.51 ms` | `0.68%` |
| `OP[26]` | `CONV_2D` | `12×12×144` | `24×1×1×144` | `12×12×24` | `0.99 ms` | `0.27%` |
| `OP[27]` | `ADD` | `12×12×24` | `—` | `12×12×24` | `0.56 ms` | `0.15%` |
| `OP[28]` | `CONV_2D` | `12×12×24` | `144×1×1×24` | `12×12×144` | `3.00 ms` | `0.81%` |
| `OP[29]` | `DEPTHWISE_CONV_2D` | `12×12×144` | `3×3×144` | `12×12×144` | `2.48 ms` | `0.67%` |
| `OP[30]` | `CONV_2D` | `12×12×144` | `24×1×1×144` | `12×12×24` | `0.96 ms` | `0.26%` |
| `OP[31]` | `ADD` | `12×12×24` | `—` | `12×12×24` | `0.56 ms` | `0.15%` |
| `OP[32]` | `CONV_2D` | `12×12×24` | `144×1×1×24` | `12×12×144` | `3.10 ms` | `0.84%` |
| `OP[33]` | `DEPTHWISE_CONV_2D` | `12×12×144` | `3×3×144` | `12×12×144` | `2.50 ms` | `0.68%` |
| `OP[34]` | `CONV_2D` | `12×12×144` | `24×1×1×144` | `12×12×24` | `0.99 ms` | `0.27%` |
| `OP[35]` | `ADD` | `12×12×24` | `—` | `12×12×24` | `0.56 ms` | `0.15%` |
| `OP[36]` | `CONV_2D` | `12×12×24` | `144×1×1×24` | `12×12×144` | `3.06 ms` | `0.83%` |
| `OP[37]` | `DEPTHWISE_CONV_2D` | `12×12×144` | `3×3×144` | `12×12×144` | `2.51 ms` | `0.68%` |
| `OP[38]` | `CONV_2D` | `12×12×144` | `32×1×1×144` | `12×12×32` | `1.33 ms` | `0.36%` |
| `OP[39]` | `CONV_2D` | `12×12×32` | `192×1×1×32` | `12×12×192` | `4.51 ms` | `1.22%` |
| `OP[40]` | `DEPTHWISE_CONV_2D` | `12×12×192` | `3×3×192` | `12×12×192` | `3.37 ms` | `0.91%` |
| `OP[41]` | `CONV_2D` | `12×12×192` | `32×1×1×192` | `12×12×32` | `1.58 ms` | `0.43%` |
| `OP[42]` | `ADD` | `12×12×32` | `—` | `12×12×32` | `0.76 ms` | `0.20%` |
| `OP[43]` | `CONV_2D` | `12×12×32` | `192×1×1×32` | `12×12×192` | `4.57 ms` | `1.23%` |
| `OP[44]` | `DEPTHWISE_CONV_2D` | `12×12×192` | `3×3×192` | `12×12×192` | `3.37 ms` | `0.91%` |
| `OP[45]` | `CONV_2D` | `12×12×192` | `32×1×1×192` | `12×12×32` | `1.56 ms` | `0.42%` |
| `OP[46]` | `ADD` | `12×12×32` | `—` | `12×12×32` | `0.77 ms` | `0.21%` |
| `OP[47]` | `CONV_2D` | `12×12×32` | `192×1×1×32` | `12×12×192` | `4.29 ms` | `1.16%` |
| `OP[48]` | `DEPTHWISE_CONV_2D` | `12×12×192` | `3×3×192` | `6×6×192` | `0.99 ms` | `0.27%` |
| `OP[49]` | `CONV_2D` | `6×6×192` | `56×1×1×192` | `6×6×56` | `0.85 ms` | `0.23%` |
| `OP[50]` | `CONV_2D` | `6×6×56` | `336×1×1×56` | `6×6×336` | `2.55 ms` | `0.69%` |
| `OP[51]` | `DEPTHWISE_CONV_2D` | `6×6×336` | `3×3×336` | `6×6×336` | `1.56 ms` | `0.42%` |
| `OP[52]` | `CONV_2D` | `6×6×336` | `56×1×1×336` | `6×6×56` | `1.19 ms` | `0.32%` |
| `OP[53]` | `ADD` | `6×6×56` | `—` | `6×6×56` | `0.35 ms` | `0.09%` |
| `OP[54]` | `CONV_2D` | `6×6×56` | `336×1×1×56` | `6×6×336` | `2.54 ms` | `0.69%` |
| `OP[55]` | `DEPTHWISE_CONV_2D` | `6×6×336` | `3×3×336` | `6×6×336` | `1.60 ms` | `0.43%` |
| `OP[56]` | `CONV_2D` | `6×6×336` | `56×1×1×336` | `6×6×56` | `1.18 ms` | `0.32%` |
| `OP[57]` | `ADD` | `6×6×56` | `—` | `6×6×56` | `0.34 ms` | `0.09%` |
| `OP[58]` | `CONV_2D` | `6×6×56` | `336×1×1×56` | `6×6×336` | `2.54 ms` | `0.69%` |
| `OP[59]` | `DEPTHWISE_CONV_2D` | `6×6×336` | `3×3×336` | `6×6×336` | `1.57 ms` | `0.42%` |
| `OP[60]` | `CONV_2D` | `6×6×336` | `112×1×1×336` | `6×6×112` | `1.58 ms` | `0.43%` |
| `OP[61]` | `CONV_2D` | `6×6×112` | `1280×1×1×112` | `6×6×1280` | `10.18 ms` | `2.75%` |
| `OP[62]` | `MEAN` | `6×6×1280` | `—` | `1280` | `2.19 ms` | `0.59%` |
| `OP[63]` | `FULLY_CONNECTED` | `1280` | `6×1280` | `6` | `0.16 ms` | `0.04%` |
| `OP[64]` | `SOFTMAX` | `6` | `—` | `6` | `0.39 ms` | `0.10%` |
