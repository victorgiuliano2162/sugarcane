#!/usr/bin/env python3
"""
Validação de Paridade Silício (ESP32-S3 N16R8) vs. PC (Python TFLite) para os 6 modelos v11.

Seleciona 60 imagens estratificadas (10 por classe do Teste Hold-Out Cego de D1),
transcodifica para Baseline JPEG (SOF0) em memória, envia cada um dos 6 modelos via
POST /api/upload-model e compara as probabilidades/predições bit-a-bit contra o
interpretador TFLite local no PC.

Gera o relatório:
  docs/05_testes_de_desempenho/08_PARIDADE_SILICIO_PC_VS_ESP32S3_V11.md
"""

import os
import io
import sys
import json
import time
import hashlib
import asyncio
import argparse
import statistics
from datetime import datetime
from collections import defaultdict

import numpy as np
import requests
import websockets
from PIL import Image

SEED = 42
AUTH_TOKEN = "sugarcane"
DEFAULT_HOST = "192.168.1.19"

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D1_ROOT = os.environ.get("SUGARCANE_D1_ROOT", "/home/victor/Documents/datasets/Sugarcane Plant Diseases Dataset/Sugarcane_leafs")
MODELS_DIR = os.environ.get("SUGARCANE_MODELS_DIR", os.path.join(REPO_ROOT, "models", "v11", "todos_os_6_modelos"))
REPORT_PATH = os.environ.get("SUGARCANE_PARITY_REPORT", os.path.join(REPO_ROOT, "docs", "05_testes_de_desempenho", "08_PARIDADE_SILICIO_PC_VS_ESP32S3_V11.md"))

CLASSES_V11 = ["BacterialBlights", "Healthy", "Mosaic", "RedRot", "Rust", "Yellow"]

MODELS_V11 = [
    ("01_a035_r192", "MobileNetV2 α=0.35 @ 192×192", os.path.join(MODELS_DIR, "01_model_mbnet_a035_r192_int8.tflite"), 192),
    ("02_a050_r192", "MobileNetV2 α=0.50 @ 192×192", os.path.join(MODELS_DIR, "02_model_mbnet_a050_r192_int8.tflite"), 192),
    ("03_a075_r192", "MobileNetV2 α=0.75 @ 192×192", os.path.join(MODELS_DIR, "03_model_mbnet_a075_r192_int8.tflite"), 192),
    ("04_a035_r224", "MobileNetV2 α=0.35 @ 224×224", os.path.join(MODELS_DIR, "04_model_mbnet_a035_r224_int8.tflite"), 224),
    ("05_a050_r224", "MobileNetV2 α=0.50 @ 224×224", os.path.join(MODELS_DIR, "05_model_mbnet_a050_r224_int8.tflite"), 224),
    ("06_a075_r224", "MobileNetV2 α=0.75 @ 224×224", os.path.join(MODELS_DIR, "06_model_mbnet_a075_r224_int8.tflite"), 224),
]


def load_tflite_interpreter(model_path):
    """Carrega interpretador TFLite no PC (ai_edge_litert -> tflite_runtime -> tensorflow)."""
    for mod_name in ("ai_edge_litert.interpreter", "tflite_runtime.interpreter"):
        try:
            mod = __import__(mod_name, fromlist=["Interpreter"])
            interp = mod.Interpreter(model_path=model_path)
            interp.allocate_tensors()
            return interp, mod_name
        except ImportError:
            continue
    try:
        import tensorflow as tf
        interp = tf.lite.Interpreter(model_path=model_path)
        interp.allocate_tensors()
        return interp, "tensorflow.lite.Interpreter"
    except ImportError:
        raise RuntimeError(
            "Nenhum runtime TFLite instalado no Python local! Instale com:\n"
            "  pip install ai-edge-litert\n"
            "ou rode dentro de um ambiente com tflite-runtime / tensorflow."
        )


def select_stratified_parity_samples(per_class=10):
    """Seleciona amostras determinísticas limpas de D1 (preferindo finais de lista para evitar treino inicial)."""
    samples = []
    rng = np.random.default_rng(SEED)
    for cls in CLASSES_V11:
        cdir = os.path.join(D1_ROOT, cls)
        files = sorted(f for f in os.listdir(cdir) if f.lower().endswith((".jpg", ".jpeg", ".png")))
        seen_md5 = set()
        unique_files = []
        for f in files:
            p = os.path.join(cdir, f)
            h = hashlib.md5(open(p, "rb").read()).hexdigest()
            if h not in seen_md5:
                seen_md5.add(h)
                unique_files.append((f, p))
        idx = np.arange(len(unique_files))
        rng.shuffle(idx)
        # Usa a fatia final (alinhada ao hold-out determinístico)
        chosen_idx = idx[-per_class:]
        for i in chosen_idx:
            fname, fpath = unique_files[i]
            samples.append({"class_name": cls, "file_name": fname, "full_path": fpath})
    return samples


def encode_baseline_jpeg(path):
    """Converte PNG ou JPEG Progressivo para Baseline JPEG RGB (SOF0) em memória."""
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=95, subsampling=0, progressive=False, optimize=False)
        return buf.getvalue()


def run_pc_inference(interp, jpeg_bytes, target_dim):
    """Decodifica os EXATOS mesmos bytes JPEG enviados ao ESP32-S3 e executa no TFLite do PC."""
    with Image.open(io.BytesIO(jpeg_bytes)) as im:
        rgb = im.convert("RGB")
        # PIL BOX/LANCZOS/BILINEAR: BOX equivale a area para downscaling e BILINEAR para upscaling
        resample = Image.Resampling.BOX if min(rgb.size) >= target_dim else Image.Resampling.BILINEAR
        resized = rgb.resize((target_dim, target_dim), resample=resample)
        arr_u8 = np.asarray(resized, dtype=np.uint8)

    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]
    arr_i8 = (arr_u8.astype(np.int16) - 128).clip(-128, 127).astype(np.int8)
    interp.set_tensor(in_det["index"], np.expand_dims(arr_i8, axis=0))
    interp.invoke()

    out_i8 = interp.get_tensor(out_det["index"])[0].astype(np.float32)
    out_scale, out_zp = out_det["quantization"]
    probs = np.clip((out_i8 - out_zp) * out_scale, 0.0, 1.0)
    s = np.sum(probs)
    if s > 0:
        probs = probs / s
    pred_idx = int(np.argmax(probs))
    return CLASSES_V11[pred_idx], float(probs[pred_idx]), probs


def upload_model_http(host, model_path):
    url = f"http://{host}/api/upload-model"
    with open(model_path, "rb") as fp:
        data = fp.read()
    r = requests.post(
        url,
        data=data,
        headers={"X-Auth-Token": AUTH_TOKEN, "Content-Type": "application/octet-stream"},
        timeout=60,
    )
    r.raise_for_status()
    return r.json()


async def run_parity_suite(host, per_class):
    samples = select_stratified_parity_samples(per_class=per_class)
    print(f"📦 Amostras selecionadas para paridade: {len(samples)} ({per_class}/classe)")
    prepared = []
    for s in samples:
        jbytes = encode_baseline_jpeg(s["full_path"])
        prepared.append({**s, "jpeg_bytes": jbytes})

    ws_url = f"ws://{host}/ws"
    summary_rows = []
    runtime_used = "N/A"

    for tag, titulo, mpath, res in MODELS_V11:
        print("\n" + "=" * 88)
        print(f"🔄 Enviando modelo para ESP32-S3 via POST /api/upload-model: {titulo}")
        up_info = upload_model_http(host, mpath)
        print(
            f"   ✅ Carregado: {up_info['input_w']}x{up_info['input_h']} | "
            f"Arena={up_info['arena_used_bytes']/1024:.0f} KB | "
            f"SRAM Scratch={up_info['sram_scratch_bytes']/1024:.0f} KB | "
            f"Worker SRAM={up_info['worker_scratch_bytes']/1024:.0f} KB (interna={up_info['worker_scratch_in_sram']})"
        )

        interp, runtime_used = load_tflite_interpreter(mpath)

        async with websockets.connect(ws_url, open_timeout=10, ping_interval=None) as ws:
            await ws.send(json.dumps({"cmd": "benchmark_mode", "enabled": True, "auth_token": AUTH_TOKEN}))
            _ = await asyncio.wait_for(ws.recv(), timeout=10)

            matches = 0
            pc_hits = 0
            esp_hits = 0
            maes = []
            inf_times = []
            dec_times = []

            for idx, item in enumerate(prepared, 1):
                pc_lbl, pc_conf, pc_probs = run_pc_inference(interp, item["jpeg_bytes"], res)

                await ws.send(item["jpeg_bytes"])
                resp = None
                while True:
                    raw = await asyncio.wait_for(ws.recv(), timeout=20)
                    cand = json.loads(raw)
                    if cand.get("type") in ("telemetry", "diagnosis"):
                        continue
                    if cand.get("status") == "sucesso" or "resultados" in cand:
                        resp = cand
                        break

                res_map = {r["label"]: float(r["score"]) for r in resp["resultados"]}
                esp_probs = np.array([res_map[c] for c in CLASSES_V11], dtype=np.float32)
                esp_lbl = CLASSES_V11[int(np.argmax(esp_probs))]

                if pc_lbl == esp_lbl:
                    matches += 1
                if pc_lbl == item["class_name"]:
                    pc_hits += 1
                if esp_lbl == item["class_name"]:
                    esp_hits += 1
                maes.append(float(np.mean(np.abs(pc_probs - esp_probs))))
                inf_times.append(int(resp.get("inferencia_ms", 0)))
                dec_times.append(int(resp.get("decode_ms", 0)))

                if idx % 15 == 0 or idx == len(prepared):
                    print(f"   [{idx:02d}/{len(prepared)}] Match PC↔ESP32: {matches}/{idx} ({matches/idx*100:.1f}%) | Inf={inf_times[-1]}ms")

            await ws.send(json.dumps({"cmd": "benchmark_mode", "enabled": False, "auth_token": AUTH_TOKEN}))

        n = len(prepared)
        summary_rows.append({
            "tag": tag,
            "titulo": titulo,
            "res": res,
            "n": n,
            "match_pct": (matches / n) * 100.0,
            "matches": matches,
            "pc_acc": (pc_hits / n) * 100.0,
            "esp_acc": (esp_hits / n) * 100.0,
            "mae_prob": statistics.mean(maes),
            "max_mae": max(maes),
            "inf_ms": statistics.mean(inf_times),
            "dec_ms": statistics.mean(dec_times),
            "arena_kb": up_info["arena_used_bytes"] / 1024.0,
            "worker_sram": up_info["worker_scratch_in_sram"],
        })

    # Gera relatório .md
    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    lines = [
        "# Relatório de Paridade Silício (ESP32-S3 N16R8) vs. PC (Python TFLite) — Modelos `v11`",
        "",
        f"**Data:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ",
        f"**Host ESP32-S3:** `{host}` | **Runtime PC:** `{runtime_used}`  ",
        f"**Amostra:** `{len(prepared)}` imagens estratificadas de `D1` (`{per_class}`/classe), transcodificadas para Baseline JPEG (`SOF0`) antes do envio.  ",
        "",
        "---",
        "",
        "| Modelo `v11` | Res. | Match Top-1 (PC ↔ ESP32) | Acc PC (%) | Acc ESP32 (%) | MAE Prob. Médio | MAE Máx. | Inf. Média | Dec. Média | Arena Real | Worker SRAM Interna? |",
        "| :--- | :-: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in summary_rows:
        lines.append(
            f"| **{r['titulo']}** | `{r['res']}×{r['res']}` | **{r['match_pct']:.2f}%** ({r['matches']}/{r['n']}) | "
            f"{r['pc_acc']:.2f}% | {r['esp_acc']:.2f}% | `{r['mae_prob']:.4f}` | `{r['max_mae']:.4f}` | "
            f"`{r['inf_ms']:.1f} ms` | `{r['dec_ms']:.1f} ms` | `{r['arena_kb']:.0f} KB` | `{'Sim' if r['worker_sram'] else 'PSRAM'}` |"
        )
    with open(REPORT_PATH, "w", encoding="utf-8") as fp:
        fp.write("\n".join(lines) + "\n")
    print(f"\n✅ Relatório de paridade salvo em: {REPORT_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Paridade Silício ESP32-S3 vs PC para os 6 modelos v11")
    parser.add_argument("--host", default=DEFAULT_HOST, help="IP ou hostname do ESP32-S3")
    parser.add_argument("--per-class", type=int, default=10, help="Amostras por classe (padrão: 10 -> 60 total)")
    args = parser.parse_args()
    asyncio.run(run_parity_suite(args.host, args.per_class))
