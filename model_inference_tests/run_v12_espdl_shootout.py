#!/usr/bin/env python3
"""
Shootout em Silício Real (ESP32-S3) — Modelos v12 ESP-DL (Mixed_INT16 vs Full_INT16).

Faz hot-swap via POST /api/upload-model (X-Auth-Token: sugarcane), executa
aquecimento (3 frames) + 60 imagens estratificadas do split `test`
(split_manifest_v12.json, zero vazamento) e registra:
  - inferencia_ms (média ± std)
  - decode_ms (média)
  - ciclo_ms / FPS on-chip
  - Top-1 (%) / F1-Macro (%)
  - SRAM livre / SRAM mínima / PSRAM livre / Temp
"""

import argparse
import asyncio
import csv
import json
import os
import statistics
import sys
import time
from datetime import datetime

import numpy as np
import requests
import websockets

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "model_inference_tests"))
import run_evaluation_v11_multi_dataset as v11

CLASSES_V11 = ["BacterialBlights", "Healthy", "Mosaic", "RedRot", "Rust", "Yellow"]
D1_ROOT = "/home/victor/Documents/datasets/Sugarcane Plant Diseases Dataset/Sugarcane_leafs"
MANIFEST_PATH = os.path.join(REPO_ROOT, "models/v12/v12_sugarcane_espdl_pytorch/split_manifest_v12.json")
ADV_DIR = os.path.join(REPO_ROOT, "docs/05_testes_de_desempenho/v12_quant_advanced/espdl_models")

CANDIDATES = [
    ("01_a035_r160_Mixed16_Top12", os.path.join(ADV_DIR, "01_a035_r160/01_a035_r160_Mixed_INT16_Top12_KL.espdl")),
    ("01_a035_r160_Full_INT16",    os.path.join(ADV_DIR, "01_a035_r160/01_a035_r160_Full_INT16.espdl")),
    ("02_a035_r192_Mixed16_SNR01", os.path.join(ADV_DIR, "02_a035_r192/02_a035_r192_Mixed_INT16_SNR_gt_0_1.espdl")),
    ("02_a035_r192_Full_INT16",    os.path.join(ADV_DIR, "02_a035_r192/02_a035_r192_Full_INT16.espdl")),
    ("03_a050_r192_Mixed16_Top4",  os.path.join(ADV_DIR, "03_a050_r192/03_a050_r192_Mixed_INT16_Top4_KL.espdl")),
    ("03_a050_r192_Full_INT16",    os.path.join(ADV_DIR, "03_a050_r192/03_a050_r192_Full_INT16.espdl")),
    ("04_a035_r224_Mixed16_DW",    os.path.join(ADV_DIR, "04_a035_r224/04_a035_r224_Mixed_INT16_Depthwise.espdl")),
    ("04_a035_r224_Full_INT16",    os.path.join(ADV_DIR, "04_a035_r224/04_a035_r224_Full_INT16.espdl")),
]


def sample_test_images(per_class: int, seed: int = 123):
    manifest = json.load(open(MANIFEST_PATH, encoding="utf-8"))
    by_cls = {c: [] for c in CLASSES_V11}
    for e in manifest["test"]:
        if e["cls"] in by_cls:
            by_cls[e["cls"]].append(e["fname"])
    rng = np.random.default_rng(seed)
    items = []
    for cls in CLASSES_V11:
        fnames = sorted(by_cls[cls])
        idx = np.arange(len(fnames))
        rng.shuffle(idx)
        for i in idx[:per_class]:
            fn = fnames[int(i)]
            items.append((cls, fn, os.path.join(D1_ROOT, cls, fn)))
    return items


def upload_model(host: str, path: str):
    t0 = time.time()
    with open(path, "rb") as fp:
        r = requests.post(
            f"http://{host}/api/upload-model",
            headers={"X-Auth-Token": v11.AUTH_TOKEN, "Content-Type": "application/octet-stream"},
            data=fp,
            timeout=120,
        )
    if r.status_code != 200:
        raise RuntimeError(f"Upload HTTP {r.status_code}: {r.text[:200]}")
    dt = time.time() - t0
    time.sleep(0.5)
    st = requests.get(f"http://{host}/api/status", timeout=10).json()
    return dt, st


async def eval_on_board(host: str, items, warmup: int = 3):
    uri = f"ws://{host}/ws"
    infs, decs, tots, temps = [], [], [], []
    y_true, y_pred = [], []
    async with websockets.connect(uri, max_size=4 * 1024 * 1024, ping_timeout=60) as ws:
        await ws.send(json.dumps({"cmd": "benchmark_mode", "enabled": True, "auth_token": v11.AUTH_TOKEN}, separators=(",", ":")))
        await asyncio.sleep(0.2)

        async def send_one(full_path):
            jb = v11.prepare_baseline_jpeg(full_path)
            await ws.send(jb)
            while True:
                cand = json.loads(await asyncio.wait_for(ws.recv(), timeout=30))
                if cand.get("type") in ("telemetry", "diagnosis"):
                    continue
                if cand.get("status") == "sucesso" or "resultados" in cand:
                    return cand
                if cand.get("status") == "erro":
                    raise RuntimeError(f"Board error: {cand}")

        for i in range(min(warmup, len(items))):
            await send_one(items[i][2])

        for cls, fn, fp in items:
            resp = await send_one(fp)
            res_list = resp["resultados"]
            top = max(res_list, key=lambda x: float(x["score"]))
            pred = top["label"]
            d_ms = float(resp.get("decode_ms", 0))
            i_ms = float(resp.get("inferencia_ms", 0))
            infs.append(i_ms)
            decs.append(d_ms)
            tots.append(i_ms + d_ms)
            temps.append(float(resp.get("temperatura_c", 0.0)))
            y_true.append(cls)
            y_pred.append(pred)

        await ws.send(json.dumps({"cmd": "benchmark_mode", "enabled": False, "auth_token": v11.AUTH_TOKEN}, separators=(",", ":")))

    st_end = requests.get(f"http://{host}/api/status", timeout=10).json()
    acc = 100.0 * sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp) / len(y_true)
    f1s = []
    for c in CLASSES_V11:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp == c)
        fp_ = sum(1 for yt, yp in zip(y_true, y_pred) if yt != c and yp == c)
        fn_ = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp != c)
        p = tp / (tp + fp_) if (tp + fp_) > 0 else 0.0
        r = tp / (tp + fn_) if (tp + fn_) > 0 else 0.0
        f1s.append((2 * p * r / (p + r)) if (p + r) > 0 else 0.0)
    inf_mean = statistics.mean(infs)
    inf_std = statistics.stdev(infs) if len(infs) > 1 else 0.0
    dec_mean = statistics.mean(decs)
    tot_mean = statistics.mean(tots)
    return {
        "n": len(items),
        "top1_pct": round(acc, 2),
        "f1_macro_pct": round(float(np.mean(f1s)) * 100.0, 2),
        "inf_mean_ms": round(inf_mean, 2),
        "inf_std_ms": round(inf_std, 2),
        "dec_mean_ms": round(dec_mean, 2),
        "cycle_mean_ms": round(tot_mean, 2),
        "fps": round(1000.0 / tot_mean, 2) if tot_mean > 0 else 0.0,
        "temp_mean_c": round(statistics.mean(temps), 1),
        "sram_free_kb": round(st_end.get("sram_free", 0) / 1024.0, 1),
        "sram_min_kb": round(st_end.get("sram_min_free", 0) / 1024.0, 1),
        "psram_free_mb": round(st_end.get("psram_free", 0) / (1024.0 * 1024.0), 2),
        "input_res": f"{st_end.get('input_w')}x{st_end.get('input_h')}",
        "model_kb": round(st_end.get("model_bytes", 0) / 1024.0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="192.168.1.166")
    ap.add_argument("--per-class", type=int, default=10)
    ap.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "docs/05_testes_de_desempenho/v12_silicon_shootout"))
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    items = sample_test_images(args.per_class, seed=123)
    print(f"[SHOOTOUT] Host={args.host} | {len(items)} imgs estratificadas (split test estrito) | {len(CANDIDATES)} modelos")

    rows = []
    for label, path in CANDIDATES:
        print(f"\n--- [{label}] ({os.path.getsize(path)/1024:.1f} KB) ---")
        try:
            up_s, st = upload_model(args.host, path)
            print(f"  Upload OK em {up_s:.1f}s | {st.get('input_w')}x{st.get('input_h')} | SRAM_min={st.get('sram_min_free')} B | PSRAM={st.get('psram_free')} B")
            res = asyncio.run(eval_on_board(args.host, items))
            rec = {"label": label, "status": "ok", "artifact": path, **res}
            print(
                f"  Inf={res['inf_mean_ms']:.2f}±{res['inf_std_ms']:.2f} ms | Dec={res['dec_mean_ms']:.1f} ms | "
                f"Ciclo={res['cycle_mean_ms']:.1f} ms ({res['fps']:.2f} FPS) | Top-1={res['top1_pct']:.2f}% | "
                f"F1={res['f1_macro_pct']:.2f}% | SRAM_min={res['sram_min_kb']:.1f} KB | Temp={res['temp_mean_c']:.1f}°C"
            )
            rows.append(rec)
        except Exception as exc:
            print(f"  [ERRO] {label}: {exc}")
            rows.append({"label": label, "status": f"error: {str(exc)[:120]}", "artifact": path})

    csv_path = os.path.join(args.out_dir, "shootout_results.csv")
    keys = [
        "label", "status", "input_res", "model_kb", "n", "top1_pct", "f1_macro_pct",
        "inf_mean_ms", "inf_std_ms", "dec_mean_ms", "cycle_mean_ms", "fps",
        "temp_mean_c", "sram_free_kb", "sram_min_kb", "psram_free_mb", "artifact",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    json_path = os.path.join(args.out_dir, "shootout_results.json")
    with open(json_path, "w", encoding="utf-8") as fp:
        json.dump({"timestamp": datetime.now().isoformat(), "host": args.host, "results": rows}, fp, indent=2)

    lines = [
        "# Shootout em Silício Real (`ESP32-S3`) — Modelos `v12 ESP-DL`",
        "",
        f"**Data:** `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}` | **Host:** `{args.host}` | **Avaliação:** `{len(items)}` imgs estratificadas do split `test` (`split_manifest_v12.json`).",
        "",
        "| Modelo | Res. | KB | Top-1 (%) | F1 (%) | Inf. (ms) | Dec. (ms) | Ciclo (ms) | FPS | SRAM min (KB) | PSRAM (MB) | Temp (°C) |",
        "| :--- | :-: | :-: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        if r.get("status") == "ok":
            lines.append(
                f"| `{r['label']}` | `{r['input_res']}` | `{r['model_kb']:.1f}` | **`{r['top1_pct']:.2f}%`** | "
                f"`{r['f1_macro_pct']:.2f}%` | **`{r['inf_mean_ms']:.2f} ± {r['inf_std_ms']:.2f}`** | "
                f"`{r['dec_mean_ms']:.1f}` | `{r['cycle_mean_ms']:.1f}` | **`{r['fps']:.2f}`** | "
                f"`{r['sram_min_kb']:.1f}` | `{r['psram_free_mb']:.2f}` | `{r['temp_mean_c']:.1f}` |"
            )
        else:
            lines.append(f"| `{r['label']}` | — | — | ERRO | — | — | — | — | — | — | — | `{r['status']}` |")
    md_path = os.path.join(args.out_dir, "RELATORIO_SHOOTOUT_V12_SILICIO.md")
    with open(md_path, "w", encoding="utf-8") as fp:
        fp.write("\n".join(lines) + "\n")
    print(f"\n[OK] Relatório salvo em: {md_path}")


if __name__ == "__main__":
    main()
