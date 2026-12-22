#!/usr/bin/env python3
"""
Orquestrador da Bateria Multi-Dataset em Hardware Real (ESP32-S3 N16R8) — 6 Modelos v11.

Executa automaticamente para todos os 6 modelos v11 (enviados 1 por vez via POST /api/upload-model):
  - D1 (Sugarcane Plant Diseases Dataset): Teste Hold-Out Cego determinístico (SEED=42)
  - D2-B1 (Primary 11cls): 4 classes equivalentes Cross-Domain (Healthy, Rust, Mosaic, Yellow)
  - D2-B2 (Primary 11cls): 4 classes similares sintomatológicas (afinidade + entropia)
  - D2-B3 (Primary 11cls): 3 classes True OOD (Sett Rot, smut, Dried Leaves -> AUROC OOD)
  - D3 (sugar-cane/archive): 5 classes idênticas sem recorte (invariância de enquadramento)

Inclui transcodificação em memória de PNG e JPEG Progressivo -> Baseline JPEG (SOF0),
benchmark_mode (sem desgaste no LittleFS), --resume em CSV e relatórios individuais + consolidado.
"""

import os
import io
import re
import csv
import json
import time
import math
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
D2_ROOT = os.environ.get("SUGARCANE_D2_ROOT", "/home/victor/Documents/datasets/Sugarcane leaf image dataset-20261106T004142Z-1-001/Sugarcane leaf image dataset")
D3_ROOT = os.environ.get("SUGARCANE_D3_ROOT", "/home/victor/Documents/sugar-cane/archive")

MODELS_DIR = os.environ.get("SUGARCANE_MODELS_DIR", os.path.join(REPO_ROOT, "models", "v11", "todos_os_6_modelos"))
OUT_DIR = os.environ.get("SUGARCANE_OUT_DIR", os.path.join(REPO_ROOT, "docs", "05_testes_de_desempenho"))
DATA_DIR = os.path.join(OUT_DIR, "dados")
CONSOLIDATED_REPORT = os.path.join(OUT_DIR, "09_BENCHMARK_MULTI_DATASET_6MODELOS_V11.md")

CLASSES_V11 = ["BacterialBlights", "Healthy", "Mosaic", "RedRot", "Rust", "Yellow"]

MODELS_V11 = [
    ("01_a035_r192", "MobileNetV2 α=0.35 @ 192×192", os.path.join(MODELS_DIR, "01_model_mbnet_a035_r192_int8.tflite"), 192),
    ("02_a050_r192", "MobileNetV2 α=0.50 @ 192×192", os.path.join(MODELS_DIR, "02_model_mbnet_a050_r192_int8.tflite"), 192),
    ("03_a075_r192", "MobileNetV2 α=0.75 @ 192×192", os.path.join(MODELS_DIR, "03_model_mbnet_a075_r192_int8.tflite"), 192),
    ("04_a035_r224", "MobileNetV2 α=0.35 @ 224×224", os.path.join(MODELS_DIR, "04_model_mbnet_a035_r224_int8.tflite"), 224),
    ("05_a050_r224", "MobileNetV2 α=0.50 @ 224×224", os.path.join(MODELS_DIR, "05_model_mbnet_a050_r224_int8.tflite"), 224),
    ("06_a075_r224", "MobileNetV2 α=0.75 @ 224×224", os.path.join(MODELS_DIR, "06_model_mbnet_a075_r224_int8.tflite"), 224),
]

PROFILES = {
    "P1": {"D1": 60, "D2_B1": 100, "D2_B2": 30, "D2_B3": 30, "D3": 46},   # 1.200 imgs/modelo (~2h08m total)
    "P2": {"D1": 30, "D2_B1": 40,  "D2_B2": 10, "D2_B3": 10, "D3": 18},   # 500 imgs/modelo (~53m total)
    "P3": {"D1": 9999, "D2_B1": 9999, "D2_B2": 60, "D2_B3": 60, "D3": 60}, # Exaustivo (~4.680 imgs/modelo)
}

D2_CONFIG = [
    ("D2_B1", "Healthy Leaves",   os.path.join(D2_ROOT, "Healthy Leaves"),                "Healthy"),
    ("D2_B1", "BrownRust",        os.path.join(D2_ROOT, "Diseases", "BrownRust"),         "Rust"),
    ("D2_B1", "Viral Disease",    os.path.join(D2_ROOT, "Diseases", "Viral Disease"),     "Mosaic"),
    ("D2_B1", "Yellow Leaf",      os.path.join(D2_ROOT, "Diseases", "Yellow Leaf"),       "Yellow"),
    ("D2_B2", "Banded Chlorosis", os.path.join(D2_ROOT, "Diseases", "Banded Chlorosis"),  "SIMILAR_FOLIAR"),
    ("D2_B2", "Grassy shoot",     os.path.join(D2_ROOT, "Diseases", "Grassy shoot"),      "SIMILAR_FOLIAR"),
    ("D2_B2", "Brown Spot",       os.path.join(D2_ROOT, "Diseases", "Brown Spot"),        "SIMILAR_FOLIAR"),
    ("D2_B2", "Pokkah Boeng",     os.path.join(D2_ROOT, "Diseases", "Pokkah Boeng"),      "SIMILAR_FOLIAR"),
    ("D2_B3", "Sett Rot",         os.path.join(D2_ROOT, "Diseases", "Sett Rot"),          "OOD"),
    ("D2_B3", "smut",             os.path.join(D2_ROOT, "Diseases", "smut"),              "OOD"),
    ("D2_B3", "Dried Leaves",     os.path.join(D2_ROOT, "Dried Leaves"),                  "OOD"),
]

D3_CONFIG = [
    ("Healthy", os.path.join(D3_ROOT, "Healthy"), "Healthy"),
    ("Mosaic",  os.path.join(D3_ROOT, "Mosaic"),  "Mosaic"),
    ("RedRot",  os.path.join(D3_ROOT, "RedRot"),  "RedRot"),
    ("Rust",    os.path.join(D3_ROOT, "Rust"),    "Rust"),
    ("Yellow",  os.path.join(D3_ROOT, "Yellow"),  "Yellow"),
]

CSV_HEADER = [
    "bloco", "subpasta_classe", "arquivo", "classe_esperada", "classe_predita", "top2_predita",
    "confianca", "entropia_shannon", "correto_top1", "correto_top2",
    "decode_ms", "inferencia_ms", "total_dev_ms", "incremental_ms", "rtt_ms", "chip_temp_c",
    "model_bytes", "arena_used_bytes", "sram_scratch_bytes", "worker_scratch_bytes",
    "worker_scratch_in_sram", "psram_free_bytes", "sram_free_bytes", "sram_min_free_bytes",
    "todas_probabilidades",
]


def md5_file(path):
    with open(path, "rb") as fp:
        return hashlib.md5(fp.read()).hexdigest()


def extract_leaf_id(filename):
    m = re.search(r"\((\d+)\)", filename)
    return m.group(1) if m else filename


def build_manifest(profile_name):
    limits = PROFILES[profile_name]
    rng = np.random.default_rng(SEED)
    manifest = []

    # 1) D1 — Fatia final determinística (alinhada ao Hold-Out Teste Cego 10%)
    for cls in CLASSES_V11:
        cdir = os.path.join(D1_ROOT, cls)
        seen = set()
        uniq = []
        for f in sorted(os.listdir(cdir)):
            if not f.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            p = os.path.join(cdir, f)
            h = md5_file(p)
            if h not in seen:
                seen.add(h)
                uniq.append((f, p))
        idx = np.arange(len(uniq))
        rng.shuffle(idx)
        n_test = max(1, int(round(len(uniq) * 0.10)))
        holdout_idx = idx[-n_test:]
        take = min(limits["D1"], len(holdout_idx))
        for i in holdout_idx[:take]:
            f, p = uniq[i]
            manifest.append({
                "bloco": "D1",
                "subpasta_classe": cls,
                "arquivo": f,
                "full_path": p,
                "classe_esperada": cls,
            })

    # 2) D2 — Auditoria MD5 cruzada (idêntica à v08-v10)
    md5_map = defaultdict(list)
    d2_raw = {}
    for bloco, sub_cls, folder, expected in D2_CONFIG:
        if not os.path.isdir(folder):
            continue
        items = []
        for f in sorted(os.listdir(folder)):
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                p = os.path.join(folder, f)
                h = md5_file(p)
                md5_map[h].append(sub_cls)
                items.append((f, p, h))
        d2_raw[(bloco, sub_cls, expected)] = items

    cross_collisions = {h for h, clss in md5_map.items() if len(set(clss)) > 1}
    for (bloco, sub_cls, expected), items in d2_raw.items():
        seen = set()
        clean = []
        for f, p, h in items:
            if h in seen or h in cross_collisions:
                continue
            seen.add(h)
            clean.append((f, p))
        idx = np.arange(len(clean))
        rng.shuffle(idx)
        take = min(limits[bloco], len(clean))
        for i in idx[:take]:
            f, p = clean[i]
            manifest.append({
                "bloco": bloco,
                "subpasta_classe": sub_cls,
                "arquivo": f,
                "full_path": p,
                "classe_esperada": expected,
            })

    # 3) D3 — Archive (5 classes originais sem recorte)
    for sub_cls, folder, expected in D3_CONFIG:
        if not os.path.isdir(folder):
            continue
        files = sorted(f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".jpeg", ".png")))
        idx = np.arange(len(files))
        rng.shuffle(idx)
        take = min(limits["D3"], len(files))
        for i in idx[:take]:
            f = files[i]
            manifest.append({
                "bloco": "D3",
                "subpasta_classe": sub_cls,
                "arquivo": f,
                "full_path": os.path.join(folder, f),
                "classe_esperada": expected,
            })

    return manifest


def prepare_baseline_jpeg(path):
    """Transcodifica PNG ou JPEG Progressivo para Baseline JPEG (SOF0) em memória."""
    with Image.open(path) as im:
        is_jpeg = (im.format == "JPEG")
        is_prog = bool(im.info.get("progressive"))
        if is_jpeg and not is_prog and im.mode == "RGB":
            with open(path, "rb") as fp:
                return fp.read()
        buf = io.BytesIO()
        im.convert("RGB").save(buf, format="JPEG", quality=95, subsampling=0, progressive=False, optimize=False)
        return buf.getvalue()


def upload_model_http(host, model_path):
    url = f"http://{host}/api/upload-model"
    with open(model_path, "rb") as fp:
        r = requests.post(
            url,
            data=fp.read(),
            headers={"X-Auth-Token": AUTH_TOKEN, "Content-Type": "application/octet-stream"},
            timeout=60,
        )
    r.raise_for_status()
    return r.json()


async def connect_ws(ws_url, max_retries=15, delay=2.0):
    for attempt in range(1, max_retries + 1):
        try:
            return await websockets.connect(ws_url, open_timeout=10, ping_interval=None)
        except Exception as exc:
            print(f"[WS] Tentativa {attempt}/{max_retries} falhou: {exc}. Aguardando {delay}s...")
            await asyncio.sleep(delay)
    raise ConnectionError(f"Falha ao conectar em {ws_url}")


def compute_auroc(in_scores, out_scores):
    """Calcula AUROC binário via regra trapezoidal (in=1, out=0) em NumPy puro."""
    if not in_scores or not out_scores:
        return 0.0
    scores = np.array(in_scores + out_scores, dtype=np.float64)
    labels = np.array([1] * len(in_scores) + [0] * len(out_scores), dtype=np.int32)
    order = np.argsort(-scores)
    labels = labels[order]
    tps = np.cumsum(labels)
    fps = np.cumsum(1 - labels)
    tpr = np.concatenate([[0.0], tps / max(len(in_scores), 1)])
    fpr = np.concatenate([[0.0], fps / max(len(out_scores), 1)])
    return float(np.trapezoid(tpr, fpr) * 100.0) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr) * 100.0)


def compute_ece(confs, corrects, n_bins=10):
    if not confs:
        return 0.0
    c = np.array(confs, dtype=np.float64)
    y = np.array(corrects, dtype=np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (c > bins[i]) & (c <= bins[i + 1])
        if np.any(m):
            ece += (np.sum(m) / len(c)) * abs(float(np.mean(y[m])) - float(np.mean(c[m])))
    return float(ece * 100.0)


def compute_classification_metrics(rows, valid_classes):
    """Calcula Top-1, Top-2, F1-Macro, Kappa, MCC, ECE e matriz de confusão em NumPy puro."""
    if not rows:
        return {}
    c_to_i = {c: i for i, c in enumerate(valid_classes)}
    k = len(valid_classes)
    cm = np.zeros((k, len(CLASSES_V11)), dtype=np.int64)
    p_to_i = {c: i for i, c in enumerate(CLASSES_V11)}

    confs, corr1, corr2, ents = [], [], [], []
    for r in rows:
        y = c_to_i[r["classe_esperada"]]
        p = p_to_i.get(r["classe_predita"], 0)
        cm[y, p] += 1
        confs.append(float(r["confianca"]))
        corr1.append(int(r["correto_top1"]))
        corr2.append(int(r["correto_top2"]))
        ents.append(float(r["entropia_shannon"]))

    n = len(rows)
    top1 = (sum(corr1) / n) * 100.0
    top2 = (sum(corr2) / n) * 100.0
    ece = compute_ece(confs, corr1)

    # F1, Kappa, MCC sobre as classes presentes em valid_classes
    f1s = []
    cm_sq = np.zeros((k, k), dtype=np.float64)
    for yi, cls in enumerate(valid_classes):
        pi = p_to_i[cls]
        cm_sq[:, yi] = cm[:, pi]
        tp = cm[yi, pi]
        fp = cm[:, pi].sum() - tp
        fn = cm[yi, :].sum() - tp
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1 * 100.0)

    total_sq = cm_sq.sum()
    kappa = 0.0
    if total_sq > 0:
        po = np.trace(cm_sq) / total_sq
        pe = np.sum(cm_sq.sum(axis=0) * cm_sq.sum(axis=1)) / (total_sq ** 2)
        kappa = ((po - pe) / (1.0 - pe) * 100.0) if pe < 1.0 else 0.0

    return {
        "n": n,
        "top1": top1,
        "top2": top2,
        "f1_macro": float(np.mean(f1s)) if f1s else 0.0,
        "kappa": float(kappa),
        "ece": ece,
        "conf_mean": float(np.mean(confs) * 100.0),
        "entropy_mean": float(np.mean(ents)),
        "cm": cm,
    }


async def evaluate_single_model(host, ws_url, model_entry, manifest, profile_name):
    tag, titulo, mpath, res = model_entry
    csv_path = os.path.join(DATA_DIR, f"v11_{tag}_{profile_name}.csv")
    report_path = os.path.join(OUT_DIR, f"v11_report_{tag}_{profile_name}.md")

    print("\n" + "=" * 96)
    print(f"🚀 [{tag}] {titulo} | Upload HTTP -> POST /api/upload-model")
    up_info = upload_model_http(host, mpath)
    print(
        f"   ✅ ESP32-S3 pronto: {up_info['input_w']}×{up_info['input_h']} | "
        f"Arena={up_info['arena_used_bytes']/1024:.0f} KB | "
        f"SRAM={up_info['sram_scratch_bytes']/1024:.0f} KB | "
        f"Worker={up_info['worker_scratch_bytes']/1024:.0f} KB (interna={up_info['worker_scratch_in_sram']})"
    )

    processed_keys = set()
    rows = []
    if os.path.isfile(csv_path):
        with open(csv_path, "r", encoding="utf-8") as fp:
            for r in csv.DictReader(fp):
                processed_keys.add((r["bloco"], r["subpasta_classe"], r["arquivo"]))
                rows.append(r)
        print(f"   ♻️ [RESUME] {len(rows)} amostras já registradas em {os.path.basename(csv_path)}")

    is_new = not os.path.isfile(csv_path) or len(rows) == 0
    f_csv = open(csv_path, "w" if is_new else "a", newline="", encoding="utf-8")
    writer = csv.writer(f_csv)
    if is_new:
        writer.writerow(CSV_HEADER)
        f_csv.flush()

    pending = [m for m in manifest if (m["bloco"], m["subpasta_classe"], m["arquivo"]) not in processed_keys]
    ws = await connect_ws(ws_url)
    await ws.send(json.dumps({"cmd": "benchmark_mode", "enabled": True, "auth_token": AUTH_TOKEN}))
    _ = await asyncio.wait_for(ws.recv(), timeout=10)

    # Warmup (3 frames)
    for w_item in manifest[:3]:
        await ws.send(prepare_baseline_jpeg(w_item["full_path"]))
        while True:
            cand = json.loads(await asyncio.wait_for(ws.recv(), timeout=20))
            if cand.get("status") in ("sucesso", "erro") or "resultados" in cand:
                break

    prev_t = time.time()
    for idx, item in enumerate(pending, len(rows) + 1):
        jbytes = prepare_baseline_jpeg(item["full_path"])
        resp = None
        for att in range(1, 6):
            try:
                t0 = time.time()
                await ws.send(jbytes)
                while True:
                    cand = json.loads(await asyncio.wait_for(ws.recv(), timeout=20))
                    if cand.get("type") in ("telemetry", "diagnosis"):
                        continue
                    if cand.get("status") in ("sucesso", "erro") or "resultados" in cand:
                        resp = cand
                        break
                t1 = time.time()
                break
            except Exception as exc:
                print(f"   [Aviso] Retry {att}/5 ({item['arquivo']}): {exc}")
                try:
                    await ws.close()
                except Exception:
                    pass
                await asyncio.sleep(1.5)
                ws = await connect_ws(ws_url)
                await ws.send(json.dumps({"cmd": "benchmark_mode", "enabled": True, "auth_token": AUTH_TOKEN}))
                _ = await asyncio.wait_for(ws.recv(), timeout=10)

        if resp is None:
            continue

        inc_ms = int((t1 - prev_t) * 1000)
        rtt_ms = int((t1 - t0) * 1000)
        prev_t = t1

        res_list = resp.get("resultados", [])
        sorted_res = sorted(res_list, key=lambda x: x["score"], reverse=True)
        top1_lbl = sorted_res[0]["label"] if sorted_res else "ERR"
        top1_sc = float(sorted_res[0]["score"]) if sorted_res else 0.0
        top2_lbl = sorted_res[1]["label"] if len(sorted_res) > 1 else top1_lbl

        probs_arr = np.array([max(float(x["score"]), 1e-7) for x in res_list], dtype=np.float64)
        probs_arr /= probs_arr.sum()
        ent = float(-np.sum(probs_arr * np.log2(probs_arr)))

        c1 = 1 if top1_lbl == item["classe_esperada"] else 0
        c2 = 1 if item["classe_esperada"] in (top1_lbl, top2_lbl) else 0

        dec_ms = int(resp.get("decode_ms", 0))
        inf_ms = int(resp.get("inferencia_ms", 0))
        row_dict = {
            "bloco": item["bloco"],
            "subpasta_classe": item["subpasta_classe"],
            "arquivo": item["arquivo"],
            "classe_esperada": item["classe_esperada"],
            "classe_predita": top1_lbl,
            "top2_predita": top2_lbl,
            "confianca": f"{top1_sc:.4f}",
            "entropia_shannon": f"{ent:.4f}",
            "correto_top1": c1,
            "correto_top2": c2,
            "decode_ms": dec_ms,
            "inferencia_ms": inf_ms,
            "total_dev_ms": dec_ms + inf_ms,
            "incremental_ms": inc_ms,
            "rtt_ms": rtt_ms,
            "chip_temp_c": resp.get("chip_temp_c", 0.0),
            "model_bytes": resp.get("model_bytes", up_info["model_bytes"]),
            "arena_used_bytes": resp.get("arena_used_bytes", up_info["arena_used_bytes"]),
            "sram_scratch_bytes": resp.get("sram_scratch_bytes", up_info["sram_scratch_bytes"]),
            "worker_scratch_bytes": resp.get("worker_scratch_bytes", up_info["worker_scratch_bytes"]),
            "worker_scratch_in_sram": resp.get("worker_scratch_in_sram", up_info["worker_scratch_in_sram"]),
            "psram_free_bytes": resp.get("psram_free_bytes", up_info["psram_free_bytes"]),
            "sram_free_bytes": resp.get("sram_free_bytes", up_info["sram_free_bytes"]),
            "sram_min_free_bytes": resp.get("sram_min_free_bytes", up_info["sram_min_free_bytes"]),
            "todas_probabilidades": json.dumps(res_list),
        }
        writer.writerow([row_dict[k] for k in CSV_HEADER])
        f_csv.flush()
        rows.append(row_dict)

        if idx % 100 == 0 or idx == len(manifest):
            print(f"   [{idx:04d}/{len(manifest)}] {item['bloco']}/{item['subpasta_classe']:<16} -> {top1_lbl:<16} ({top1_sc*100:5.1f}%) | Inf={inf_ms}ms | Temp={row_dict['chip_temp_c']}°C")

    await ws.send(json.dumps({"cmd": "benchmark_mode", "enabled": False, "auth_token": AUTH_TOKEN}))
    await ws.close()
    f_csv.close()

    # Métricas por bloco
    by_bloco = defaultdict(list)
    for r in rows:
        by_bloco[r["bloco"]].append(r)

    m_d1 = compute_classification_metrics(by_bloco["D1"], CLASSES_V11)
    m_d2_b1 = compute_classification_metrics(by_bloco["D2_B1"], ["Healthy", "Mosaic", "Rust", "Yellow"])
    m_d3 = compute_classification_metrics(by_bloco["D3"], ["Healthy", "Mosaic", "RedRot", "Rust", "Yellow"])

    in_confs = [float(r["confianca"]) for r in by_bloco["D1"] + by_bloco["D2_B1"]]
    ood_confs = [float(r["confianca"]) for r in by_bloco["D2_B3"]]
    auroc_ood = compute_auroc(in_confs, ood_confs)

    inf_vals = [int(r["inferencia_ms"]) for r in rows]
    dec_vals = [int(r["decode_ms"]) for r in rows]
    temps = [float(r["chip_temp_c"]) for r in rows if float(r["chip_temp_c"]) > 0]

    summary = {
        "tag": tag,
        "titulo": titulo,
        "res": res,
        "n_total": len(rows),
        "inf_mean": statistics.mean(inf_vals),
        "inf_std": statistics.stdev(inf_vals) if len(inf_vals) > 1 else 0.0,
        "dec_mean": statistics.mean(dec_vals),
        "fps": 1000.0 / max(statistics.mean([int(r["total_dev_ms"]) for r in rows]), 1.0),
        "temp_mean": statistics.mean(temps) if temps else 0.0,
        "temp_max": max(temps) if temps else 0.0,
        "arena_kb": up_info["arena_used_bytes"] / 1024.0,
        "model_kb": up_info["model_bytes"] / 1024.0,
        "sram_scratch_kb": up_info["sram_scratch_bytes"] / 1024.0,
        "worker_scratch_kb": up_info["worker_scratch_bytes"] / 1024.0,
        "worker_in_sram": up_info["worker_scratch_in_sram"],
        "sram_min_kb": min(int(r["sram_min_free_bytes"]) for r in rows) / 1024.0,
        "psram_free_mb": min(int(r["psram_free_bytes"]) for r in rows) / (1024.0 * 1024.0),
        "d1": m_d1,
        "d2_b1": m_d2_b1,
        "d3": m_d3,
        "auroc_ood": auroc_ood,
        "ood_conf_mean": statistics.mean(ood_confs) * 100.0 if ood_confs else 0.0,
    }

    with open(report_path, "w", encoding="utf-8") as fp:
        fp.write(
            f"# Benchmark Individual ESP32-S3 — {titulo} (`{profile_name}`)\n\n"
            f"- **D1 (Teste Cego):** Top-1 `{m_d1.get('top1', 0):.2f}%` | F1-Macro `{m_d1.get('f1_macro', 0):.2f}%` | ECE `{m_d1.get('ece', 0):.2f}%`\n"
            f"- **D2-B1 (Cross-Domain 4cls):** Top-1 `{m_d2_b1.get('top1', 0):.2f}%` | F1-Macro `{m_d2_b1.get('f1_macro', 0):.2f}%`\n"
            f"- **D3 (Archive 5cls):** Top-1 `{m_d3.get('top1', 0):.2f}%` | F1-Macro `{m_d3.get('f1_macro', 0):.2f}%`\n"
            f"- **OOD (D2-B3):** AUROC `{auroc_ood:.2f}%` | Conf. Média OOD `{summary['ood_conf_mean']:.2f}%`\n"
            f"- **Latência & Memória:** Inf `{summary['inf_mean']:.1f}±{summary['inf_std']:.1f} ms` | Dec `{summary['dec_mean']:.1f} ms` | "
            f"Arena `{summary['arena_kb']:.0f} KB` | SRAM Mín Livre `{summary['sram_min_kb']:.1f} KB` | Worker SRAM Interna `{summary['worker_in_sram']}`\n"
        )
    return summary


async def main():
    parser = argparse.ArgumentParser(description="Bateria Multi-Dataset 6 Modelos v11 no ESP32-S3")
    parser.add_argument("--host", default=DEFAULT_HOST, help="IP/hostname do ESP32-S3")
    parser.add_argument("--profile", default="P1", choices=list(PROFILES.keys()), help="Perfil de volume (padrão: P1)")
    args = parser.parse_args()

    os.makedirs(DATA_DIR, exist_ok=True)
    manifest = build_manifest(args.profile)
    print(f"📋 Manifesto {args.profile} construído: {len(manifest)} imagens/modelo × 6 = {len(manifest)*6} inferências")

    ws_url = f"ws://{args.host}/ws"
    all_summaries = []
    for m_entry in MODELS_V11:
        s = await evaluate_single_model(args.host, ws_url, m_entry, manifest, args.profile)
        all_summaries.append(s)

    lines = [
        f"# Relatório Consolidado Multi-Dataset em Silício Real (ESP32-S3 N16R8) — 6 Modelos `v11` (`{args.profile}`)",
        "",
        f"**Data:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | **Host:** `{args.host}` | **Volume:** `{len(manifest)}` imgs/modelo (`{len(manifest)*6}` inferências)",
        "",
        "| Modelo `v11` | D1 Top-1 | D1 F1 | D1 ECE | D2-B1 Cross | D3 Archive | AUROC OOD | Inf. (ms) | Dec. (ms) | Arena | SRAM Mín | Temp Máx |",
        "| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |",
    ]
    for s in all_summaries:
        lines.append(
            f"| **{s['titulo']}** | {s['d1'].get('top1', 0):.2f}% | {s['d1'].get('f1_macro', 0):.2f}% | {s['d1'].get('ece', 0):.2f}% | "
            f"{s['d2_b1'].get('top1', 0):.2f}% | {s['d3'].get('top1', 0):.2f}% | {s['auroc_ood']:.2f}% | "
            f"{s['inf_mean']:.1f} | {s['dec_mean']:.1f} | {s['arena_kb']:.0f} KB | {s['sram_min_kb']:.1f} KB | {s['temp_max']:.1f}°C |"
        )
    with open(CONSOLIDATED_REPORT, "w", encoding="utf-8") as fp:
        fp.write("\n".join(lines) + "\n")
    print(f"\n🎉 Relatório consolidado salvo em: {CONSOLIDATED_REPORT}")


if __name__ == "__main__":
    asyncio.run(main())
