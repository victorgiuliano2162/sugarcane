#!/usr/bin/env python3
"""
Benchmark Completo T4 (Perfil P1 — 1.200 imagens) no ESP32-S3 com ESP-DL (M4),
avaliado sob a régua científica F0 e comparado diretamente ao CSV TFLite Micro
(v11_01_a035_r192_P1.csv).
"""

import argparse
import asyncio
import csv
import json
import math
import os
import statistics
import sys
import time
from collections import Counter, defaultdict

import numpy as np
import requests
import websockets

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "model_inference_tests"))
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

import run_evaluation_v11_multi_dataset as v11
import audit_cross_dataset_f0 as f0

DEFAULT_OUT_CSV = os.path.join(
    REPO_ROOT, "docs", "05_testes_de_desempenho", "dados", "v11_01_a035_r192_espdl_P1.csv"
)
TFLM_REF_CSV = os.path.join(
    REPO_ROOT, "docs", "05_testes_de_desempenho", "dados", "v11_01_a035_r192_P1.csv"
)


def shannon_entropy(probs):
    h = 0.0
    for p in probs:
        if p > 1e-12:
            h -= p * math.log2(p)
    return h


def f1_macro(y_true, y_pred, labels):
    f1s = []
    recalls = {}
    for c in labels:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp == c)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != c and yp == c)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp != c)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        recalls[c] = round(rec * 100.0, 2)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
    return round(float(np.mean(f1s)) * 100.0, 2), recalls


def evaluate_csv_f0(csv_path):
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    by_b = defaultdict(list)
    for r in rows:
        by_b[r["bloco"]].append(r)

    d1 = by_b["D1"]
    b1 = by_b["D2_B1"]
    b2 = by_b["D2_B2"]
    b3 = by_b["D2_B3"]
    d3 = by_b["D3"]

    d1_acc = round(100.0 * sum(int(r["correto_top1"]) for r in d1) / max(1, len(d1)), 2)
    d1_f1, d1_rec = f1_macro(
        [r["classe_esperada"] for r in d1],
        [r["classe_predita"] for r in d1],
        v11.CLASSES_V11,
    )
    worst_cls = min(d1_rec.items(), key=lambda x: x[1])
    ece_d1 = round(f0.compute_ece([float(r["confianca"]) for r in d1], [int(r["correto_top1"]) for r in d1]) * 100.0, 2)

    b1_acc = round(100.0 * sum(int(r["correto_top1"]) for r in b1) / max(1, len(b1)), 2)
    ece_b1 = round(f0.compute_ece([float(r["confianca"]) for r in b1], [int(r["correto_top1"]) for r in b1]) * 100.0, 2)
    b1_per_cls = {}
    for sub in ("Healthy Leaves", "BrownRust", "Viral Disease", "Yellow Leaf"):
        sr = [r for r in b1 if r["subpasta_classe"] == sub]
        b1_per_cls[sub] = round(100.0 * sum(int(r["correto_top1"]) for r in sr) / max(1, len(sr)), 2)

    d3_acc = round(100.0 * sum(int(r["correto_top1"]) for r in d3) / max(1, len(d3)), 2)

    def ood_pair(id_rows, ood_rows):
        a_ent, f_ent = f0.compute_auroc_and_fpr95(
            [float(r["entropia_shannon"]) for r in id_rows],
            [float(r["entropia_shannon"]) for r in ood_rows],
        )
        a_msp, f_msp = f0.compute_auroc_and_fpr95(
            [1.0 - float(r["confianca"]) for r in id_rows],
            [1.0 - float(r["confianca"]) for r in ood_rows],
        )
        return {
            "auroc_ent": round(a_ent * 100.0, 2),
            "fpr95_ent": round(f_ent * 100.0, 2),
            "auroc_msp": round(a_msp * 100.0, 2),
            "fpr95_msp": round(f_msp * 100.0, 2),
        }

    infs = [float(r["inferencia_ms"]) for r in rows]
    decs = [float(r["decode_ms"]) for r in rows]
    tots = [float(r["total_dev_ms"]) for r in rows]
    temps = [float(r["chip_temp_c"]) for r in rows if r["chip_temp_c"]]
    sram_mins = [int(r["sram_min_free_bytes"]) for r in rows if r["sram_min_free_bytes"]]
    psram_frees = [int(r["psram_free_bytes"]) for r in rows if r["psram_free_bytes"]]

    return {
        "n_total": len(rows),
        "d1_acc": d1_acc,
        "d1_f1": d1_f1,
        "d1_recalls": d1_rec,
        "d1_worst_cls": worst_cls,
        "ece_d1": ece_d1,
        "b1_acc": b1_acc,
        "b1_per_cls": b1_per_cls,
        "ece_b1": ece_b1,
        "b2_mean_ent": round(statistics.mean([float(r["entropia_shannon"]) for r in b2]), 4),
        "d3_overlap_acc": d3_acc,
        "ood_in_domain": ood_pair(d1, b3),
        "ood_cross_domain": ood_pair(b1, b3),
        "inf_mean": round(statistics.mean(infs), 2),
        "inf_std": round(statistics.stdev(infs), 2),
        "dec_mean": round(statistics.mean(decs), 2),
        "tot_mean": round(statistics.mean(tots), 2),
        "fps_onchip": round(1000.0 / statistics.mean(tots), 3),
        "temp_max": round(max(temps), 1) if temps else None,
        "sram_min_bytes": min(sram_mins) if sram_mins else None,
        "psram_min_free_bytes": min(psram_frees) if psram_frees else None,
    }


async def run_p1_espdl(host, out_csv, resume=True):
    manifest = v11.build_manifest("P1")
    print(f"[T4 ESP-DL] Manifesto P1 carregado: {len(manifest)} imagens")

    done_keys = set()
    if resume and os.path.exists(out_csv):
        with open(out_csv, encoding="utf-8") as fp:
            for r in csv.DictReader(fp):
                done_keys.add((r["bloco"], r["subpasta_classe"], r["arquivo"]))
        print(f"[T4 ESP-DL] Resume: {len(done_keys)}/{len(manifest)} ja concluidas")
    else:
        os.makedirs(os.path.dirname(out_csv), exist_ok=True)
        with open(out_csv, "w", newline="", encoding="utf-8") as fp:
            csv.writer(fp).writerow(v11.CSV_HEADER)

    st_init = requests.get(f"http://{host}/api/status", timeout=10).json()
    print(f"[T4 ESP-DL] Status inicial: active_model={st_init.get('active_model')} {st_init.get('input_w')}x{st_init.get('input_h')} sram_min={st_init.get('sram_min_free')} psram_free={st_init.get('psram_free')}")

    ws_url = f"ws://{host}/ws"
    t0_wall = time.time()
    processed = len(done_keys)

    async with websockets.connect(ws_url, max_size=None, ping_interval=None) as ws:
        await ws.send(json.dumps({"cmd": "benchmark_mode", "enabled": True, "auth_token": v11.AUTH_TOKEN}, separators=(",", ":")))
        _ = await asyncio.wait_for(ws.recv(), timeout=10)

        with open(out_csv, "a", newline="", encoding="utf-8") as fp:
            writer = csv.writer(fp)
            st_cur = st_init
            for idx, item in enumerate(manifest, 1):
                key = (item["bloco"], item["subpasta_classe"], item["arquivo"])
                if key in done_keys:
                    continue

                jb = v11.prepare_baseline_jpeg(item["full_path"])
                t_s = time.perf_counter()
                await ws.send(jb)
                resp = None
                while True:
                    cand = json.loads(await asyncio.wait_for(ws.recv(), timeout=20))
                    if cand.get("type") in ("telemetry", "diagnosis"):
                        continue
                    if cand.get("status") == "sucesso" or "resultados" in cand:
                        resp = cand
                        break
                rtt_ms = int(round((time.perf_counter() - t_s) * 1000.0))

                res_list = resp["resultados"]
                sorted_res = sorted(res_list, key=lambda x: float(x["score"]), reverse=True)
                pred_top1 = sorted_res[0]["label"]
                pred_top2 = sorted_res[1]["label"] if len(sorted_res) > 1 else ""
                conf = float(sorted_res[0]["score"])
                probs = [float(x["score"]) for x in res_list]
                ent = shannon_entropy(probs)

                exp = item["classe_esperada"]
                ok1 = 1 if pred_top1 == exp else 0
                ok2 = 1 if (pred_top1 == exp or pred_top2 == exp) else 0
                dec_ms = int(resp.get("decode_ms", 0))
                inf_ms = int(resp.get("inferencia_ms", 0))
                tot_ms = dec_ms + inf_ms
                temp_c = float(resp.get("temperatura_c", 0.0))

                processed += 1
                if processed % 100 == 0 or processed == len(manifest):
                    st_cur = requests.get(f"http://{host}/api/status", timeout=10).json()
                    elapsed = time.time() - t0_wall
                    print(
                        f"  [{processed:4d}/{len(manifest)}] {item['bloco']:5s} | Inf={inf_ms}ms Dec={dec_ms}ms | "
                        f"Temp={temp_c:.1f}C | SRAM_min={st_cur.get('sram_min_free')} | PSRAM={st_cur.get('psram_free')} | {elapsed:.0f}s"
                    )

                writer.writerow([
                    item["bloco"], item["subpasta_classe"], item["arquivo"], exp, pred_top1, pred_top2,
                    f"{conf:.4f}", f"{ent:.4f}", ok1, ok2,
                    dec_ms, inf_ms, tot_ms, rtt_ms, rtt_ms, f"{temp_c:.1f}",
                    st_cur.get("model_bytes", 0), st_cur.get("arena_used_bytes", 0),
                    st_cur.get("sram_scratch_bytes", 0), st_cur.get("worker_scratch_bytes", 0),
                    st_cur.get("worker_scratch_in_sram", True), st_cur.get("psram_free", 0),
                    st_cur.get("sram_free", 0), st_cur.get("sram_min_free", 0),
                    json.dumps(res_list),
                ])
                fp.flush()

        await ws.send(json.dumps({"cmd": "benchmark_mode", "enabled": False, "auth_token": v11.AUTH_TOKEN}, separators=(",", ":")))

    wall_s = time.time() - t0_wall
    print(f"\n[T4 ESP-DL] Concluido em {wall_s:.1f} s ({len(manifest)/max(1e-3, wall_s):.2f} img/s wall)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="192.168.1.166")
    ap.add_argument("--out-csv", default=DEFAULT_OUT_CSV)
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()

    asyncio.run(run_p1_espdl(args.host, args.out_csv, resume=not args.no_resume))

    m_espdl = evaluate_csv_f0(args.out_csv)
    m_tflm = evaluate_csv_f0(TFLM_REF_CSV)
    summary = {"tflm_v11_01": m_tflm, "espdl_m4_01": m_espdl}
    os.makedirs("backups/m4_espdl_20261223", exist_ok=True)
    with open("backups/m4_espdl_20261223/t4_p1_f0_comparison.json", "w") as fp:
        json.dump(summary, fp, indent=2)
    print("\n=== COMPARATIVO T4 P1 SOB REGUA F0 ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
