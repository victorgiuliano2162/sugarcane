#!/usr/bin/env python3
"""
Benchmark Avançado de Estratégias de Quantização ESP-DL (Geração v12)
com split estrito anti-leakage (split_manifest_v12.json).

Calibração: exclusivamente de `train` (split_manifest_v12.json).
Avaliação:  exclusivamente de `test`  (split_manifest_v12.json).

Estratégias testadas por modelo (12 configurações):
  1.  Float32                  (baseline onnxruntime)
  2.  INT8_KL                  (referência INT8 puro)
  3.  Mixed_INT16_Top4_KL      (top-4 camadas por SNR, calib KL)
  4.  Mixed_INT16_Top8_KL      (top-8 camadas por SNR, calib KL)
  5.  Mixed_INT16_Top12_KL     (top-12 camadas por SNR, calib KL)
  6.  Mixed_INT16_Top16_KL     (top-16 camadas por SNR, calib KL)
  7.  Mixed_INT16_Top8_MinMax  (top-8 SNR, calib MinMax)
  8.  Mixed_INT16_Top8_MSE     (top-8 SNR, calib MSE)
  9.  Mixed_INT16_Top8_Eq      (top-8 SNR, equalization=True)
  10. Mixed_INT16_Depthwise    (todas as Convs depthwise group>1 em INT16)
  11. Mixed_INT16_SNR_gt_0_1   (adaptativo: toda op com SNR > 0.1% em INT16)
  12. Full_INT16               (teto teórico de precisão ESP-DL 16-bit)

Saídas em --out-dir:
  - quant_advanced_results.csv
  - quant_advanced_results.json
  - RELATORIO_QUANTIZACAO_AVANCADA_V12.md
  - fig_v12_adv_heatmap.png   (via matplotlib local ou --plot-only no host .venv)
  - fig_v12_adv_pareto.png    (via matplotlib local ou --plot-only no host .venv)
"""

import argparse
import csv
import glob
import json
import os
import time
from datetime import datetime

import numpy as np
from PIL import Image, ImageOps

CLASSES_V11 = ["BacterialBlights", "Healthy", "Mosaic", "RedRot", "Rust", "Yellow"]


def softmax_np(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    s = np.sum(e)
    return e / s if s > 0 else np.full_like(x, 1.0 / len(x))


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    confs = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    corrs = (preds == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        mask = (confs >= bins[b]) & (confs <= bins[b + 1] if b == n_bins - 1 else confs < bins[b + 1])
        if mask.any():
            ece += float(mask.mean()) * abs(float(corrs[mask].mean()) - float(confs[mask].mean()))
    return ece


def compute_metrics(probs: np.ndarray, y_true: np.ndarray, ref_probs: np.ndarray = None):
    preds = probs.argmax(axis=1)
    n = len(y_true)
    acc = float((preds == y_true).mean()) * 100.0
    f1s = []
    recalls = {}
    for idx, cls in enumerate(CLASSES_V11):
        tp = int(((y_true == idx) & (preds == idx)).sum())
        fp = int(((y_true != idx) & (preds == idx)).sum())
        fn = int(((y_true == idx) & (preds != idx)).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        recalls[cls] = round(rec * 100.0, 2)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
    f1_macro = float(np.mean(f1s)) * 100.0
    worst_cls, worst_rec = min(recalls.items(), key=lambda kv: kv[1])
    ece = compute_ece(probs, y_true) * 100.0

    mae = 0.0
    match_pct = 100.0
    if ref_probs is not None:
        mae = float(np.mean(np.abs(probs - ref_probs)))
        match_pct = float((preds == ref_probs.argmax(axis=1)).mean()) * 100.0

    return {
        "n": n,
        "top1_pct": round(acc, 2),
        "f1_macro_pct": round(f1_macro, 2),
        "ece_pct": round(ece, 2),
        "worst_class": worst_cls,
        "worst_recall_pct": worst_rec,
        "mae_vs_f32": round(mae, 5),
        "match_vs_f32_pct": round(match_pct, 2),
    }


def load_from_manifest(manifest_entries, d1_root: str, per_class: int, res: int, seed: int = 42):
    rng = np.random.default_rng(seed)
    by_cls = {c: [] for c in CLASSES_V11}
    for e in manifest_entries:
        c = e["cls"]
        if c in by_cls:
            by_cls[c].append(e["fname"])

    samples = []
    for cls_idx, cls in enumerate(CLASSES_V11):
        fnames = sorted(by_cls[cls])
        idx = np.arange(len(fnames))
        rng.shuffle(idx)
        chosen = idx[:min(per_class, len(fnames))]
        for i in chosen:
            fname = fnames[int(i)]
            p = os.path.join(d1_root, cls, fname)
            with Image.open(p) as im:
                im_rgb = ImageOps.exif_transpose(im).convert("RGB").resize((res, res), Image.Resampling.BOX)
                arr_u8 = np.asarray(im_rgb, dtype=np.uint8)
            arr_i8 = (arr_u8.astype(np.int16) - 128).clip(-128, 127).astype(np.float32)
            arr_f32 = (arr_i8 / 128.0).transpose(2, 0, 1)  # NCHW [-1, +127/128]
            samples.append({"cls": cls, "cls_idx": cls_idx, "fname": fname, "x": arr_f32})
    return samples


def infer_onnx_resolution(onnx_path: str) -> int:
    import onnx
    m = onnx.load(onnx_path)
    dims = m.graph.input[0].type.tensor_type.shape.dim
    return int(dims[2].dim_value)


def eval_onnx_f32(onnx_path: str, val_samples):
    import onnxruntime as ort
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    probs = []
    y_true = []
    for s in val_samples:
        out = sess.run(None, {in_name: s["x"][None, :, :, :]})[0][0]
        p = softmax_np(out) if (out.min() < 0 or abs(float(out.sum()) - 1.0) > 0.05) else out
        probs.append(p)
        y_true.append(s["cls_idx"])
    return np.asarray(probs, dtype=np.float32), np.asarray(y_true, dtype=np.int64)


def find_depthwise_ops(q_graph):
    dw_ops = []
    for name, op in q_graph.operations.items():
        if op.type == "Conv":
            g = op.attributes.get("group", 1)
            if isinstance(g, (int, np.integer)) and g > 1:
                dw_ops.append(name)
    return dw_ops


def run_advanced_for_model(
    onnx_path: str,
    manifest,
    d1_root: str,
    out_dir: str,
    calib_per_class: int,
    val_per_class: int,
    seed: int,
):
    import torch
    from esp_ppq.api import espdl_quantize_onnx, get_target_platform, QuantizationSettingFactory
    from esp_ppq.executor.torch import TorchExecutor
    from esp_ppq.quantization.analyse.layerwise import layerwise_error_analyse

    model_name = os.path.basename(onnx_path).replace("_f32.onnx", "").replace(".onnx", "")
    res = infer_onnx_resolution(onnx_path)
    model_out = os.path.join(out_dir, "espdl_models", model_name)
    os.makedirs(model_out, exist_ok=True)

    print(f"\n{'='*94}")
    print(f"[V12 ADV] Modelo: {model_name} | Res: {res}x{res} | ONNX: {onnx_path}")
    print(f"{'='*94}")

    calib_samples = load_from_manifest(manifest["train"], d1_root, calib_per_class, res, seed=seed)
    val_samples = load_from_manifest(manifest["test"], d1_root, val_per_class, res, seed=seed + 100)
    calib_tensors = [torch.from_numpy(s["x"]).unsqueeze(0) for s in calib_samples]
    print(f"  Split estrito: {len(calib_samples)} imgs calib (train) | {len(val_samples)} imgs eval (test)")

    # 1) Baseline Float32
    f32_probs, y_true = eval_onnx_f32(onnx_path, val_samples)
    m_f32 = compute_metrics(f32_probs, y_true)
    print(f"  [Float32               ] Top-1={m_f32['top1_pct']:6.2f}% | F1={m_f32['f1_macro_pct']:6.2f}% | ECE={m_f32['ece_pct']:5.2f}%")

    rows = [{
        "model": model_name,
        "resolution": res,
        "strategy": "Float32",
        "n_int16_ops": 0,
        **m_f32,
        "gap_vs_f32_pp": 0.0,
        "espdl_kb": round(os.path.getsize(onnx_path) / 1024.0, 1),
        "elapsed_s": 0.0,
        "status": "ok",
        "artifact": onnx_path,
    }]

    def eval_qgraph(q_graph):
        ex = TorchExecutor(graph=q_graph, device="cpu")
        ps = []
        for s in val_samples:
            x_t = torch.from_numpy(s["x"]).unsqueeze(0)
            out = ex.forward(inputs=x_t)[0].detach().cpu().numpy()[0]
            p = softmax_np(out) if (out.min() < 0 or abs(float(out.sum()) - 1.0) > 0.05) else out
            ps.append(p)
        return np.asarray(ps, dtype=np.float32)

    def run_strategy(strat_name, setting, disp=None, num_of_bits=8, n_int16=0):
        t0 = time.time()
        espdl_path = os.path.join(model_out, f"{model_name}_{strat_name}.espdl")
        try:
            qg = espdl_quantize_onnx(
                onnx_import_file=onnx_path,
                espdl_export_file=espdl_path,
                calib_dataloader=calib_tensors,
                calib_steps=len(calib_tensors),
                input_shape=[1, 3, res, res],
                inputs=None,
                target="esp32s3",
                num_of_bits=num_of_bits,
                setting=setting,
                dispatching_override=disp,
                collate_fn=lambda b: b,
                device="cpu",
                error_report=False,
                skip_export=False,
                export_test_values=False,
                verbose=0,
            )
            probs = eval_qgraph(qg)
            m = compute_metrics(probs, y_true, ref_probs=f32_probs)
            dt = round(time.time() - t0, 1)
            sz_kb = round(os.path.getsize(espdl_path) / 1024.0, 1) if os.path.exists(espdl_path) else 0.0
            gap = round(m["top1_pct"] - m_f32["top1_pct"], 2)
            print(
                f"  [{strat_name:22s}] Top-1={m['top1_pct']:6.2f}% ({gap:+6.2f} pp) | "
                f"F1={m['f1_macro_pct']:6.2f}% | ECE={m['ece_pct']:5.2f}% | MAE={m['mae_vs_f32']:.4f} | "
                f"int16={n_int16:2d} | {sz_kb:.1f} KB | {dt:.1f}s"
            )
            rows.append({
                "model": model_name,
                "resolution": res,
                "strategy": strat_name,
                "n_int16_ops": n_int16,
                **m,
                "gap_vs_f32_pp": gap,
                "espdl_kb": sz_kb,
                "elapsed_s": dt,
                "status": "ok",
                "artifact": espdl_path,
            })
            return qg
        except Exception as exc:
            dt = round(time.time() - t0, 1)
            print(f"  [{strat_name:22s}] ERRO após {dt:.1f}s: {exc}")
            rows.append({
                "model": model_name,
                "resolution": res,
                "strategy": strat_name,
                "n_int16_ops": n_int16,
                "n": len(val_samples),
                "top1_pct": np.nan,
                "f1_macro_pct": np.nan,
                "ece_pct": np.nan,
                "worst_class": "ERR",
                "worst_recall_pct": np.nan,
                "mae_vs_f32": np.nan,
                "match_vs_f32_pct": np.nan,
                "gap_vs_f32_pp": np.nan,
                "espdl_kb": 0.0,
                "elapsed_s": dt,
                "status": f"error: {str(exc)[:80]}",
                "artifact": "",
            })
            return None

    # 2) INT8_KL baseline
    s_kl = QuantizationSettingFactory.espdl_setting()
    s_kl.quantize_activation_setting.calib_algorithm = "kl"
    q_kl = run_strategy("INT8_KL", s_kl, n_int16=0)
    if q_kl is None:
        return rows, {model_name: []}

    # Análise SNR a partir do grafo INT8_KL
    snr_raw = layerwise_error_analyse(
        graph=q_kl,
        dataloader=calib_tensors[:min(32, len(calib_tensors))],
        collate_fn=lambda b: b,
        running_device="cpu",
        method="snr",
        steps=min(16, len(calib_tensors)),
        verbose=False,
    )
    snr_list = []
    for k, v in snr_raw.items():
        val = float(v[0]) if isinstance(v, (tuple, list)) else float(v)
        snr_list.append((k, round(val * 100.0, 3)))
    snr_list.sort(key=lambda kv: -kv[1])

    dw_ops = find_depthwise_ops(q_kl)
    snr_gt_01 = [k for k, v in snr_list if v > 0.1]
    plat16 = get_target_platform("esp32s3", 16)

    # 3-6) Varredura Top-K (KL)
    for k in (4, 8, 12, 16):
        ops_k = [op for op, _ in snr_list[:k]]
        s = QuantizationSettingFactory.espdl_setting()
        s.quantize_activation_setting.calib_algorithm = "kl"
        run_strategy(f"Mixed_INT16_Top{k}_KL", s, disp={op: plat16 for op in ops_k}, n_int16=len(ops_k))

    # 7-9) Top-8 variando algoritmo de calibração / equalização
    top8 = [op for op, _ in snr_list[:8]]
    disp8 = {op: plat16 for op in top8}

    s_mm = QuantizationSettingFactory.espdl_setting()
    s_mm.quantize_activation_setting.calib_algorithm = "minmax"
    run_strategy("Mixed_INT16_Top8_MinMax", s_mm, disp=disp8, n_int16=len(top8))

    s_mse = QuantizationSettingFactory.espdl_setting()
    s_mse.quantize_activation_setting.calib_algorithm = "mse"
    run_strategy("Mixed_INT16_Top8_MSE", s_mse, disp=disp8, n_int16=len(top8))

    s_eq = QuantizationSettingFactory.espdl_setting()
    s_eq.equalization = True
    run_strategy("Mixed_INT16_Top8_Eq", s_eq, disp=disp8, n_int16=len(top8))

    # 10) Todas as camadas Depthwise em INT16
    s_dw = QuantizationSettingFactory.espdl_setting()
    s_dw.quantize_activation_setting.calib_algorithm = "kl"
    run_strategy("Mixed_INT16_Depthwise", s_dw, disp={op: plat16 for op in dw_ops}, n_int16=len(dw_ops))

    # 11) Adaptativo: SNR > 0.1%
    s_snr = QuantizationSettingFactory.espdl_setting()
    s_snr.quantize_activation_setting.calib_algorithm = "kl"
    run_strategy("Mixed_INT16_SNR_gt_0_1", s_snr, disp={op: plat16 for op in snr_gt_01}, n_int16=len(snr_gt_01))

    # 12) Full INT16 (teto teórico ESP-DL 16-bit)
    s_f16 = QuantizationSettingFactory.espdl_setting()
    s_f16.quantize_activation_setting.calib_algorithm = "kl"
    run_strategy("Full_INT16", s_f16, num_of_bits=16, n_int16=-1)

    return rows, {model_name: snr_list[:16]}


def generate_plots(results, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = []
    strategies = []
    for r in results:
        if r["model"] not in models:
            models.append(r["model"])
        if r["strategy"] not in strategies:
            strategies.append(r["strategy"])

    acc_mat = np.full((len(models), len(strategies)), np.nan)
    gap_mat = np.full((len(models), len(strategies)), np.nan)
    lookup = {(r["model"], r["strategy"]): r for r in results}
    for i, m in enumerate(models):
        for j, st in enumerate(strategies):
            rec = lookup.get((m, st))
            if rec and rec.get("status") == "ok" and rec["top1_pct"] is not None:
                acc_mat[i, j] = float(rec["top1_pct"])
                gap_mat[i, j] = float(rec["gap_vs_f32_pp"])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(max(13, 1.2 * len(strategies)), max(5.5, 1.5 * len(models) + 2.5)))
    im1 = ax1.imshow(acc_mat, cmap="YlGn", aspect="auto", vmin=20, vmax=100)
    ax1.set_xticks(range(len(strategies)))
    ax1.set_xticklabels(strategies, rotation=28, ha="right", fontsize=8.5)
    ax1.set_yticks(range(len(models)))
    ax1.set_yticklabels(models, fontsize=9.5)
    ax1.set_title("Benchmark Avançado v12 (Split Estrito train→test) — Top-1 (%)", fontweight="bold")
    for i in range(len(models)):
        for j in range(len(strategies)):
            if not np.isnan(acc_mat[i, j]):
                ax1.text(j, i, f"{acc_mat[i, j]:.1f}%", ha="center", va="center", fontsize=8, fontweight="bold")
    fig.colorbar(im1, ax=ax1, fraction=0.02, pad=0.015)

    im2 = ax2.imshow(gap_mat, cmap="RdYlGn", aspect="auto", vmin=-40, vmax=2)
    ax2.set_xticks(range(len(strategies)))
    ax2.set_xticklabels(strategies, rotation=28, ha="right", fontsize=8.5)
    ax2.set_yticks(range(len(models)))
    ax2.set_yticklabels(models, fontsize=9.5)
    ax2.set_title("Gap vs. Float32 (pp) — Quanto mais próximo de 0, melhor", fontweight="bold")
    for i in range(len(models)):
        for j in range(len(strategies)):
            if not np.isnan(gap_mat[i, j]):
                ax2.text(j, i, f"{gap_mat[i, j]:+.1f}", ha="center", va="center", fontsize=8, fontweight="bold")
    fig.colorbar(im2, ax=ax2, fraction=0.02, pad=0.015)

    plt.tight_layout()
    hm_path = os.path.join(out_dir, "fig_v12_adv_heatmap.png")
    fig.savefig(hm_path, dpi=150)
    plt.close(fig)

    # Pareto: Top-1 (%) vs Tamanho .espdl (KB)
    fig, ax = plt.subplots(figsize=(10.5, 6))
    colors = {
        "01_a035_r160": "#1f77b4",
        "02_a035_r192": "#2ca02c",
        "03_a050_r192": "#d62728",
        "04_a035_r224": "#9467bd",
    }
    for m in models:
        sub = [
            r for r in results
            if r["model"] == m and r["strategy"] != "Float32" and r.get("status") == "ok" and r["espdl_kb"] > 0
        ]
        xs = [r["espdl_kb"] for r in sub]
        ys = [r["top1_pct"] for r in sub]
        ax.scatter(xs, ys, label=m, color=colors.get(m, "#555"), s=70, alpha=0.85)
        # Annotate top 2 points per model
        for r in sorted(sub, key=lambda x: -x["top1_pct"])[:2]:
            short = r["strategy"].replace("Mixed_INT16_", "M16_").replace("Full_INT16", "F16")
            ax.annotate(short, (r["espdl_kb"], r["top1_pct"]), xytext=(5, 3), textcoords="offset points", fontsize=7.5)
    ax.set_xlabel("Tamanho do arquivo .espdl (KB)")
    ax.set_ylabel("Acurácia Top-1 (%) no split test estrito")
    ax.set_title("Trade-off Acurácia × Tamanho (.espdl) — Varredura Avançada v12", fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend()
    plt.tight_layout()
    pr_path = os.path.join(out_dir, "fig_v12_adv_pareto.png")
    fig.savefig(pr_path, dpi=150)
    plt.close(fig)
    print(f"[PLOT] Gráficos salvos em: {hm_path} e {pr_path}")


def write_markdown_report(results, out_dir, calib_per_class, val_per_class):
    lines = [
        "# Varredura Avançada de Quantização `ESP-DL` — Geração `v12` (Split Estrito)",
        "",
        f"**Data:** `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`  ",
        "**Ferramenta:** [`scripts/espdl/benchmark_quant_advanced_v12.py`](../../../scripts/espdl/benchmark_quant_advanced_v12.py) (`esp-ppq`, `target=esp32s3`)  ",
        f"**Split anti-leakage:** `split_manifest_v12.json` — calibração exclusivamente em `train` (`{calib_per_class*6}` imgs) e avaliação exclusivamente em `test` (`{val_per_class*6}` imgs).",
        "",
        "## 1. Resultados Consolidados (`Modelo × Estratégia`)",
        "",
        "| Modelo | Estratégia | Ops INT16 | Top-1 (%) | F1-Macro (%) | Gap vs F32 (pp) | ECE (%) | Pior Classe | MAE vs F32 | Match (%) | KB | Status |",
        "| :--- | :--- | :-: | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :--- |",
    ]
    for r in results:
        n16 = "ALL" if r["n_int16_ops"] == -1 else str(r["n_int16_ops"])
        if r["status"] == "ok":
            lines.append(
                f"| `{r['model']}` | `{r['strategy']}` | `{n16}` | **`{r['top1_pct']:.2f}%`** | "
                f"`{r['f1_macro_pct']:.2f}%` | `{r['gap_vs_f32_pp']:+.2f}` | `{r['ece_pct']:.2f}%` | "
                f"`{r['worst_class']} ({r['worst_recall_pct']:.1f}%)` | `{r['mae_vs_f32']:.4f}` | "
                f"`{r['match_vs_f32_pct']:.2f}%` | `{r['espdl_kb']:.1f}` | ok |"
            )
        else:
            lines.append(
                f"| `{r['model']}` | `{r['strategy']}` | `{n16}` | — | — | — | — | — | — | — | `{r['espdl_kb']:.1f}` | `{r['status']}` |"
            )

    lines += ["", "## 2. Melhor Estratégia `.espdl` por Modelo (excluindo `Float32`)", ""]
    by_model = {}
    for r in results:
        if r["strategy"] != "Float32" and r["status"] == "ok":
            by_model.setdefault(r["model"], []).append(r)
    for m_name, cand in by_model.items():
        best = max(cand, key=lambda x: (x["top1_pct"], x["f1_macro_pct"], -x["mae_vs_f32"]))
        lines.append(
            f"- **`{m_name}`:** `{best['strategy']}` — **`{best['top1_pct']:.2f}%`** Top-1 "
            f"(`{best['gap_vs_f32_pp']:+.2f} pp` vs Float32), `F1 = {best['f1_macro_pct']:.2f}%`, "
            f"`ECE = {best['ece_pct']:.2f}%`, `MAE = {best['mae_vs_f32']:.4f}`, `{best['espdl_kb']:.1f} KB`."
        )

    lines += [
        "",
        "## 3. Gráficos",
        "",
        "![Heatmap Avançado v12](fig_v12_adv_heatmap.png)",
        "",
        "![Pareto Acurácia x Tamanho v12](fig_v12_adv_pareto.png)",
        "",
    ]

    md_path = os.path.join(out_dir, "RELATORIO_QUANTIZACAO_AVANCADA_V12.md")
    with open(md_path, "w", encoding="utf-8") as fp:
        fp.write("\n".join(lines) + "\n")
    print(f"[REPORT] Relatório salvo em: {md_path}")


def main():
    ap = argparse.ArgumentParser(description="Benchmark avançado PTQ esp-ppq v12 (split estrito)")
    ap.add_argument("--models-dir", default="models/v12/v12_sugarcane_espdl_pytorch")
    ap.add_argument("--manifest", default="models/v12/v12_sugarcane_espdl_pytorch/split_manifest_v12.json")
    ap.add_argument("--d1-root", default="/datasets/d1")
    ap.add_argument("--out-dir", default="docs/05_testes_de_desempenho/v12_quant_advanced")
    ap.add_argument("--calib-per-class", type=int, default=25)
    ap.add_argument("--val-per-class", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    json_path = os.path.join(args.out_dir, "quant_advanced_results.json")

    if args.plot_only:
        payload = json.load(open(json_path, encoding="utf-8"))
        generate_plots(payload["results"], args.out_dir)
        return

    manifest = json.load(open(args.manifest, encoding="utf-8"))
    onnx_files = sorted(glob.glob(os.path.join(args.models_dir, "**", "*_f32.onnx"), recursive=True))
    if not onnx_files:
        raise SystemExit("Nenhum arquivo *_f32.onnx encontrado!")

    all_rows = []
    all_snr = {}
    for ox in onnx_files:
        rows, snr_m = run_advanced_for_model(
            ox, manifest, args.d1_root, args.out_dir, args.calib_per_class, args.val_per_class, args.seed
        )
        all_rows.extend(rows)
        all_snr.update(snr_m)

    # Normaliza NaN para JSON válido
    def clean(obj):
        if isinstance(obj, float) and np.isnan(obj):
            return None
        return obj

    clean_rows = [{k: clean(v) for k, v in r.items()} for r in all_rows]

    csv_path = os.path.join(args.out_dir, "quant_advanced_results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(clean_rows[0].keys()))
        w.writeheader()
        w.writerows(clean_rows)
    with open(json_path, "w", encoding="utf-8") as fp:
        json.dump(
            {
                "timestamp": datetime.now().isoformat(),
                "calib_per_class": args.calib_per_class,
                "val_per_class": args.val_per_class,
                "results": clean_rows,
                "snr_by_model": all_snr,
            },
            fp,
            indent=2,
        )

    write_markdown_report(clean_rows, args.out_dir, args.calib_per_class, args.val_per_class)
    try:
        generate_plots(clean_rows, args.out_dir)
    except ImportError:
        print("[AVISO] matplotlib não disponível neste container. Gere os gráficos no host com:")
        print(f"        .venv/bin/python scripts/espdl/benchmark_quant_advanced_v12.py --out-dir {args.out_dir} --plot-only")


if __name__ == "__main__":
    main()
