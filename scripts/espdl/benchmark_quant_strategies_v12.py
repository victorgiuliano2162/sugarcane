#!/usr/bin/env python3
"""
Benchmark Automatizado de Estratégias de Quantização ESP-DL (Geração v12).

Executa no container Docker `sugarcane-esp-ppq:latest` (sem GPU) sobre um ou mais
modelos Float32 ONNX (*_f32.onnx) gerados pelo notebook:
  notebooks/cane_disease_esp32s3_v12_espdl_pytorch.ipynb

Estratégias testadas por modelo:
  1. Float32 (baseline via onnxruntime)
  2. PTQ_INT8_MinMax
  3. PTQ_INT8_KL
  4. PTQ_INT8_MSE
  5. PTQ_INT8_Equalization
  6. PTQ_Mixed_INT16_Top4 (top-4 camadas por SNR)
  7. PTQ_Mixed_INT16_Top8 (top-8 camadas por SNR)

Saídas em --out-dir:
  - quant_benchmark_results.csv
  - quant_benchmark_results.json
  - RELATORIO_ESTRATEGIAS_QUANTIZACAO_V12.md
  - fig_v12_quant_heatmap.png       (via matplotlib local ou --plot-only no host .venv)
  - fig_v12_quant_snr_top10.png     (via matplotlib local ou --plot-only no host .venv)
"""

import argparse
import csv
import glob
import hashlib
import json
import os
import statistics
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

    # F1-Macro sem sklearn para funcionar leve em qualquer ambiente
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


def load_stratified_d1(d1_root: str, per_class: int, res: int, seed: int = 42, from_end: bool = True):
    rng = np.random.default_rng(seed)
    samples = []
    for cls_idx, cls in enumerate(CLASSES_V11):
        cdir = os.path.join(d1_root, cls)
        seen = set()
        uniq = []
        for f in sorted(os.listdir(cdir)):
            if not f.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            p = os.path.join(cdir, f)
            with open(p, "rb") as fp:
                h = hashlib.md5(fp.read()).hexdigest()
            if h not in seen:
                seen.add(h)
                uniq.append((f, p))
        idx = np.arange(len(uniq))
        rng.shuffle(idx)
        chosen = idx[-per_class:] if from_end else idx[:per_class]
        for i in chosen:
            f, p = uniq[int(i)]
            with Image.open(p) as im:
                im_rgb = ImageOps.exif_transpose(im).convert("RGB").resize((res, res), Image.Resampling.BOX)
                arr_u8 = np.asarray(im_rgb, dtype=np.uint8)
            arr_i8 = (arr_u8.astype(np.int16) - 128).clip(-128, 127).astype(np.float32)
            arr_f32 = (arr_i8 / 128.0).transpose(2, 0, 1)  # NCHW [-1, +127/128]
            samples.append({"cls": cls, "cls_idx": cls_idx, "fname": f, "x": arr_f32})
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


def run_benchmark_for_model(onnx_path: str, d1_root: str, out_dir: str, calib_per_class: int, val_per_class: int, seed: int):
    import torch
    from esp_ppq.api import espdl_quantize_onnx, get_target_platform, QuantizationSettingFactory
    from esp_ppq.executor.torch import TorchExecutor
    from esp_ppq.quantization.analyse.layerwise import layerwise_error_analyse

    model_name = os.path.basename(onnx_path).replace("_f32.onnx", "").replace(".onnx", "")
    res = infer_onnx_resolution(onnx_path)
    model_out = os.path.join(out_dir, "espdl_models", model_name)
    os.makedirs(model_out, exist_ok=True)

    print(f"\n{'='*86}")
    print(f"[V12 BENCH] Modelo: {model_name} | Res: {res}x{res} | ONNX: {onnx_path}")
    print(f"{'='*86}")

    calib_samples = load_stratified_d1(d1_root, calib_per_class, res, seed=seed, from_end=False)
    val_samples = load_stratified_d1(d1_root, val_per_class, res, seed=seed, from_end=True)
    calib_tensors = [torch.from_numpy(s["x"]).unsqueeze(0) for s in calib_samples]

    # 1) Baseline Float32
    f32_probs, y_true = eval_onnx_f32(onnx_path, val_samples)
    m_f32 = compute_metrics(f32_probs, y_true)
    print(f"  [Float32]              Top-1={m_f32['top1_pct']:6.2f}% | F1={m_f32['f1_macro_pct']:6.2f}% | ECE={m_f32['ece_pct']:5.2f}%")

    rows = [{
        "model": model_name,
        "resolution": res,
        "strategy": "Float32",
        **m_f32,
        "gap_vs_f32_pp": 0.0,
        "espdl_kb": round(os.path.getsize(onnx_path) / 1024.0, 1),
        "elapsed_s": 0.0,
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

    def run_strategy(strat_name, setting, disp=None):
        t0 = time.time()
        espdl_path = os.path.join(model_out, f"{model_name}_{strat_name}.espdl")
        qg = espdl_quantize_onnx(
            onnx_import_file=onnx_path,
            espdl_export_file=espdl_path,
            calib_dataloader=calib_tensors,
            calib_steps=len(calib_tensors),
            input_shape=[1, 3, res, res],
            inputs=None,
            target="esp32s3",
            num_of_bits=8,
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
        sz_kb = round(os.path.getsize(espdl_path) / 1024.0, 1)
        gap = round(m["top1_pct"] - m_f32["top1_pct"], 2)
        print(
            f"  [{strat_name:22s}] Top-1={m['top1_pct']:6.2f}% ({gap:+6.2f} pp) | "
            f"F1={m['f1_macro_pct']:6.2f}% | ECE={m['ece_pct']:5.2f}% | MAE={m['mae_vs_f32']:.4f} | {sz_kb:.1f} KB | {dt:.1f}s"
        )
        rows.append({
            "model": model_name,
            "resolution": res,
            "strategy": strat_name,
            **m,
            "gap_vs_f32_pp": gap,
            "espdl_kb": sz_kb,
            "elapsed_s": dt,
            "artifact": espdl_path,
        })
        return qg

    # 2) PTQ_INT8_MinMax
    s_mm = QuantizationSettingFactory.espdl_setting()
    s_mm.quantize_activation_setting.calib_algorithm = "minmax"
    run_strategy("PTQ_INT8_MinMax", s_mm)

    # 3) PTQ_INT8_KL (default esp-ppq)
    s_kl = QuantizationSettingFactory.espdl_setting()
    s_kl.quantize_activation_setting.calib_algorithm = "kl"
    q_kl = run_strategy("PTQ_INT8_KL", s_kl)

    # 4) PTQ_INT8_MSE
    s_mse = QuantizationSettingFactory.espdl_setting()
    s_mse.quantize_activation_setting.calib_algorithm = "mse"
    run_strategy("PTQ_INT8_MSE", s_mse)

    # 5) PTQ_INT8_Equalization
    s_eq = QuantizationSettingFactory.espdl_setting()
    s_eq.equalization = True
    run_strategy("PTQ_INT8_Equalization", s_eq)

    # Ranqueamento SNR por camada a partir do grafo KL (referencia padrao esp-ppq)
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

    # 6) PTQ_Mixed_INT16_Top4
    plat16 = get_target_platform("esp32s3", 16)
    top4 = [k for k, _ in snr_list[:4]]
    s_m4 = QuantizationSettingFactory.espdl_setting()
    run_strategy("PTQ_Mixed_INT16_Top4", s_m4, disp={op: plat16 for op in top4})

    # 7) PTQ_Mixed_INT16_Top8
    top8 = [k for k, _ in snr_list[:8]]
    s_m8 = QuantizationSettingFactory.espdl_setting()
    run_strategy("PTQ_Mixed_INT16_Top8", s_m8, disp={op: plat16 for op in top8})

    return rows, {model_name: snr_list[:10]}


def generate_plots(results, snr_by_model, out_dir):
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
            if rec:
                acc_mat[i, j] = rec["top1_pct"]
                gap_mat[i, j] = rec["gap_vs_f32_pp"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(max(10, 1.45 * len(strategies)), max(4.8, 1.6 * len(models) + 2.2)))

    im1 = ax1.imshow(acc_mat, cmap="YlGn", aspect="auto", vmin=0, vmax=100)
    ax1.set_xticks(range(len(strategies)))
    ax1.set_xticklabels(strategies, rotation=20, ha="right", fontsize=8.5)
    ax1.set_yticks(range(len(models)))
    ax1.set_yticklabels(models, fontsize=9)
    ax1.set_title("Benchmark v12 — Acurácia Top-1 (%) por Modelo × Estratégia de Quantização", fontweight="bold")
    for i in range(len(models)):
        for j in range(len(strategies)):
            if not np.isnan(acc_mat[i, j]):
                ax1.text(j, i, f"{acc_mat[i, j]:.1f}%", ha="center", va="center", fontsize=8.5, fontweight="bold")
    fig.colorbar(im1, ax=ax1, fraction=0.025, pad=0.02)

    im2 = ax2.imshow(gap_mat, cmap="RdYlGn", aspect="auto", vmin=-40, vmax=2)
    ax2.set_xticks(range(len(strategies)))
    ax2.set_xticklabels(strategies, rotation=20, ha="right", fontsize=8.5)
    ax2.set_yticks(range(len(models)))
    ax2.set_yticklabels(models, fontsize=9)
    ax2.set_title("Gap vs. Float32 (pp) — Quanto mais próximo de 0, melhor", fontweight="bold")
    for i in range(len(models)):
        for j in range(len(strategies)):
            if not np.isnan(gap_mat[i, j]):
                ax2.text(j, i, f"{gap_mat[i, j]:+.1f}", ha="center", va="center", fontsize=8.5, fontweight="bold")
    fig.colorbar(im2, ax=ax2, fraction=0.025, pad=0.02)

    plt.tight_layout()
    heatmap_path = os.path.join(out_dir, "fig_v12_quant_heatmap.png")
    fig.savefig(heatmap_path, dpi=150)
    plt.close(fig)

    # Top-10 SNR por modelo
    n_m = len(snr_by_model)
    fig, axes = plt.subplots(1, n_m, figsize=(5.8 * n_m, 4.8), squeeze=False)
    for col, (m_name, snr_top10) in enumerate(snr_by_model.items()):
        ax = axes[0, col]
        ops = [k for k, _ in snr_top10][::-1]
        vals = [v for _, v in snr_top10][::-1]
        ax.barh(ops, vals, color="#d84315")
        ax.set_xlabel("Noise:Signal Power Ratio (%)")
        ax.set_title(f"Top-10 Camadas por SNR\n{m_name}", fontsize=10, fontweight="bold")
        ax.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    snr_path = os.path.join(out_dir, "fig_v12_quant_snr_top10.png")
    fig.savefig(snr_path, dpi=150)
    plt.close(fig)
    print(f"[PLOT] Gráficos salvos em: {heatmap_path} e {snr_path}")


def write_markdown_report(results, snr_by_model, out_dir):
    lines = [
        "# Benchmark de Estratégias de Quantização `ESP-DL` — Geração `v12`",
        "",
        f"**Data:** `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`  ",
        "**Ferramenta:** [`scripts/espdl/benchmark_quant_strategies_v12.py`](../../scripts/espdl/benchmark_quant_strategies_v12.py) (`esp-ppq`, `target=esp32s3`)",
        "",
        "## 1. Resultados Consolidados (`Modelo × Estratégia`)",
        "",
        "| Modelo | Res. | Estratégia | Top-1 (%) | F1-Macro (%) | Gap vs F32 (pp) | ECE (%) | Pior Classe (Recall) | MAE vs F32 | Match vs F32 (%) | Tamanho (KB) |",
        "| :--- | :-: | :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: |",
    ]
    for r in results:
        lines.append(
            f"| `{r['model']}` | `{r['resolution']}` | `{r['strategy']}` | **`{r['top1_pct']:.2f}%`** | "
            f"`{r['f1_macro_pct']:.2f}%` | `{r['gap_vs_f32_pp']:+.2f}` | `{r['ece_pct']:.2f}%` | "
            f"`{r['worst_class']} ({r['worst_recall_pct']:.1f}%)` | `{r['mae_vs_f32']:.4f}` | "
            f"`{r['match_vs_f32_pct']:.2f}%` | `{r['espdl_kb']:.1f}` |"
        )

    lines += ["", "## 2. Melhor Estratégia `.espdl` Recomendada por Modelo", ""]
    by_model = {}
    for r in results:
        if r["strategy"] != "Float32":
            by_model.setdefault(r["model"], []).append(r)
    for m_name, cand in by_model.items():
        best = max(cand, key=lambda x: (x["top1_pct"], x["f1_macro_pct"], -x["mae_vs_f32"]))
        lines.append(
            f"- **`{m_name}`:** `{best['strategy']}` — **`{best['top1_pct']:.2f}%`** Top-1 "
            f"(`{best['gap_vs_f32_pp']:+.2f} pp` vs Float32), `F1 = {best['f1_macro_pct']:.2f}%`, "
            f"`ECE = {best['ece_pct']:.2f}%`, `{best['espdl_kb']:.1f} KB`."
        )

    lines += [
        "",
        "## 3. Gráficos Gerados",
        "",
        "![Heatmap de Estratégias de Quantização v12](fig_v12_quant_heatmap.png)",
        "",
        "![Top-10 Camadas por SNR](fig_v12_quant_snr_top10.png)",
        "",
        "## 4. Top-10 Camadas Mais Sensíveis (`SNR`) por Modelo",
        "",
    ]
    for m_name, snr_top10 in snr_by_model.items():
        lines.append(f"### `{m_name}`")
        lines.append("")
        lines.append("| Rank | Operador ONNX | SNR (%) |")
        lines.append("| :-: | :--- | :---: |")
        for idx, (op, val) in enumerate(snr_top10, 1):
            lines.append(f"| {idx} | `{op}` | `{val:.3f}%` |")
        lines.append("")

    md_path = os.path.join(out_dir, "RELATORIO_ESTRATEGIAS_QUANTIZACAO_V12.md")
    with open(md_path, "w", encoding="utf-8") as fp:
        fp.write("\n".join(lines) + "\n")
    print(f"[REPORT] Relatório salvo em: {md_path}")


def main():
    ap = argparse.ArgumentParser(description="Benchmark de estratégias PTQ esp-ppq para v12")
    ap.add_argument("--models-dir", default="", help="Diretório contendo arquivos *_f32.onnx")
    ap.add_argument("--onnx", default="", help="Arquivo ONNX único para teste")
    ap.add_argument("--d1-root", default="/datasets/d1")
    ap.add_argument("--out-dir", default="docs/05_testes_de_desempenho/v12_quant_benchmark")
    ap.add_argument("--calib-per-class", type=int, default=20)
    ap.add_argument("--val-per-class", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--plot-only", action="store_true", help="Gera apenas os PNGs a partir de quant_benchmark_results.json")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    json_path = os.path.join(args.out_dir, "quant_benchmark_results.json")

    if args.plot_only:
        payload = json.load(open(json_path, encoding="utf-8"))
        generate_plots(payload["results"], payload["snr_by_model"], args.out_dir)
        return

    onnx_files = []
    if args.onnx:
        onnx_files = [args.onnx]
    elif args.models_dir:
        onnx_files = sorted(glob.glob(os.path.join(args.models_dir, "**", "*_f32.onnx"), recursive=True))
    if not onnx_files:
        raise SystemExit("Nenhum arquivo *_f32.onnx encontrado! Use --onnx ou --models-dir.")

    all_rows = []
    all_snr = {}
    for ox in onnx_files:
        rows, snr_m = run_benchmark_for_model(ox, args.d1_root, args.out_dir, args.calib_per_class, args.val_per_class, args.seed)
        all_rows.extend(rows)
        all_snr.update(snr_m)

    csv_path = os.path.join(args.out_dir, "quant_benchmark_results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    with open(json_path, "w", encoding="utf-8") as fp:
        json.dump({"timestamp": datetime.now().isoformat(), "results": all_rows, "snr_by_model": all_snr}, fp, indent=2)

    write_markdown_report(all_rows, all_snr, args.out_dir)
    try:
        generate_plots(all_rows, all_snr, args.out_dir)
    except ImportError:
        print("[AVISO] matplotlib não disponível neste container. Gere os gráficos no host com:")
        print(f"        .venv/bin/python scripts/espdl/benchmark_quant_strategies_v12.py --out-dir {args.out_dir} --plot-only")


if __name__ == "__main__":
    main()
