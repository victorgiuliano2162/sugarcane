#!/usr/bin/env python3
"""
Gerador consolidado dos 10 novos conjuntos de gráficos analíticos (11 PNGs)
+ CSV de auditoria de paridade PC <-> ESP32-S3 + índice Markdown.

Consome exclusivamente dados reais já acumulados no repositório e o dataset local D1,
sem alterar nem sobrescrever gráficos existentes.

Uso:
    .venv/bin/python scripts/generate_research_analytics_charts.py
    .venv/bin/python scripts/generate_research_analytics_charts.py \
        --out-dir docs/05_testes_de_desempenho/graficos_analiticos_pesquisa \
        --d1-root "/home/victor/Documents/datasets/Sugarcane Plant Diseases Dataset/Sugarcane_leafs"
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import re
import statistics
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from PIL import Image
from scipy.ndimage import gaussian_filter


# -----------------------------------------------------------------------------
# Configuração editorial acessível a daltonismo (Tol / Okabe-Ito)
# -----------------------------------------------------------------------------
BLUE = "#0077BB"
CYAN = "#33BBEE"
TEAL = "#009988"
ORANGE = "#EE7733"
RED = "#CC3311"
MAGENTA = "#EE3377"
PURPLE = "#6B46C1"
GREY = "#666666"
LIGHT_GREY = "#CBD5E0"
DARK = "#1A202C"

CLASS_V11_COLORS = {
    "BacterialBlights": BLUE,
    "Healthy": TEAL,
    "Mosaic": MAGENTA,
    "RedRot": RED,
    "Rust": ORANGE,
    "Yellow": "#CCAA00",
}

CLASSES_V11 = ["BacterialBlights", "Healthy", "Mosaic", "RedRot", "Rust", "Yellow"]

MODEL_SPECS = [
    ("01", "v11_01_a035_r192_P1", "α=0.35@192", "01_mobilenetv2_a035_192x192_boxavg_4stage_cleancooldown_qat_ce_int8", "01_model_mbnet_a035_r192_int8.tflite", 192),
    ("02", "v11_02_a050_r192_P1", "α=0.50@192", "02_mobilenetv2_a050_192x192_boxavg_4stage_cleancooldown_qat_ce_int8", "02_model_mbnet_a050_r192_int8.tflite", 192),
    ("03", "v11_03_a075_r192_P1", "α=0.75@192", "03_mobilenetv2_a075_192x192_boxavg_4stage_cleancooldown_qat_ce_int8", "03_model_mbnet_a075_r192_int8.tflite", 192),
    ("04", "v11_04_a035_r224_P1", "α=0.35@224", "04_mobilenetv2_a035_224x224_boxavg_4stage_cleancooldown_qat_ce_int8", "04_model_mbnet_a035_r224_int8.tflite", 224),
    ("05", "v11_05_a050_r224_P1", "α=0.50@224", "05_mobilenetv2_a050_224x224_boxavg_4stage_cleancooldown_qat_ce_int8", "05_model_mbnet_a050_r224_int8.tflite", 224),
    ("06", "v11_06_a075_r224_P1", "α=0.75@224", "06_mobilenetv2_a075_224x224_boxavg_4stage_cleancooldown_qat_ce_int8", "06_model_mbnet_a075_r224_int8.tflite", 224),
]

DPI = 240
REPO_ROOT = Path(__file__).resolve().parent.parent


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#4A5568",
        "axes.linewidth": 0.9,
        "grid.linestyle": "--",
        "grid.alpha": 0.35,
        "grid.color": "#A0AEC0",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": DPI,
    })


def style_ax(ax: plt.Axes, grid_axis: str = "both") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, linestyle="--", alpha=0.35, color="#A0AEC0")


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def parse_probs(raw: str) -> dict[str, float]:
    if not raw:
        return {}
    data = json.loads(raw)
    if isinstance(data, list):
        return {str(d["label"]): float(d["score"]) for d in data if "label" in d and "score" in d}
    if isinstance(data, dict):
        return {str(k): float(v) for k, v in data.items()}
    return {}


def shannon_entropy_bits(probs: dict[str, float]) -> float:
    h = 0.0
    for p in probs.values():
        if p > 1e-12:
            h -= p * math.log2(p)
    return h


def compute_ece_bins(confs: np.ndarray, corrects: np.ndarray, n_bins: int = 10):
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_centers, bin_accs, bin_confs, bin_counts = [], [], [], []
    n = len(confs)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (confs >= lo) & (confs <= hi)
        else:
            mask = (confs >= lo) & (confs < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        acc = float(corrects[mask].mean())
        conf = float(confs[mask].mean())
        ece += (cnt / n) * abs(acc - conf)
        bin_centers.append(0.5 * (lo + hi))
        bin_accs.append(acc)
        bin_confs.append(conf)
        bin_counts.append(cnt)
    return ece * 100.0, np.array(bin_centers), np.array(bin_accs), np.array(bin_confs), np.array(bin_counts)


def compute_roc_auroc(pos_scores: np.ndarray, neg_scores: np.ndarray):
    """Curva ROC e AUROC trapezoidal em NumPy puro (maior escore = in-distribution)."""
    scores = np.concatenate([pos_scores, neg_scores])
    labels = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores))])
    order = np.argsort(-scores, kind="mergesort")
    scores_sorted = scores[order]
    labels_sorted = labels[order]

    # Agrupar empates para ROC exata
    distinct_idx = np.where(np.diff(scores_sorted))[0]
    thresh_idxs = np.r_[distinct_idx, labels_sorted.size - 1]
    tps = np.cumsum(labels_sorted)[thresh_idxs]
    fps = (1 + thresh_idxs) - tps

    tps = np.r_[0, tps]
    fps = np.r_[0, fps]
    fpr = fps / float(fps[-1]) if fps[-1] > 0 else np.zeros_like(fps, dtype=float)
    tpr = tps / float(tps[-1]) if tps[-1] > 0 else np.zeros_like(tps, dtype=float)
    auroc = float(np.trapezoid(tpr, fpr))
    return fpr, tpr, auroc


def load_v11_all() -> dict[str, list[dict[str, Any]]]:
    data_dir = REPO_ROOT / "docs" / "05_testes_de_desempenho" / "dados"
    out: dict[str, list[dict[str, Any]]] = {}
    for _, stem, _, _, _, _ in MODEL_SPECS:
        rows_raw = load_csv(data_dir / f"{stem}.csv")
        parsed: list[dict[str, Any]] = []
        for r in rows_raw:
            probs = parse_probs(r.get("todas_probabilidades", ""))
            y_true = r["classe_esperada"].strip()
            p_true = probs.get(y_true, math.nan) if y_true and probs else math.nan
            if not math.isnan(p_true) and probs:
                others = [v for k, v in probs.items() if k != y_true]
                margin = p_true - (max(others) if others else 0.0)
            else:
                margin = math.nan
            parsed.append({
                "bloco": r["bloco"].strip(),
                "subpasta_classe": r["subpasta_classe"].strip(),
                "arquivo": r["arquivo"].strip(),
                "classe_esperada": y_true,
                "classe_predita": r["classe_predita"].strip(),
                "top2_predita": r["top2_predita"].strip(),
                "confianca": float(r["confianca"]),
                "entropia_shannon": float(r["entropia_shannon"]),
                "correto_top1": int(float(r["correto_top1"])),
                "correto_top2": int(float(r["correto_top2"])),
                "decode_ms": float(r["decode_ms"]),
                "inferencia_ms": float(r["inferencia_ms"]),
                "total_dev_ms": float(r["total_dev_ms"]),
                "incremental_ms": float(r["incremental_ms"]),
                "rtt_ms": float(r["rtt_ms"]),
                "chip_temp_c": float(r["chip_temp_c"]),
                "model_bytes": int(float(r["model_bytes"])),
                "arena_used_bytes": int(float(r["arena_used_bytes"])),
                "sram_scratch_bytes": int(float(r["sram_scratch_bytes"])),
                "worker_scratch_bytes": int(float(r["worker_scratch_bytes"])),
                "worker_scratch_in_sram": str(r["worker_scratch_in_sram"]).strip().lower() == "true",
                "psram_free_bytes": int(float(r["psram_free_bytes"])),
                "sram_free_bytes": int(float(r["sram_free_bytes"])),
                "sram_min_free_bytes": int(float(r["sram_min_free_bytes"])),
                "probs": probs,
                "prob_true": p_true,
                "margin": margin,
            })
        out[stem] = parsed
    return out


# -----------------------------------------------------------------------------
# Gráfico 01: Curva Accuracy-Coverage (Rejeição Seletiva) + Reliability Diagram
# -----------------------------------------------------------------------------
def chart_01_selective_and_calibration(v11_data: dict[str, list[dict[str, Any]]], out_path: Path) -> dict[str, Any]:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4))

    models = [
        ("v11_01_a035_r192_P1", "α=0.35@192", BLUE),
        ("v11_04_a035_r224_P1", "α=0.35@224", TEAL),
    ]
    summary: dict[str, Any] = {}

    coverages = np.linspace(0.30, 1.00, 71)
    for stem, label, color in models:
        d1 = [r for r in v11_data[stem] if r["bloco"] == "D1"]
        confs = np.array([r["confianca"] for r in d1])
        ents = np.array([r["entropia_shannon"] for r in d1])
        corrs = np.array([r["correto_top1"] for r in d1], dtype=float)

        ord_conf = np.argsort(-confs, kind="mergesort")
        ord_ent = np.argsort(ents, kind="mergesort")

        acc_conf = [100.0 * corrs[ord_conf[:max(1, int(round(c * len(d1))))]].mean() for c in coverages]
        acc_ent = [100.0 * corrs[ord_ent[:max(1, int(round(c * len(d1))))]].mean() for c in coverages]

        ax1.plot(coverages * 100.0, acc_conf, color=color, linewidth=2.2, label=f"{label} — Confiança max")
        ax1.plot(coverages * 100.0, acc_ent, color=color, linewidth=1.6, linestyle="--", alpha=0.85, label=f"{label} — Entropia H")

        model_pts = {}
        for thr, marker, dx, dy, ha in [
            (0.80, "o", -9.5 if "192" in stem else 5.2, -1.7 if "192" in stem else -0.1, "left" if "192" in stem else "right"),
            (0.90, "s", -10.5 if "192" in stem else 0.0, -1.8 if "192" in stem else 1.05, "left" if "192" in stem else "center"),
        ]:
            m = confs >= thr
            cov = 100.0 * m.mean()
            acc = 100.0 * corrs[m].mean()
            model_pts[f"thr_{thr:.2f}"] = {"coverage_pct": cov, "accuracy_pct": acc, "n": int(m.sum())}
            ax1.scatter([cov], [acc], color=color, s=58, marker=marker, edgecolor="white", linewidth=0.9, zorder=5)
            ax1.annotate(
                f"≥{thr:.2f}\n({cov:.1f}%, {acc:.1f}%)",
                xy=(cov, acc),
                xytext=(cov + dx, acc + dy),
                fontsize=7.3,
                ha=ha,
                va="center",
                color=color,
                fontweight="bold",
                bbox={"boxstyle": "round,pad=0.14", "fc": "white", "ec": "none", "alpha": 0.80},
                arrowprops={"arrowstyle": "-", "color": color, "lw": 0.8, "alpha": 0.7},
            )
        summary[label] = {"d1_acc_pct": 100.0 * corrs.mean(), **model_pts}

    ax1.set_xlim(28, 102)
    ax1.set_ylim(85.5, 100.6)
    ax1.invert_xaxis()
    ax1.set_xlabel("Cobertura Mantida (% das amostras aceitas, 100% → 30%)")
    ax1.set_ylabel("Acurácia Seletiva Top-1 em D1 (%)")
    ax1.set_title("A) Curva Accuracy–Coverage em D1 (Rejeição Seletiva)")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=7.6)
    style_ax(ax1)

    # Painel B: Reliability Diagram (D1 vs D2_B1)
    ax2.plot([0, 1], [0, 1], color=DARK, linestyle=":", linewidth=1.4, label="Calibração perfeita (y = x)", zorder=1)
    for stem, label, color_d1, color_d2 in [
        ("v11_01_a035_r192_P1", "α=0.35@192", BLUE, ORANGE),
        ("v11_04_a035_r224_P1", "α=0.35@224", TEAL, RED),
    ]:
        for bloco, col, ls, mk, tag in [
            ("D1", color_d1, "-", "o", "D1 (Domínio)"),
            ("D2_B1", color_d2, "--", "^", "D2_B1 (Shift)"),
        ]:
            rows = [r for r in v11_data[stem] if r["bloco"] == bloco]
            confs = np.array([r["confianca"] for r in rows])
            corrs = np.array([r["correto_top1"] for r in rows], dtype=float)
            ece_pct, _, bin_accs, bin_confs, bin_counts = compute_ece_bins(confs, corrs, n_bins=10)
            summary[label][f"ece_{bloco}_pct"] = ece_pct
            summary[label][f"acc_{bloco}_pct"] = 100.0 * corrs.mean()
            summary[label][f"conf_{bloco}_pct"] = 100.0 * confs.mean()

            keep = bin_counts >= 3
            ax2.plot(bin_confs[keep], bin_accs[keep], color=col, linestyle=ls, linewidth=1.8, alpha=0.9,
                     label=f"{label} — {tag} (ECE={ece_pct:.2f}%)")
            ax2.scatter(bin_confs[keep], bin_accs[keep], s=22 + 5.5 * np.sqrt(bin_counts[keep]),
                        color=col, marker=mk, edgecolor="white", linewidth=0.6, alpha=0.9, zorder=4)

    ax2.fill_between([0.3, 1.0], [0.0, 0.0], [0.3, 1.0], color="#FED7D7", alpha=0.18, zorder=0)
    ax2.text(0.73, 0.06, "Região de superconfiança\n(Confiança >> Acerto)", fontsize=7.8, color=RED, ha="center", fontweight="bold")
    ax2.set_xlim(0.0, 1.02)
    ax2.set_ylim(0.0, 1.02)
    ax2.set_xlabel("Confiança Média Predita por Bin (10 bins, n ≥ 3)")
    ax2.set_ylabel("Acurácia Empírica Observada")
    ax2.set_title("B) Reliability Diagram: Domínio Nativo vs. Shift (D2_B1)")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.4)
    style_ax(ax2)

    fig.suptitle("Rejeição Seletiva e Calibração Probabilística em Silício Real (ESP32-S3, v11)", fontweight="bold", fontsize=12.5, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return summary


# -----------------------------------------------------------------------------
# Gráfico 02: Curvas ROC de Detecção OOD Desagregadas por Regime
# -----------------------------------------------------------------------------
def chart_02_roc_ood_regimes(v11_data: dict[str, list[dict[str, Any]]], out_path: Path) -> dict[str, Any]:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), gridspec_kw={"width_ratios": [1.0, 1.22]})

    # Painel A: Curvas ROC para o campeão v11_01
    champ = v11_data["v11_01_a035_r192_P1"]
    ood = [r for r in champ if r["bloco"] == "D2_B3"]
    d1 = [r for r in champ if r["bloco"] == "D1"]
    d3 = [r for r in champ if r["bloco"] == "D3"]
    d2b1 = [r for r in champ if r["bloco"] == "D2_B1"]
    mix = d1 + d2b1

    curves = [
        ("D3 vs OOD (-Entropia)", d3, "ent", TEAL, "-"),
        ("D1 vs OOD (-Entropia)", d1, "ent", BLUE, "-"),
        ("D1 vs OOD (Confiança)", d1, "conf", CYAN, "--"),
        ("Mistura D1+D2_B1 vs OOD (Conf.)", mix, "conf", GREY, "-."),
        ("D2_B1 vs OOD (-Entropia)", d2b1, "ent", RED, "-"),
    ]

    summary: dict[str, Any] = {"champ_roc": {}, "all_models": {}}
    ax1.plot([0, 1], [0, 1], color="#A0AEC0", linestyle=":", linewidth=1.3, label="Acaso (AUROC = 50.0%)")
    for lbl, pos_rows, mode, col, ls in curves:
        if mode == "ent":
            p_sc = np.array([-r["entropia_shannon"] for r in pos_rows])
            n_sc = np.array([-r["entropia_shannon"] for r in ood])
        else:
            p_sc = np.array([r["confianca"] for r in pos_rows])
            n_sc = np.array([r["confianca"] for r in ood])
        fpr, tpr, auc = compute_roc_auroc(p_sc, n_sc)
        summary["champ_roc"][lbl] = auc * 100.0
        ax1.plot(fpr, tpr, color=col, linestyle=ls, linewidth=2.0, label=f"{lbl} ({auc*100:.1f}%)")

    ax1.set_xlim(-0.01, 1.01)
    ax1.set_ylim(-0.01, 1.02)
    ax1.set_xlabel("Taxa de Falsos Positivos — OOD aceito como válido (FPR)")
    ax1.set_ylabel("Taxa de Verdadeiros Positivos — ID aceito (TPR)")
    ax1.set_title("A) Curvas ROC por Regime — α=0.35@192 (Negativo: D2_B3 OOD, n=90)")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=7.5)
    style_ax(ax1)

    # Painel B: Barras agrupadas nos 6 modelos v11
    labels = []
    v_d1_ent, v_d1_conf, v_mix, v_d2b1 = [], [], [], []
    for _, stem, short, _, _, _ in MODEL_SPECS:
        rows = v11_data[stem]
        ood_m = [r for r in rows if r["bloco"] == "D2_B3"]
        d1_m = [r for r in rows if r["bloco"] == "D1"]
        d2b1_m = [r for r in rows if r["bloco"] == "D2_B1"]
        mix_m = d1_m + d2b1_m

        _, _, auc_d1_ent = compute_roc_auroc(
            np.array([-r["entropia_shannon"] for r in d1_m]),
            np.array([-r["entropia_shannon"] for r in ood_m]),
        )
        _, _, auc_d1_conf = compute_roc_auroc(
            np.array([r["confianca"] for r in d1_m]),
            np.array([r["confianca"] for r in ood_m]),
        )
        _, _, auc_mix = compute_roc_auroc(
            np.array([r["confianca"] for r in mix_m]),
            np.array([r["confianca"] for r in ood_m]),
        )
        _, _, auc_d2b1 = compute_roc_auroc(
            np.array([-r["entropia_shannon"] for r in d2b1_m]),
            np.array([-r["entropia_shannon"] for r in ood_m]),
        )
        labels.append(short)
        v_d1_ent.append(auc_d1_ent * 100.0)
        v_d1_conf.append(auc_d1_conf * 100.0)
        v_mix.append(auc_mix * 100.0)
        v_d2b1.append(auc_d2b1 * 100.0)
        summary["all_models"][short] = {
            "d1_ent": auc_d1_ent * 100.0,
            "d1_conf": auc_d1_conf * 100.0,
            "mix_conf": auc_mix * 100.0,
            "d2b1_ent": auc_d2b1 * 100.0,
        }

    x = np.arange(len(labels))
    w = 0.20
    series = [
        (v_d1_ent, BLUE, "D1 vs OOD (-Entropia)"),
        (v_d1_conf, CYAN, "D1 vs OOD (Confiança)"),
        (v_mix, GREY, "Mistura Benchmark 09"),
        (v_d2b1, RED, "D2_B1 vs OOD (-Entropia)"),
    ]
    for idx, (vals, col, lbl) in enumerate(series):
        bars = ax2.bar(x + (idx - 1.5) * w, vals, width=w, color=col, edgecolor="white", linewidth=0.5, label=lbl)
        for b in bars:
            hv = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2.0, hv + 1.0, f"{hv:.0f}", ha="center", va="bottom", fontsize=6.4, color=DARK)

    ax2.axhline(50.0, color="#718096", linestyle=":", linewidth=1.2)
    ax2.text(
        -0.46, 51.6, "Acaso (50%)", fontsize=6.9, color="#4A5568", ha="left", va="bottom",
        bbox={"boxstyle": "round,pad=0.14", "fc": "white", "ec": "#CBD5E0", "alpha": 0.9, "lw": 0.6},
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylim(25, 102)
    ax2.set_ylabel("AUROC (%)")
    ax2.set_title("B) AUROC OOD Desagregado nos 6 Modelos v11")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2, frameon=True, fontsize=7.8)
    style_ax(ax2, grid_axis="y")

    fig.suptitle("Decomposição da Detecção OOD: Por que o AUROC Global Mascara Dois Regimes", fontweight="bold", fontsize=12.5, y=0.99)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return summary


# -----------------------------------------------------------------------------
# Gráfico 03: Heatmap Cross-Domain e Afinidade Sintomatológica (11 x 6)
# -----------------------------------------------------------------------------
def chart_03_cross_domain_heatmap(v11_data: dict[str, list[dict[str, Any]]], out_path: Path) -> dict[str, Any]:
    row_order = [
        ("D2_B1", "Healthy Leaves", "Healthy"),
        ("D2_B1", "BrownRust", "Rust"),
        ("D2_B1", "Viral Disease", "Mosaic"),
        ("D2_B1", "Yellow Leaf", "Yellow"),
        ("D2_B2", "Banded Chlorosis", None),
        ("D2_B2", "Brown Spot", None),
        ("D2_B2", "Grassy shoot", None),
        ("D2_B2", "Pokkah Boeng", None),
        ("D2_B3", "Dried Leaves", None),
        ("D2_B3", "Sett Rot", None),
        ("D2_B3", "smut", None),
    ]
    row_labels = [
        f"[B1] {sub} → {exp}" if exp else f"[{b.replace('D2_', '')}] {sub}"
        for b, sub, exp in row_order
    ]

    cmap = LinearSegmentedColormap.from_list("tol_blue", ["#F7FAFC", "#B8E1F4", "#33BBEE", "#0077BB", "#003B66"])
    fig, axes = plt.subplots(1, 2, figsize=(15.4, 7.6), sharey=True)
    summary: dict[str, Any] = {}

    for ax, (stem, short) in zip(axes, [("v11_01_a035_r192_P1", "α=0.35 @ 192×192"), ("v11_04_a035_r224_P1", "α=0.35 @ 224×224")]):
        rows = [r for r in v11_data[stem] if r["bloco"] in ("D2_B1", "D2_B2", "D2_B3")]
        counts = np.zeros((len(row_order), len(CLASSES_V11)), dtype=int)
        for ri, (bloco, sub, _) in enumerate(row_order):
            sub_rows = [r for r in rows if r["bloco"] == bloco and r["subpasta_classe"] == sub]
            for r in sub_rows:
                ci = CLASSES_V11.index(r["classe_predita"])
                counts[ri, ci] += 1

        row_sums = counts.sum(axis=1, keepdims=True)
        pct = np.divide(counts * 100.0, row_sums, out=np.zeros_like(counts, dtype=float), where=row_sums > 0)

        im = ax.imshow(pct, cmap=cmap, vmin=0, vmax=100, aspect="auto")
        for ri in range(len(row_order)):
            for ci in range(len(CLASSES_V11)):
                val = pct[ri, ci]
                cnt = counts[ri, ci]
                if cnt == 0:
                    ax.text(ci, ri, "0%", ha="center", va="center", fontsize=6.9, color="#A0AEC0")
                else:
                    txt_col = "white" if val >= 52 else DARK
                    ax.text(ci, ri, f"{val:.0f}%\n({cnt})", ha="center", va="center", fontsize=6.9, color=txt_col, fontweight="bold" if val >= 30 else "normal")

        # Separadores horizontais de blocos B1 | B2 | B3
        ax.axhline(3.5, color=DARK, linewidth=2.0)
        ax.axhline(7.5, color=DARK, linewidth=2.0)

        # Destaca as 4 células esperadas de D2_B1
        for ri, (bloco, _, exp) in enumerate(row_order):
            if exp is not None:
                ci = CLASSES_V11.index(exp)
                rect = patches.Rectangle((ci - 0.48, ri - 0.48), 0.96, 0.96, linewidth=2.1, edgecolor=TEAL, facecolor="none", linestyle="--", zorder=4)
                ax.add_patch(rect)

        # Destaca a coluna RedRot ("atrator" fora do domínio)
        redrot_ci = CLASSES_V11.index("RedRot")
        rect_rr = patches.Rectangle((redrot_ci - 0.5, -0.5), 1.0, len(row_order), linewidth=2.2, edgecolor=RED, facecolor="none", zorder=3)
        ax.add_patch(rect_rr)
        ax.text(redrot_ci, -0.68, "Atrator RedRot", color=RED, fontsize=7.6, fontweight="bold", ha="center", va="bottom")

        ax.set_xticks(range(len(CLASSES_V11)))
        ax.set_xticklabels(CLASSES_V11, rotation=24, ha="right", fontsize=8.4)
        ax.set_yticks(range(len(row_order)))
        ax.set_yticklabels(row_labels, fontsize=8.3)
        ax.set_title(f"{short} (n={len(rows)} imgs D2)", pad=18)
        ax.set_xlabel("Classe Predita pela MobileNetV2 v11 (6 classes)")

        # Estatísticas resumidas
        redrot_share = 100.0 * counts[:, redrot_ci].sum() / max(1, counts.sum())
        d2b1_correct = sum(counts[ri, CLASSES_V11.index(exp)] for ri, (_, _, exp) in enumerate(row_order) if exp)
        d2b1_total = sum(counts[ri].sum() for ri, (_, _, exp) in enumerate(row_order) if exp)
        mosaic_ci = CLASSES_V11.index("Mosaic")
        summary[stem] = {
            "d2b1_acc_pct": 100.0 * d2b1_correct / max(1, d2b1_total),
            "redrot_attractor_pct": redrot_share,
            "viral_to_mosaic_pct": float(pct[2, mosaic_ci]),
            "healthy_to_healthy_pct": float(pct[0, CLASSES_V11.index("Healthy")]),
        }

    # Barra de cores compartilhada
    fig.subplots_adjust(right=0.91, wspace=0.10, top=0.84, bottom=0.19)
    cax = fig.add_axes([0.925, 0.20, 0.015, 0.62])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Proporção da Linha Predita (%)")

    # Legenda de destaque fora dos heatmaps
    handles = [
        patches.Patch(facecolor="none", edgecolor=TEAL, linestyle="--", linewidth=2.0, label="Classe equivalente esperada em D2_B1"),
        patches.Patch(facecolor="none", edgecolor=RED, linewidth=2.2, label="Coluna 'atrator' RedRot (inexistente em D2)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=True, fontsize=8.4, bbox_to_anchor=(0.48, 0.02))
    fig.suptitle("Matriz Cross-Domain e Afinidade Sintomatológica: Dataset D2 (11 classes) × Taxonomia v11 (6 classes)", fontweight="bold", fontsize=12.6, y=0.96)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return summary


# -----------------------------------------------------------------------------
# Gráfico 04: Pareto em Silício Real (Estimado -> Medido) + Memória N16R8
# -----------------------------------------------------------------------------
def chart_04_pareto_and_memory_real(v11_data: dict[str, list[dict[str, Any]]], out_path: Path) -> dict[str, Any]:
    records = []
    for code, stem, short, subdir, _, res in MODEL_SPECS:
        rows = v11_data[stem]
        d1 = [r for r in rows if r["bloco"] == "D1"]
        acc_d1 = 100.0 * sum(r["correto_top1"] for r in d1) / len(d1)
        inf_real = statistics.mean(r["inferencia_ms"] for r in rows)
        dec_real = statistics.mean(r["decode_ms"] for r in rows)
        cyc_real = inf_real + dec_real
        arena_real_kb = rows[0]["arena_used_bytes"] / 1024.0
        model_kb = rows[0]["model_bytes"] / 1024.0
        sram_min_kb = min(r["sram_min_free_bytes"] for r in rows) / 1024.0
        sc1_kb = rows[0]["sram_scratch_bytes"] / 1024.0
        sc0_kb = rows[0]["worker_scratch_bytes"] / 1024.0

        with (REPO_ROOT / "models" / "v11" / subdir / "metrics_summary.json").open(encoding="utf-8") as f:
            ms = json.load(f)
        inf_est = float(ms["hw"]["esp32s3_latency_pure_ms"])
        arena_est_kb = float(ms["hw"]["recommended_arena_kb"])
        records.append({
            "code": code,
            "short": short,
            "res": res,
            "acc_d1": acc_d1,
            "inf_est": inf_est,
            "inf_real": inf_real,
            "dec_real": dec_real,
            "cyc_real": cyc_real,
            "arena_est_kb": arena_est_kb,
            "arena_real_kb": arena_real_kb,
            "model_kb": model_kb,
            "sram_min_kb": sram_min_kb,
            "sc1_kb": sc1_kb,
            "sc0_kb": sc0_kb,
        })

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 10.2))

    # A) Fronteira de Pareto Real em Silício (Estimado -> Inferência -> Ciclo Inf+Dec)
    ax = axes[0, 0]
    ax.axvspan(0, 550, color="#C6F6D5", alpha=0.32, zorder=0, label="Zona tempo real (≤ 550 ms)")
    ax.axvspan(550, 1000, color="#FEFCBF", alpha=0.28, zorder=0, label="Zona voo pairado (550–1000 ms)")
    ax.axvline(550, color=TEAL, linestyle="--", linewidth=1.1, alpha=0.8)

    # Offsets dedicados para zero sobreposição
    label_offsets = {
        "01": (-5, 0.45, "left"),
        "02": (18, -0.58, "left"),
        "03": (-18, -0.58, "right"),
        "04": (25, 0.35, "left"),
        "05": (25, 0.25, "left"),
        "06": (-15, 0.38, "right"),
    }
    pareto_codes = {"01", "04"}
    for rec in records:
        y = rec["acc_d1"]
        is_p = rec["code"] in pareto_codes
        col = TEAL if is_p else BLUE
        # Seta sutil da estimativa Colab para inferência real
        ax.annotate(
            "",
            xy=(rec["inf_real"], y),
            xytext=(rec["inf_est"], y),
            arrowprops={"arrowstyle": "->", "color": GREY, "lw": 0.9, "ls": ":", "alpha": 0.7},
            zorder=2,
        )
        ax.scatter([rec["inf_est"]], [y], marker="x", s=40, color=GREY, alpha=0.75, zorder=3)
        # Segmento inferência -> ciclo total (Inf + Decode)
        ax.plot([rec["inf_real"], rec["cyc_real"]], [y, y], color=col, linewidth=1.8, alpha=0.75, zorder=3)
        ax.scatter([rec["inf_real"]], [y], marker="o", s=95 if is_p else 70, color=col, edgecolor=DARK, linewidth=0.9, zorder=5)
        ax.scatter([rec["cyc_real"]], [y], marker="s", s=55, color=ORANGE, edgecolor=DARK, linewidth=0.7, zorder=4)

        dx, dy, ha = label_offsets[rec["code"]]
        tag = f"{rec['code']}: {rec['short']}\nInf={rec['inf_real']:.0f}ms | D1={y:.2f}%"
        ax.annotate(
            tag,
            xy=(rec["inf_real"], y),
            xytext=(rec["inf_real"] + dx, y + dy),
            fontsize=7.3,
            ha=ha,
            fontweight="bold" if is_p else "normal",
            color=TEAL if is_p else DARK,
            bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": col, "alpha": 0.88, "lw": 0.7},
            zorder=6,
        )

    # Curva da fronteira de Pareto (inferência pura)
    ax.plot([records[0]["inf_real"], records[3]["inf_real"]], [records[0]["acc_d1"], records[3]["acc_d1"]],
            color=TEAL, linestyle="-", linewidth=1.4, alpha=0.6, zorder=2)

    handles_a = [
        Line2D([0], [0], marker="x", color=GREY, ls=":", lw=1, markersize=6, label="Estimado Colab (Inf.)"),
        Line2D([0], [0], marker="o", color=TEAL, ls="None", markeredgecolor=DARK, markersize=8, label="Real ESP32-S3 (Inf. — Pareto)"),
        Line2D([0], [0], marker="o", color=BLUE, ls="None", markeredgecolor=DARK, markersize=7, label="Real ESP32-S3 (Inf. — Dominado)"),
        Line2D([0], [0], marker="s", color=ORANGE, ls="None", markeredgecolor=DARK, markersize=6.5, label="Real ESP32-S3 (Inf. + Decode)"),
    ]
    ax.legend(handles=handles_a, loc="lower right", frameon=True, framealpha=0.94, fontsize=7.2)
    ax.set_xlim(280, 1820)
    ax.set_ylim(85.6, 91.45)
    ax.set_xlabel("Latência (ms) — Estimativa Colab → Silício Real (ESP32-S3 @ 240 MHz)")
    ax.set_ylabel("Acurácia Top-1 em D1 no Silício (%)")
    ax.set_title("A) Fronteira de Pareto Real vs. Estimativa Teórica")
    style_ax(ax)

    # B) Teórico (Colab) vs Silício Real
    ax = axes[0, 1]
    x = np.arange(len(records))
    w = 0.26
    est_vals = [r["inf_est"] for r in records]
    inf_vals = [r["inf_real"] for r in records]
    cyc_vals = [r["cyc_real"] for r in records]
    ax.bar(x - w, est_vals, width=w, color=GREY, alpha=0.75, label="Inferência Estimada (Colab)")
    bars_inf = ax.bar(x, inf_vals, width=w, color=BLUE, label="Inferência Real (ESP32-S3)")
    ax.bar(x + w, cyc_vals, width=w, color=ORANGE, label="Ciclo Real (Inf + Decode JPEG)")

    for i, (bar, est, real) in enumerate(zip(bars_inf, est_vals, inf_vals)):
        delta_pct = (real - est) / est * 100.0
        col = RED if delta_pct > 5 else (TEAL if delta_pct < -5 else DARK)
        ax.text(bar.get_x() + bar.get_width() / 2.0, real + 28, f"{delta_pct:+.0f}%",
                ha="center", va="bottom", fontsize=7.0, color=col, fontweight="bold")

    ax.axhline(550, color=TEAL, linestyle="--", linewidth=1.1, alpha=0.8)
    ax.text(
        -0.48, 565, "550 ms", fontsize=7.0, color=TEAL, ha="left", va="bottom", fontweight="bold",
        bbox={"boxstyle": "round,pad=0.14", "fc": "white", "ec": TEAL, "alpha": 0.9, "lw": 0.6},
    )
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['code']}\n{r['short']}" for r in records], fontsize=8.0)
    ax.set_ylim(0, 1980)
    ax.set_ylabel("Latência (ms)")
    ax.set_title("B) Desvio Teórico vs. Silício (Inversão 02 vs 04)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.7)
    style_ax(ax, grid_axis="y")

    # C) Memória Flash & Tensor Arena PSRAM (real vs estimada)
    ax = axes[1, 0]
    w3 = 0.26
    ax.bar(x - w3, [r["model_kb"] for r in records], width=w3, color=CYAN, edgecolor=DARK, linewidth=0.5, label="Flash .tflite (Real, /storage 10 MB)")
    ax.bar(x, [r["arena_est_kb"] for r in records], width=w3, color=LIGHT_GREY, edgecolor=GREY, linewidth=0.6, label="Arena Estimada (Colab)")
    bars_ar = ax.bar(x + w3, [r["arena_real_kb"] for r in records], width=w3, color=PURPLE, edgecolor=DARK, linewidth=0.5, label="Arena Real Usada (PSRAM 8 MB)")
    for b in bars_ar:
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2.0, v + 40, f"{v:.0f}", ha="center", va="bottom", fontsize=6.9, color=PURPLE, fontweight="bold")

    ax.axhline(2432, color=RED, linestyle=":", linewidth=1.4, label="Teto Arena Reservado (2.432 KB)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['code']}\n{r['short']}" for r in records], fontsize=8.0)
    ax.set_ylim(0, 2780)
    ax.set_ylabel("Memória (KB)")
    ax.set_title("C) Ocupação Real de Flash e Tensor Arena na PSRAM")
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.4)
    style_ax(ax, grid_axis="y")

    # D) Orçamento de SRAM Interna (512 KB)
    ax = axes[1, 1]
    y_pos = np.arange(len(records))
    sc1 = np.array([r["sc1_kb"] for r in records])
    sc0 = np.array([r["sc0_kb"] for r in records])
    free_min = np.array([r["sram_min_kb"] for r in records])
    sys_used = 512.0 - sc1 - sc0 - free_min

    ax.barh(y_pos, sc1, color=BLUE, height=0.58, label="Scratch Core 1 (52 KB)")
    ax.barh(y_pos, sc0, left=sc1, color=CYAN, height=0.58, label="Scratch Worker Core 0 (50 KB)")
    ax.barh(y_pos, sys_used, left=sc1 + sc0, color="#CBD5E0", edgecolor=GREY, linewidth=0.4, height=0.58, label="Wi-Fi / LwIP / FreeRTOS / Heap")
    ax.barh(y_pos, free_min, left=sc1 + sc0 + sys_used, color=TEAL, height=0.58, label="SRAM Livre Mín. Medida (54,2 KB)")

    for i in range(len(records)):
        ax.text(sc1[i] + sc0[i] + sys_used[i] / 2.0, i, f"{sys_used[i]:.0f} KB", ha="center", va="center", fontsize=7.4, color=DARK)
        ax.text(512.0 - free_min[i] / 2.0, i, f"{free_min[i]:.1f}", ha="center", va="center", fontsize=7.0, color="white", fontweight="bold")

    ax.axvline(512, color=RED, linestyle=":", linewidth=1.3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{r['code']} {r['short']}" for r in records], fontsize=8.3)
    ax.invert_yaxis()
    ax.set_xlim(0, 545)
    ax.set_xlabel("SRAM Interna Total do ESP32-S3 (KB)")
    ax.set_title("D) Particionamento da SRAM Interna (100% Worker em SRAM)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=True, fontsize=7.4)
    style_ax(ax, grid_axis="x")

    fig.suptitle("Co-Design Pareto em Silício Real e Mapa de Memória — ESP32-S3 N16R8 (v11, P1)", fontweight="bold", fontsize=13.0, y=0.985)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return {"models": records}


# -----------------------------------------------------------------------------
# Gráfico 05: Funil e Barras da Auditoria Anti-Leakage Dataset v11
# -----------------------------------------------------------------------------
def chart_05_anti_leakage_audit(out_path: Path) -> dict[str, Any]:
    rows = load_csv(REPO_ROOT / "models" / "v11" / "auditoria_dataset_v11_resumo.csv")
    tot_bruto = sum(int(r["bruto"]) for r in rows)
    tot_dups = sum(int(r["dups_md5"]) for r in rows)
    tot_limpos = sum(int(r["limpos"]) for r in rows)
    tot_grupos = sum(int(r["grupos_unicos"]) for r in rows)
    tot_train = sum(int(r["train"]) for r in rows)
    tot_val = sum(int(r["val"]) for r in rows)
    tot_test = sum(int(r["test"]) for r in rows)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4), gridspec_kw={"width_ratios": [1.0, 1.28]})

    # Painel A: Funil horizontal de saneamento
    stages = [
        ("1. Imagens Brutas\n(Zip Original)", tot_bruto, GREY),
        ("2. Após Dedup MD5\n(-840 exatas, 0 colisões)", tot_limpos, BLUE),
        ("3. Grupos Únicos\n(dHash D4 invariante)", tot_grupos, PURPLE),
        ("4. Split Treino (80%)\n(por grupo)", tot_train, TEAL),
        ("5. Split Validação (10%)\n(por grupo)", tot_val, CYAN),
        ("6. Teste Hold-Out (10%)\n(cego, por grupo)", tot_test, ORANGE),
    ]
    y = np.arange(len(stages))
    for i, (lbl, val, col) in enumerate(stages):
        left = (tot_bruto - val) / 2.0
        ax1.barh(i, val, left=left, height=0.62, color=col, edgecolor="white", linewidth=0.9)
        txt_col = "white" if val >= 6000 else DARK
        tx = tot_bruto / 2.0 if val >= 6000 else left + val + 350
        ha = "center" if val >= 6000 else "left"
        ax1.text(tx, i, f"{val:,}".replace(",", "."), va="center", ha=ha, fontsize=8.8, fontweight="bold", color=txt_col)

    ax1.set_yticks(y)
    ax1.set_yticklabels([s[0] for s in stages], fontsize=8.4)
    ax1.invert_yaxis()
    ax1.set_xlim(-500, tot_bruto + 2200)
    ax1.set_xticks([])
    for sp in ("top", "right", "bottom"):
        ax1.spines[sp].set_visible(False)
    ax1.set_title("A) Funil de Saneamento Anti-Leakage (3 Camadas)")
    ax1.text(
        tot_bruto / 2.0, 5.75,
        f"Razão média: {tot_limpos/tot_grupos:.2f} imgs/grupo  |  Vazamento entre splits: 0,0%",
        ha="center", va="center", fontsize=8.1, color=TEAL, fontweight="bold",
        bbox={"boxstyle": "round,pad=0.35", "fc": "#E6FFFA", "ec": TEAL, "lw": 1.0},
    )

    # Painel B: Barras horizontais empilhadas por classe
    rows_sorted = sorted(rows, key=lambda r: int(r["bruto"]), reverse=True)
    y2 = np.arange(len(rows_sorted))
    trains = np.array([int(r["train"]) for r in rows_sorted])
    vals = np.array([int(r["val"]) for r in rows_sorted])
    tests = np.array([int(r["test"]) for r in rows_sorted])
    dups = np.array([int(r["dups_md5"]) for r in rows_sorted])

    ax2.barh(y2, trains, height=0.58, color=TEAL, label="Treino (80%)")
    ax2.barh(y2, vals, left=trains, height=0.58, color=CYAN, label="Validação (10%)")
    ax2.barh(y2, tests, left=trains + vals, height=0.58, color=ORANGE, label="Teste Cego (10%)")
    ax2.barh(y2, dups, left=trains + vals + tests, height=0.58, color=RED, alpha=0.85, hatch="//", edgecolor="white", label="Duplicatas MD5 Removidas")

    for i, r in enumerate(rows_sorted):
        total_b = int(r["bruto"])
        grp = int(r["grupos_unicos"])
        ratio = float(r["razao_img_por_grupo"])
        d_cnt = int(r["dups_md5"])
        dup_txt = f" | -{d_cnt} MD5" if d_cnt > 0 else ""
        ax2.text(total_b + 65, i, f"{grp:,} grp ({ratio:.2f}×){dup_txt}".replace(",", "."),
                 va="center", fontsize=7.6, color=DARK)

    ax2.set_yticks(y2)
    ax2.set_yticklabels([r["classe"] for r in rows_sorted], fontsize=8.8)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 6250)
    ax2.set_xlabel("Quantidade de Imagens por Classe")
    ax2.set_title("B) Particionamento por Classe e Duplicatas Removidas")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=True, fontsize=7.8)
    style_ax(ax2, grid_axis="x")

    fig.suptitle("Auditoria Anti-Leakage do Dataset v11 (Sugarcane Plant Diseases Dataset)", fontweight="bold", fontsize=12.6, y=0.98)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return {
        "bruto": tot_bruto, "dups_md5": tot_dups, "limpos": tot_limpos,
        "grupos": tot_grupos, "train": tot_train, "val": tot_val, "test": tot_test,
    }


# -----------------------------------------------------------------------------
# Gráfico 06: Paridade Numérica PC (TFLite) vs Silício (ESP32-S3 esp-nn)
# -----------------------------------------------------------------------------
def _prepare_baseline_jpeg_exact(path: Path) -> bytes:
    with Image.open(path) as im:
        is_jpeg = im.format == "JPEG"
        is_prog = bool(im.info.get("progressive"))
        if is_jpeg and not is_prog and im.mode == "RGB":
            return path.read_bytes()
        buf = io.BytesIO()
        im.convert("RGB").save(buf, format="JPEG", quality=95, subsampling=0, progressive=False, optimize=False)
        return buf.getvalue()


def _run_pc_tflite(interp, jpeg_bytes: bytes, target_dim: int) -> tuple[str, np.ndarray]:
    with Image.open(io.BytesIO(jpeg_bytes)) as im:
        rgb = im.convert("RGB")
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
    s = probs.sum()
    if s > 0:
        probs = probs / s
    return CLASSES_V11[int(np.argmax(probs))], probs


def _parse_parity_md_table() -> list[dict[str, Any]]:
    md_path = REPO_ROOT / "docs" / "05_testes_de_desempenho" / "08_PARIDADE_SILICIO_PC_VS_ESP32S3_V11.md"
    rows = []
    pat = re.compile(
        r"\|\s*\*\*(.+?)\*\*\s*\|\s*`([^`]+)`\s*\|\s*\*\*([0-9.]+)%\*\*\s*\((\d+/\d+)\)\s*\|\s*([0-9.]+)%\s*\|\s*([0-9.]+)%\s*\|\s*`([0-9.]+)`\s*\|\s*`([0-9.]+)`"
    )
    for line in md_path.read_text(encoding="utf-8").splitlines():
        m = pat.search(line)
        if m:
            name, res, match_pct, frac, acc_pc, acc_esp, mae, max_e = m.groups()
            alpha_m = re.search(r"α=([0-9.]+)", name)
            r_short = res.split("×")[0]
            rows.append({
                "label": f"α={alpha_m.group(1)}@{r_short}" if alpha_m else name,
                "match_pct": float(match_pct),
                "frac": frac,
                "acc_pc": float(acc_pc),
                "acc_esp": float(acc_esp),
                "mae": float(mae),
                "max_err": float(max_e),
            })
    return rows


def chart_06_silicon_parity(
    v11_data: dict[str, list[dict[str, Any]]],
    d1_root: Path,
    out_path: Path,
    audit_csv_path: Path,
) -> dict[str, Any]:
    from ai_edge_litert.interpreter import Interpreter

    models_dir = REPO_ROOT / "models" / "v11" / "todos_os_6_modelos"
    eval_specs = [
        ("v11_01_a035_r192_P1", "α=0.35@192", models_dir / "01_model_mbnet_a035_r192_int8.tflite", 192, BLUE),
        ("v11_04_a035_r224_P1", "α=0.35@224", models_dir / "04_model_mbnet_a035_r224_int8.tflite", 224, TEAL),
    ]

    # Cache JPEG baseline por caminho para não recomprimir duas vezes
    jpeg_cache: dict[Path, bytes] = {}
    audit_rows = []
    per_model_arrays: dict[str, dict[str, Any]] = {}
    missing = 0

    for stem, short, tflite_path, res, col in eval_specs:
        interp = Interpreter(model_path=str(tflite_path))
        interp.allocate_tensors()

        d1_rows = [r for r in v11_data[stem] if r["bloco"] == "D1"]
        p_pc_all, p_esp_all, mismatch_mask = [], [], []
        n_match = 0
        n_valid = 0

        for r in d1_rows:
            img_path = d1_root / r["subpasta_classe"] / r["arquivo"]
            if not img_path.is_file():
                missing += 1
                continue
            if img_path not in jpeg_cache:
                jpeg_cache[img_path] = _prepare_baseline_jpeg_exact(img_path)
            pred_pc, probs_pc = _run_pc_tflite(interp, jpeg_cache[img_path], res)
            probs_esp = np.array([r["probs"].get(c, 0.0) for c in CLASSES_V11], dtype=float)
            pred_esp = r["classe_predita"]
            match = int(pred_pc == pred_esp)
            n_match += match
            n_valid += 1

            true_idx = CLASSES_V11.index(r["classe_esperada"])
            diffs = np.abs(probs_esp - probs_pc)
            audit_rows.append({
                "model_id": stem,
                "arquivo": r["arquivo"],
                "classe_esperada": r["classe_esperada"],
                "pred_pc": pred_pc,
                "pred_esp32": pred_esp,
                "match_top1": match,
                "prob_true_pc": f"{probs_pc[true_idx]:.5f}",
                "prob_true_esp32": f"{probs_esp[true_idx]:.5f}",
                "mae_6cls": f"{diffs.mean():.5f}",
                "max_abs_diff": f"{diffs.max():.5f}",
            })
            p_pc_all.extend(probs_pc.tolist())
            p_esp_all.extend(probs_esp.tolist())
            mismatch_mask.extend([not bool(match)] * len(CLASSES_V11))

        pc_arr = np.array(p_pc_all)
        esp_arr = np.array(p_esp_all)
        mm_arr = np.array(mismatch_mask, dtype=bool)
        diff_arr = esp_arr - pc_arr
        mae = float(np.abs(diff_arr).mean())
        rmse = float(np.sqrt((diff_arr ** 2).mean()))
        corr_r = float(np.corrcoef(pc_arr, esp_arr)[0, 1])
        match_pct = 100.0 * n_match / max(1, n_valid)

        per_model_arrays[short] = {
            "pc": pc_arr, "esp": esp_arr, "mm": mm_arr, "diff": diff_arr,
            "mae": mae, "rmse": rmse, "r": corr_r, "match_pct": match_pct,
            "n_match": n_match, "n_valid": n_valid, "color": col,
        }

    if missing > 0:
        print(f"[Aviso] Imagens D1 não encontradas na paridade: {missing}")

    # Salva CSV de auditoria
    audit_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with audit_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(audit_rows[0].keys()))
        writer.writeheader()
        writer.writerows(audit_rows)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), gridspec_kw={"width_ratios": [1.0, 1.08, 1.05]})

    # A) Dispersão p_PC vs p_ESP32 (v11_01, 2.160 probabilidades)
    ax = axes[0]
    m1 = per_model_arrays["α=0.35@192"]
    ax.plot([0, 1], [0, 1], color=DARK, linestyle="--", linewidth=1.2, zorder=1, label="Identidade (y = x)")
    ax.scatter(m1["pc"][~m1["mm"]], m1["esp"][~m1["mm"]], s=14, alpha=0.45, color=BLUE, edgecolor="none", label="Top-1 concordante")
    ax.scatter(m1["pc"][m1["mm"]], m1["esp"][m1["mm"]], s=26, alpha=0.90, color=RED, marker="x", linewidths=1.1, label="Top-1 divergente")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Probabilidade PC — ai_edge_litert")
    ax.set_ylabel("Probabilidade ESP32-S3 — esp-nn INT8")
    ax.set_title(f"A) Paridade α=0.35@192 (D1: {m1['n_valid']}×6 = {len(m1['pc'])} probs)")
    ax.text(
        0.04, 0.77,
        f"Match Top-1: {m1['match_pct']:.2f}% ({m1['n_match']}/{m1['n_valid']})\n"
        f"Pearson r: {m1['r']:.4f}\nMAE: {m1['mae']:.4f} | RMSE: {m1['rmse']:.4f}",
        fontsize=7.6, bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": BLUE, "alpha": 0.92},
    )
    ax.legend(loc="lower right", frameon=True, fontsize=7.6)
    style_ax(ax)

    # B) Bland-Altman (v11_01 e v11_04)
    ax = axes[1]
    ax.axhline(0.0, color=DARK, linestyle=":", linewidth=1.1)
    for short, st in per_model_arrays.items():
        mean_p = 0.5 * (st["pc"] + st["esp"])
        d_p = st["diff"]
        bias = float(d_p.mean())
        sd = float(d_p.std())
        ax.scatter(mean_p, d_p, s=11, alpha=0.30, color=st["color"], edgecolor="none",
                   label=f"{short} (viés={bias:+.4f}, ±1,96σ=±{1.96*sd:.3f})")
        ax.axhline(bias + 1.96 * sd, color=st["color"], linestyle="--", linewidth=1.0, alpha=0.75)
        ax.axhline(bias - 1.96 * sd, color=st["color"], linestyle="--", linewidth=1.0, alpha=0.75)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.32, 0.32)
    ax.set_xlabel("Média das Probabilidades: (p_PC + p_ESP32) / 2")
    ax.set_ylabel("Diferença: p_ESP32 − p_PC")
    ax.set_title("B) Bland-Altman: Viés e Limites de Concordância (±1,96σ)")
    ax.legend(loc="lower center", frameon=True, framealpha=0.94, fontsize=7.3)
    style_ax(ax)

    # C) Resumo 6 modelos (relatório 08_PARIDADE_SILICIO)
    ax = axes[2]
    md_rows = _parse_parity_md_table()
    x = np.arange(len(md_rows))
    bars = ax.bar(x, [r["match_pct"] for r in md_rows], width=0.52, color=TEAL, alpha=0.88, edgecolor=DARK, linewidth=0.5, label="Match Top-1 (%)")
    for b, r in zip(bars, md_rows):
        ax.text(b.get_x() + b.get_width() / 2.0, r["match_pct"] + 0.35, f"{r['match_pct']:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=TEAL)
    ax.set_ylim(88, 102)
    ax.set_xticks(x)
    ax.set_xticklabels([r["label"] for r in md_rows], rotation=20, ha="right", fontsize=8.0)
    ax.set_ylabel("Concordância Top-1 PC ↔ ESP32 (%)", color=TEAL)
    style_ax(ax, grid_axis="y")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(x, [r["mae"] for r in md_rows], color=ORANGE, marker="D", linewidth=2.0, markersize=6, label="MAE Prob. Médio")
    for i, r in enumerate(md_rows):
        ax2.text(i, r["mae"] + 0.0012, f"{r['mae']:.4f}", ha="center", va="bottom", fontsize=6.6, color=RED)
    ax2.set_ylim(0.0, 0.028)
    ax2.set_ylabel("MAE Prob. Médio", color=RED)

    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="lower left", frameon=True, framealpha=0.94, fontsize=7.4)
    ax.set_title("C) Paridade nas 6 Redes v11 (Relatório 08, n=60/rede)")

    fig.suptitle("Paridade Numérica PC (ai_edge_litert) ↔ Silício (ESP32-S3 esp-nn SIMD PIE INT8)", fontweight="bold", fontsize=12.6, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

    return {
        k: {kk: vv for kk, vv in v.items() if kk in ("mae", "rmse", "r", "match_pct", "n_match", "n_valid")}
        for k, v in per_model_arrays.items()
    }


# -----------------------------------------------------------------------------
# Gráfico 07: Gantt Dual-Core + Série Térmica Contínua (7.200 inferências)
# -----------------------------------------------------------------------------
def chart_07_gantt_and_thermal(v11_data: dict[str, list[dict[str, Any]]], out_path: Path) -> dict[str, Any]:
    # Médias reais dos benchmarks v07/v08
    b_dir = REPO_ROOT / "docs" / "05_testes_de_desempenho" / "dados"
    t1 = load_csv(b_dir / "01_baseline_single_core_v07_550.csv")
    t2 = load_csv(b_dir / "02_pipeline_dual_core_v07_550.csv")
    t6 = load_csv(b_dir / "04_psram80mhz_v08_limpo_550.csv")

    t1_dec = statistics.mean(float(r["tempo_decodificacao_ms"]) for r in t1)
    t1_inf = statistics.mean(float(r["tempo_inferencia_ms"]) for r in t1)
    t2_dec = statistics.mean(float(r["tempo_decodificacao_ms"]) for r in t2)
    t2_inf = statistics.mean(float(r["tempo_inferencia_ms"]) for r in t2)
    t6_dec = statistics.mean(float(r["tempo_decodificacao_ms"]) for r in t6)
    t6_inf = statistics.mean(float(r["tempo_inferencia_ms"]) for r in t6)
    v11_rows = v11_data["v11_01_a035_r192_P1"]
    v11_dec = statistics.mean(r["decode_ms"] for r in v11_rows)
    v11_inf = statistics.mean(r["inferencia_ms"] for r in v11_rows)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.6, 8.6), gridspec_kw={"height_ratios": [1.05, 1.0]})

    # Painel A: Gantt de 2 frames consecutivos (Core 0 e Core 1)
    # Cada cenário ocupa 2 faixas verticais (Core 0 em cima, Core 1 em baixo)
    y_centers = [6.6, 4.6, 2.6, 0.6]
    scenarios = [
        ("T1: Single-Core\nv07 (224px, M0)", t1_dec, t1_inf, False, False),
        ("T2: Dual-Core s/ SRAM\nv07 (Contenção PSRAM)", t2_dec, t2_inf, True, False),
        ("T6: Dual-Core + SRAM\n+ PSRAM 80MHz (v08)", t6_dec, t6_inf, True, True),
        ("v11: α=0.35@192\n(52+50KB SRAM, M7)", v11_dec, v11_inf, True, True),
    ]

    bh = 0.56
    for yc, (name, dec, inf, dual, fork_join) in zip(y_centers, scenarios):
        y_c0, y_c1 = yc + 0.36, yc - 0.36
        if not dual:
            # 2 frames sequenciais só no Core 0
            t = 0.0
            for fidx in (1, 2):
                ax1.barh(y_c0, dec, left=t, height=bh, color=CYAN, edgecolor=DARK, linewidth=0.6)
                ax1.text(t + dec / 2, y_c0, f"Dec F{fidx}", ha="center", va="center", fontsize=6.7, color=DARK)
                t += dec
                ax1.barh(y_c0, inf, left=t, height=bh, color=BLUE, edgecolor=DARK, linewidth=0.6)
                ax1.text(t + inf / 2, y_c0, f"Inf F{fidx}", ha="center", va="center", fontsize=6.7, color="white", fontweight="bold")
                t += inf
            ax1.text(t + 40, yc, f"2 frames: {t:.0f} ms\n(1,00× base)", va="center", fontsize=7.5, color=DARK, fontweight="bold")
        else:
            # Frame 1 Decode (Core 0) -> Frame 1 Inf (Core 1), Frame 2 sobreposto
            f1_d0 = 0.0
            f1_i0 = dec
            f2_d0 = dec
            # Se Fork-Join, Core 0 coopera durante parte da inferência
            ax1.barh(y_c0, dec, left=f1_d0, height=bh, color=CYAN, edgecolor=DARK, linewidth=0.6)
            ax1.text(f1_d0 + dec / 2, y_c0, "D1", ha="center", va="center", fontsize=6.7, color=DARK)

            ax1.barh(y_c1, inf, left=f1_i0, height=bh, color=BLUE, edgecolor=DARK, linewidth=0.6)
            ax1.text(f1_i0 + inf / 2, y_c1, "Inf F1", ha="center", va="center", fontsize=6.7, color="white", fontweight="bold")

            if fork_join:
                # Worker no Core 0 inicia após D2 ou em janelas rápidas
                fj_start = f1_i0 + dec
                fj_len = max(20.0, inf - dec)
                ax1.barh(y_c0, dec, left=f2_d0, height=bh, color=CYAN, edgecolor=DARK, linewidth=0.6)
                ax1.text(f2_d0 + dec / 2, y_c0, "D2", ha="center", va="center", fontsize=6.7, color=DARK)
                ax1.barh(y_c0, fj_len, left=fj_start, height=bh, color=PURPLE, alpha=0.88, edgecolor=DARK, linewidth=0.6, hatch="///")
                if fj_len > 110:
                    ax1.text(fj_start + fj_len / 2, y_c0, "FJ F1", ha="center", va="center", fontsize=6.2, color="white", fontweight="bold")
            else:
                ax1.barh(y_c0, dec, left=f2_d0, height=bh, color=CYAN, edgecolor=DARK, linewidth=0.6)
                ax1.text(f2_d0 + dec / 2, y_c0, "D2", ha="center", va="center", fontsize=6.7, color=DARK)

            f2_i0 = max(f1_i0 + inf, f2_d0 + dec)
            ax1.barh(y_c1, inf, left=f2_i0, height=bh, color=BLUE, edgecolor=DARK, linewidth=0.6)
            ax1.text(f2_i0 + inf / 2, y_c1, "Inf F2", ha="center", va="center", fontsize=6.7, color="white", fontweight="bold")
            if fork_join:
                ax1.barh(y_c0, inf * 0.72, left=f2_i0 + 25, height=bh, color=PURPLE, alpha=0.88, edgecolor=DARK, linewidth=0.6, hatch="///")

            tot_2 = f2_i0 + inf
            spd = (2 * (t1_dec + t1_inf)) / tot_2
            note = f"2 frames: {tot_2:.0f} ms\n({spd:.2f}× mais rápido)"
            ax1.text(tot_2 + 40, yc, note, va="center", fontsize=7.5, color=TEAL if spd > 1.5 else RED, fontweight="bold")

        ax1.text(-28, y_c0, "C0", ha="right", va="center", fontsize=6.7, color=GREY, fontweight="bold")
        ax1.text(-28, y_c1, "C1", ha="right", va="center", fontsize=6.7, color=GREY, fontweight="bold")

    ax1.set_yticks(y_centers)
    ax1.set_yticklabels([s[0] for s in scenarios], fontsize=8.5, fontweight="bold")
    ax1.set_xlim(-95, 3450)
    ax1.set_xlabel("Tempo Acumulado (ms) — 2 Frames Consecutivos (médias medidas)")
    ax1.set_title("A) Diagrama Temporal Gantt: Evolução do Paralelismo Dual-Core no ESP32-S3")
    legend_a = [
        patches.Patch(facecolor=CYAN, edgecolor=DARK, label="Decodificação JPEG + BoxAvg (Core 0)"),
        patches.Patch(facecolor=BLUE, edgecolor=DARK, label="Inferência TFLite INT8 (Core 1 / C0 em T1)"),
        patches.Patch(facecolor=PURPLE, edgecolor=DARK, hatch="///", label="Worker Fork-Join esp-nn (Core 0)"),
    ]
    ax1.legend(handles=legend_a, loc="lower right", frameon=True, framealpha=0.94, fontsize=7.8)
    style_ax(ax1, grid_axis="x")

    # Painel B: Série temporal contínua de 7.200 inferências (latência + temperatura)
    x_all, inf_all, temp_all = [], [], []
    boundaries = []
    cursor = 0
    temp_min, temp_max = 999.0, -999.0
    for idx, (_, stem, short, _, _, _) in enumerate(MODEL_SPECS):
        rows = v11_data[stem]
        n = len(rows)
        xs = np.arange(cursor, cursor + n)
        infs = np.array([r["inferencia_ms"] for r in rows])
        temps = np.array([r["chip_temp_c"] for r in rows])
        x_all.append(xs)
        inf_all.append(infs)
        temp_all.append(temps)
        temp_min = min(temp_min, float(temps.min()))
        temp_max = max(temp_max, float(temps.max()))
        boundaries.append((cursor, cursor + n, short, float(infs.mean()), float(infs.std())))
        if idx % 2 == 1:
            ax2.axvspan(cursor, cursor + n, color="#EDF2F7", alpha=0.65, zorder=0)
        cursor += n

    xs_cat = np.concatenate(x_all)
    infs_cat = np.concatenate(inf_all)
    temps_cat = np.concatenate(temp_all)

    l_inf, = ax2.plot(xs_cat, infs_cat, color=BLUE, linewidth=0.9, label="Inferência On-Chip (ms)")
    label_y_override = {
        "α=0.35@192": (305, "bottom"),
        "α=0.50@192": (605, "bottom"),
        "α=0.75@192": (1025, "bottom"),
        "α=0.35@224": (625, "bottom"),
        "α=0.50@224": (785, "bottom"),
        "α=0.75@224": (1170, "center"),
    }
    for start, end, short, mu, sd in boundaries:
        ly, lva = label_y_override[short]
        ax2.text(
            (start + end) / 2.0, ly, f"{short}\n{mu:.0f}±{sd:.1f} ms",
            ha="center", va=lva, fontsize=7.0, color=BLUE, fontweight="bold",
            bbox={"boxstyle": "round,pad=0.14", "fc": "white", "ec": "none", "alpha": 0.82},
        )
        if start > 0:
            ax2.axvline(start, color="#A0AEC0", linestyle=":", linewidth=0.9)

    ax2.set_xlim(0, cursor)
    ax2.set_ylim(250, 1590)
    ax2.set_xlabel("Índice Acumulado da Inferência (7.200 execuções contínuas no ESP32-S3, Perfil P1)")
    ax2.set_ylabel("Latência de Inferência (ms)", color=BLUE)
    style_ax(ax2, grid_axis="y")

    ax2r = ax2.twinx()
    ax2r.spines["top"].set_visible(False)
    l_tmp, = ax2r.plot(xs_cat, temps_cat, color=RED, linewidth=1.1, alpha=0.9, label="Temperatura do Chip (°C)")
    l_lim = ax2r.axhline(75.0, color=ORANGE, linestyle="--", linewidth=1.4, label="Limite de proteção térmica (75 °C)")
    ax2r.axhspan(temp_max, 75.0, color="#FEEBC8", alpha=0.22, zorder=0)
    ax2r.text(
        cursor - 110, 62.0, f"Folga térmica: {75.0 - temp_max:.1f} °C",
        ha="right", va="center", fontsize=7.5, color=ORANGE, fontweight="bold",
        bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": ORANGE, "alpha": 0.90, "lw": 0.7},
    )
    ax2r.set_ylim(35, 82)
    ax2r.set_ylabel("Temperatura Interna do Chip (°C)", color=RED)

    ax2.legend(handles=[l_inf, l_tmp, l_lim], loc="upper left", frameon=True, framealpha=0.94, fontsize=7.8, ncol=3)
    ax2.set_title(f"B) Determinismo Temporal e Estabilidade Térmica em 7.200 Inferências ({temp_min:.1f}–{temp_max:.1f} °C, zero throttling)")

    fig.suptitle("Pipeline Dual-Core e Estabilidade Operacional Contínua — ESP32-S3", fontweight="bold", fontsize=12.6, y=0.985)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return {
        "temp_min_c": temp_min, "temp_max_c": temp_max,
        "t1_cycle": t1_dec + t1_inf, "t2_cycle": t2_dec + t2_inf,
        "t6_cycle": t6_dec + t6_inf, "v11_01_cycle": v11_dec + v11_inf,
    }


# -----------------------------------------------------------------------------
# Gráfico 08: Ablação Fatorial JPEGDraw (Viés DC, Velocidade e 3 Fatores)
# -----------------------------------------------------------------------------
def chart_08_jpegdraw_ablation(out_path: Path) -> dict[str, Any]:
    jdir = REPO_ROOT / "docs" / "03_processamento_de_imagem" / "dados"
    datasets = {
        "v07_bruto": load_csv(jdir / "01_jpegdraw_8modos_v07_550brutas.csv"),
        "v08_bruto": load_csv(jdir / "02_jpegdraw_8modos_v08_550brutas.csv"),
        "v08_limpo": load_csv(jdir / "03_jpegdraw_8modos_v08_550limpas.csv"),
    }
    order = [
        ("0_Atual_RGB565_ZeroFill_Overwrite", "M0: RGB565 ZF"),
        ("1_RGB565_BitRep_Overwrite", "M1: RGB565 BR"),
        ("2_RGB8888_Nativo_Overwrite", "M2: RGB8888 OW"),
        ("3_RGB565_BitRep_FastLUT", "M3: RGB565 LUT"),
        ("4_RGB8888_Nativo_FastLUT", "M4: RGB8888 LUT"),
        ("5_RGB565_ZeroFill_BoxAvg", "M5: RGB565 ZF+Box"),
        ("6_RGB565_BitRep_BoxAvg", "M6: RGB565 BR+Box"),
        ("7_RGB8888_Nativo_BoxAvg_Ref", "M7: RGB8888 Box"),
    ]

    by_m_clean = defaultdict(list)
    for r in datasets["v08_limpo"]:
        by_m_clean[r["metodo"]].append(r)

    stats = []
    for key, short in order:
        rl = by_m_clean[key]
        bdc = np.array([float(x["bias_dc"]) for x in rl])
        tus = np.array([float(x["tempo_decodificacao_us"]) for x in rl]) / 1000.0
        mae = float(np.mean([float(x["mae_sinal"]) for x in rl]))
        psnr = float(np.mean([float(x["psnr_db"]) for x in rl]))
        acc = 100.0 * sum(int(float(x["correto"])) for x in rl) / len(rl)
        stats.append({
            "key": key, "short": short, "bias_mean": float(bdc.mean()),
            "bias_sd": float(bdc.std()), "dec_ms": float(tus.mean()),
            "mae": mae, "psnr": psnr, "acc": acc,
        })

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), gridspec_kw={"width_ratios": [1.08, 1.15, 0.95]})

    # A) Viés DC (bias_dc em LSB)
    ax = axes[0]
    y = np.arange(len(stats))
    cols = [RED if abs(s["bias_mean"]) > 1.0 else (BLUE if abs(s["bias_mean"]) > 0.1 else TEAL) for s in stats]
    ax.barh(y, [s["bias_mean"] for s in stats], xerr=[s["bias_sd"] for s in stats],
            color=cols, height=0.60, capsize=3, error_kw={"elinewidth": 0.9, "ecolor": DARK, "alpha": 0.7})
    ax.axvline(0.0, color=DARK, linestyle="--", linewidth=1.1)
    for i, s in enumerate(stats):
        off = -0.15 if s["bias_mean"] < -1.0 else 0.15
        ha = "right" if s["bias_mean"] < -1.0 else "left"
        ax.text(s["bias_mean"] + off + (s["bias_sd"] * (-1 if s["bias_mean"] < -1 else 1) if abs(s["bias_mean"]) > 0.05 else 0.05),
                i, f"{s['bias_mean']:+.2f}", va="center", ha=ha, fontsize=7.2, fontweight="bold", color=DARK)
    ax.set_yticks(y)
    ax.set_yticklabels([s["short"] for s in stats], fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlim(-4.3, 1.8)
    ax.set_xlabel("Viés Radiométrico DC (LSB, média ± DP)")
    ax.set_title("A) Viés de Escurecimento (bias_dc, v08 Limpo)")
    style_ax(ax, grid_axis="x")

    # B) Velocidade (ms) vs Acurácia (%) colorido/dimensionado por MAE
    ax = axes[1]
    offsets_b = {
        "M0: RGB565 ZF": (-0.08, -0.22, "right"),
        "M1: RGB565 BR": (0.08, -0.16, "left"),
        "M2: RGB8888 OW": (-0.08, 0.14, "right"),
        "M3: RGB565 LUT": (0.10, -0.12, "left"),
        "M4: RGB8888 LUT": (0.10, 0.10, "left"),
        "M5: RGB565 ZF+Box": (-0.09, 0.12, "right"),
        "M6: RGB565 BR+Box": (0.08, -0.20, "left"),
        "M7: RGB8888 Box": (-0.09, 0.09, "right"),
    }
    sc_sizes = [60 + 24 * s["mae"] for s in stats]
    sc_cols = [TEAL if s["mae"] < 0.1 else (BLUE if s["mae"] < 2.0 else RED) for s in stats]
    ax.scatter([s["dec_ms"] for s in stats], [s["acc"] for s in stats], s=sc_sizes, c=sc_cols, edgecolor=DARK, linewidth=0.8, alpha=0.88, zorder=4)
    for s in stats:
        dx, dy, ha = offsets_b[s["short"]]
        lbl = f"{s['short'].split(':')[0]}\n({s['mae']:.1f} LSB)"
        ax.text(s["dec_ms"] + dx, s["acc"] + dy, lbl, fontsize=7.0, ha=ha, va="center", color=DARK, fontweight="bold" if s["short"].startswith("M7") else "normal")
    ax.set_xlim(3.55, 7.55)
    ax.set_ylim(88.85, 91.55)
    ax.set_xlabel("Tempo Médio de Decodificação JPEGDraw (ms)")
    ax.set_ylabel("Acurácia Global no Lote Limpo v08 (%)")
    ax.set_title("B) Velocidade vs. Acurácia (Tamanho ∝ MAE LSB)")
    leg_b = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=TEAL, markeredgecolor=DARK, markersize=8, label="MAE ≈ 0 (Ref.)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=BLUE, markeredgecolor=DARK, markersize=8, label="MAE < 2 LSB"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=RED, markeredgecolor=DARK, markersize=8, label="MAE > 2 LSB"),
    ]
    ax.legend(handles=leg_b, loc="lower right", frameon=True, fontsize=7.3)
    style_ax(ax)

    # C) Isolamento de 3 fatores sem confundimento (M0 vs M7 nos 3 lotes)
    ax = axes[2]
    scen_labels = ["v07\nBruto", "v08\nBruto", "v08 Limpo\n(MD5)"]
    m0_accs, m7_accs = [], []
    for k in ("v07_bruto", "v08_bruto", "v08_limpo"):
        rows_k = datasets[k]
        m0_r = [r for r in rows_k if r["metodo"] == "0_Atual_RGB565_ZeroFill_Overwrite"]
        m7_r = [r for r in rows_k if r["metodo"] == "7_RGB8888_Nativo_BoxAvg_Ref"]
        m0_accs.append(100.0 * sum(int(float(r["correto"])) for r in m0_r) / len(m0_r))
        m7_accs.append(100.0 * sum(int(float(r["correto"])) for r in m7_r) / len(m7_r))

    x = np.arange(len(scen_labels))
    w = 0.34
    b0 = ax.bar(x - w / 2, m0_accs, width=w, color=GREY, edgecolor=DARK, linewidth=0.5, label="M0: RGB565 ZF")
    b7 = ax.bar(x + w / 2, m7_accs, width=w, color=TEAL, edgecolor=DARK, linewidth=0.5, label="M7: RGB8888 Box")
    for i in range(3):
        ax.text(x[i] - w / 2, m0_accs[i] + 1.1, f"{m0_accs[i]:.1f}%", ha="center", va="bottom", fontsize=7.1, color=DARK)
        ax.text(x[i] + w / 2, m7_accs[i] + 1.1, f"{m7_accs[i]:.1f}%", ha="center", va="bottom", fontsize=7.1, color=TEAL, fontweight="bold")
        d = m7_accs[i] - m0_accs[i]
        ax.text(x[i], min(m0_accs[i], m7_accs[i]) - 6.0, f"Δ M0→M7\n{d:+.2f} pp", ha="center", va="top", fontsize=7.0,
                color=TEAL if d > 0 else RED, fontweight="bold",
                bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "#CBD5E0", "alpha": 0.9})

    # Destaca o ganho puro da auditoria MD5 no mesmo modelo v08 e mesmo modo M7
    md5_gain = m7_accs[2] - m7_accs[1]
    ax.annotate(
        f"Limpeza MD5\n{md5_gain:+.2f} pp",
        xy=(2.0 + w / 2, m7_accs[2]),
        xytext=(1.50, 97.2),
        ha="center", fontsize=7.4, fontweight="bold", color=BLUE,
        arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 1.1},
    )

    ax.set_xticks(x)
    ax.set_xticklabels(scen_labels, fontsize=8.4)
    ax.set_ylim(50, 105)
    ax.set_ylabel("Acurácia Global (N=550/modo, %)")
    ax.set_title("C) Isolamento: Modelo vs. MD5 vs. Modo 7")
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.5)
    style_ax(ax, grid_axis="y")

    fig.suptitle("Ablação Fatorial JPEGDraw (13.200 medições): Viés DC, Custo Temporal e Fatores Isolados", fontweight="bold", fontsize=12.6, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return {
        "m0_v07_bruto": m0_accs[0], "m7_v07_bruto": m7_accs[0],
        "m0_v08_bruto": m0_accs[1], "m7_v08_bruto": m7_accs[1],
        "m0_v08_limpo": m0_accs[2], "m7_v08_limpo": m7_accs[2],
        "bias_m0": stats[0]["bias_mean"], "bias_m7": stats[7]["bias_mean"],
    }


# -----------------------------------------------------------------------------
# Gráfico 09: Painel HIL Triplo (Gabarito vs VP/FP/FN vs Entropia + 4 Parcelas)
# -----------------------------------------------------------------------------
def chart_09_hil_audit_panel(out_path: Path) -> dict[str, Any]:
    rows_raw = load_csv(REPO_ROOT / "docs" / "06_simulacao_hil_e_sig" / "mapas_e_dados" / "missao_hil_georreferenciada.csv")
    sev_real_map = {"Healthy Leaves": 0.0, "Dried Leaves": 0.0, "smut": 2.0, "BrownRust": 2.0}

    records = []
    for r in rows_raw:
        probs = parse_probs(r["todas_probabilidades"])
        h = shannon_entropy_bits(probs)
        real = r["classe_real"].strip()
        pred = r["classe_predita"].strip()
        records.append({
            "wp": int(r["waypoint_id"]),
            "row": int(r["row"]),
            "col": int(r["col"]),
            "real": real,
            "pred": pred,
            "acerto": int(r["acerto"]),
            "conf": float(r["confianca"]),
            "entropia": h,
            "sev_real": sev_real_map.get(real, 1.0),
            "stab_ms": float(r["tempo_estabilizacao_ms"]),
            "dec_ms": float(r["tempo_decodificacao_ms"]),
            "inf_ms": float(r["tempo_inferencia_ms"]),
            "tot_ms": float(r["tempo_total_pausa_ms"]),
        })

    n_rows = max(r["row"] for r in records) + 1
    n_cols = max(r["col"] for r in records) + 1
    sev_real_grid = np.zeros((n_rows, n_cols))
    ent_grid = np.zeros((n_rows, n_cols))
    for r in records:
        sev_real_grid[r["row"], r["col"]] = r["sev_real"]
        ent_grid[r["row"], r["col"]] = r["entropia"]

    sev_smooth = gaussian_filter(sev_real_grid, sigma=0.85, mode="nearest")
    ent_smooth = gaussian_filter(ent_grid, sigma=0.75, mode="nearest")

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 10.2))

    # (a) Gabarito Real do Talhão (Severidade Real)
    ax = axes[0, 0]
    im_a = ax.imshow(sev_smooth, cmap="YlOrRd", vmin=0.0, vmax=2.0, origin="lower", aspect="auto", interpolation="bicubic")
    cbar_a = fig.colorbar(im_a, ax=ax, fraction=0.045, pad=0.03)
    cbar_a.set_label("Severidade Real (0=Sadia, 1=Moderada, 2=Crítica)")
    ax.add_patch(patches.Rectangle((6.5, 2.5), 4.0, 1.95, linewidth=1.8, edgecolor=RED, facecolor="none", linestyle="--"))
    ax.text(8.5, 4.18, "Foco Real Carvão (8 WPs)", color="#7F1D1D", fontsize=7.6, fontweight="bold", ha="center",
            bbox={"boxstyle": "round,pad=0.16", "fc": "white", "alpha": 0.78, "ec": "none"})
    ax.add_patch(patches.Rectangle((6.5, -0.45), 4.0, 1.95, linewidth=1.8, edgecolor=ORANGE, facecolor="none", linestyle="--"))
    ax.text(8.5, 1.25, "Foco Real Ferrugem (8 WPs)", color="#7C2D12", fontsize=7.6, fontweight="bold", ha="center",
            bbox={"boxstyle": "round,pad=0.16", "fc": "white", "alpha": 0.78, "ec": "none"})
    ax.set_xticks(range(n_cols))
    ax.set_xticklabels([f"C{c}" for c in range(n_cols)])
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels([f"L{r}" for r in range(n_rows)])
    ax.set_title("(a) Gabarito Real do Talhão (Severidade Verdadeira)")
    ax.set_xlabel("Coluna da Grade")
    ax.set_ylabel("Linha de Plantio")

    # (b) Mapa Espacial de Auditoria (VP / FN Carvão / FP Sadia / Outros Erros)
    ax = axes[0, 1]
    ax.set_facecolor("#F8FAFC")
    for i in range(len(records) - 1):
        r1, r2 = records[i], records[i + 1]
        ax.plot([r1["col"], r2["col"]], [r1["row"], r2["row"]], color="#CBD5E0", linestyle="--", linewidth=0.9, zorder=1)

    cnt_ok = cnt_fn_smut = cnt_fp_healthy = cnt_other = 0
    for r in records:
        if r["acerto"] == 1:
            cnt_ok += 1
            ax.scatter(r["col"], r["row"], c=TEAL, s=110, marker="o", edgecolors=DARK, linewidth=0.7, zorder=3)
        elif r["real"] == "smut":
            cnt_fn_smut += 1
            ax.scatter(r["col"], r["row"], c=RED, s=125, marker="X", edgecolors=DARK, linewidth=0.7, zorder=4)
        elif r["real"] == "Healthy Leaves":
            cnt_fp_healthy += 1
            ax.scatter(r["col"], r["row"], c=ORANGE, s=115, marker="^", edgecolors=DARK, linewidth=0.7, zorder=4)
        else:
            cnt_other += 1
            ax.scatter(r["col"], r["row"], c=PURPLE, s=100, marker="D", edgecolors=DARK, linewidth=0.7, zorder=4)
        ax.text(r["col"], r["row"] - 0.27, f"#{r['wp']}", ha="center", va="top", fontsize=6.2, color="#4A5568")

    ax.set_xticks(range(n_cols))
    ax.set_xticklabels([f"C{c}" for c in range(n_cols)])
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels([f"L{r}" for r in range(n_rows)])
    ax.set_xlim(-0.6, n_cols - 0.4)
    ax.set_ylim(-0.6, n_rows - 0.4)
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.set_title(f"(b) Auditoria Espacial v08 ({cnt_ok}/55 = {100*cnt_ok/55:.1f}% acertos)")
    ax.set_xlabel("Coluna da Grade")
    ax.set_ylabel("Linha de Plantio")
    leg_b = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=TEAL, markeredgecolor=DARK, markersize=8, label=f"Acerto ({cnt_ok})"),
        Line2D([0], [0], marker="X", color="w", markerfacecolor=RED, markeredgecolor=DARK, markersize=8.5, label=f"FN Carvão→Seca/Spot ({cnt_fn_smut})"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor=ORANGE, markeredgecolor=DARK, markersize=8.5, label=f"FP Sadia→Doença ({cnt_fp_healthy})"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor=PURPLE, markeredgecolor=DARK, markersize=7.5, label=f"Outros erros ({cnt_other})"),
    ]
    ax.legend(handles=leg_b, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=True, fontsize=7.6)

    # (c) Mapa de Calor de Entropia Espacial (Incerteza do Modelo)
    ax = axes[1, 0]
    im_c = ax.imshow(ent_smooth, cmap="YlGnBu", vmin=0.0, vmax=max(1.5, float(ent_grid.max())), origin="lower", aspect="auto", interpolation="bicubic")
    cbar_c = fig.colorbar(im_c, ax=ax, fraction=0.045, pad=0.03)
    cbar_c.set_label("Entropia de Shannon H (bits)")
    for r in records:
        if r["acerto"] == 0:
            edge = RED if r["conf"] >= 0.80 else DARK
            ax.scatter(r["col"], r["row"], s=85, facecolors="none", edgecolors=edge, marker="o", linewidth=1.7, zorder=4)
    ax.set_xticks(range(n_cols))
    ax.set_xticklabels([f"C{c}" for c in range(n_cols)])
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels([f"L{r}" for r in range(n_rows)])
    ax.set_title("(c) Incerteza Espacial: Entropia H (Anel Vermelho = Erro conf≥0,80)")
    ax.set_xlabel("Coluna da Grade")
    ax.set_ylabel("Linha de Plantio")

    # (d) Decomposição Completa da Parada HIL (4 componentes vs Meta 1.850 ms)
    ax = axes[1, 1]
    wps = np.array([r["wp"] for r in records])
    stab = np.array([r["stab_ms"] for r in records])
    dec = np.array([r["dec_ms"] for r in records])
    inf = np.array([r["inf_ms"] for r in records])
    tot = np.array([r["tot_ms"] for r in records])
    ovh = np.maximum(0.0, tot - (stab + dec + inf))

    ax.bar(wps, stab, color="#94A3B8", width=0.82, label=f"Estabilização ({stab.mean():.0f} ms)")
    ax.bar(wps, dec, bottom=stab, color=CYAN, width=0.82, label=f"Decodificação JPEG ({dec.mean():.0f} ms)")
    ax.bar(wps, inf, bottom=stab + dec, color=TEAL, width=0.82, label=f"Inferência INT8 ({inf.mean():.0f} ms)")
    ax.bar(wps, ovh, bottom=stab + dec + inf, color=ORANGE, width=0.82, label=f"Overhead Rede/WS/Log ({ovh.mean():.0f} ms)")
    ax.axhline(1850, color=RED, linestyle="--", linewidth=1.4, label="Meta do Relatório (1.850 ms)")
    ax.set_xlim(0.2, 55.8)
    ax.set_ylim(0, 2050)
    ax.set_xlabel("Número do Waypoint (Missão HIL em Serpentina)")
    ax.set_ylabel("Tempo Total de Parada (ms)")
    ax.set_title(f"(d) Decomposição Real do Ciclo de Parada (Média = {tot.mean():.1f} ms)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=True, fontsize=7.5)
    style_ax(ax, grid_axis="y")

    fig.suptitle("Painel HIL Auditado: Gabarito Real vs. Erros Espaciais, Entropia e Ciclo Completo (55 Waypoints, v08)", fontweight="bold", fontsize=12.6, y=0.985)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return {
        "ok": cnt_ok, "fn_smut": cnt_fn_smut, "fp_healthy": cnt_fp_healthy,
        "other_err": cnt_other, "mean_stab": float(stab.mean()),
        "mean_dec": float(dec.mean()), "mean_inf": float(inf.mean()),
        "mean_ovh": float(ovh.mean()), "mean_tot": float(tot.mean()),
    }


# -----------------------------------------------------------------------------
# Gráfico 10a: Dispersão decode_ms vs Tamanho JPEG (KB) e Megapixels
# -----------------------------------------------------------------------------
def chart_10a_decode_vs_jpeg(v11_data: dict[str, list[dict[str, Any]]], d1_root: Path, out_path: Path) -> dict[str, Any]:
    meta_cache: dict[Path, tuple[float, float]] = {}
    records_192, records_224 = [], []
    missing = 0

    for stem, target in [("v11_01_a035_r192_P1", records_192), ("v11_04_a035_r224_P1", records_224)]:
        for r in v11_data[stem]:
            if r["bloco"] != "D1":
                continue
            p = d1_root / r["subpasta_classe"] / r["arquivo"]
            if not p.is_file():
                missing += 1
                continue
            if p not in meta_cache:
                kb = p.stat().st_size / 1024.0
                with Image.open(p) as im:
                    w, h = im.size
                meta_cache[p] = (kb, (w * h) / 1e6)
            kb, mp = meta_cache[p]
            target.append({"cls": r["classe_esperada"], "dec_ms": r["decode_ms"], "kb": kb, "mp": mp})

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4))

    # Painel A: decode_ms vs Tamanho JPEG (KB) para 192x192
    for cls in CLASSES_V11:
        sub = [r for r in records_192 if r["cls"] == cls]
        ax1.scatter([r["kb"] for r in sub], [r["dec_ms"] for r in sub], s=24, alpha=0.72,
                    color=CLASS_V11_COLORS[cls], edgecolor="white", linewidth=0.35, label=cls)
    x_kb = np.array([r["kb"] for r in records_192])
    y_dec = np.array([r["dec_ms"] for r in records_192])
    slope, intercept = np.polyfit(x_kb, y_dec, 1)
    r_kb = float(np.corrcoef(x_kb, y_dec)[0, 1])
    xs_line = np.linspace(x_kb.min(), x_kb.max(), 100)
    ax1.plot(xs_line, slope * xs_line + intercept, color=DARK, linestyle="--", linewidth=1.4, label=f"Regressão (R²={r_kb**2:.3f})")
    ax1.set_xlabel("Tamanho do Arquivo JPEG (KB)")
    ax1.set_ylabel("Decodificação JPEG + BoxAvg (ms)")
    ax1.set_title("A) decode_ms vs. Tamanho do JPEG (α=0.35@192, D1)")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.4, ncol=2)
    style_ax(ax1)

    # Painel B: decode_ms vs Megapixels Originais (192x192 vs 224x224)
    mp1 = np.array([r["mp"] for r in records_192])
    d1 = np.array([r["dec_ms"] for r in records_192])
    mp2 = np.array([r["mp"] for r in records_224])
    d2 = np.array([r["dec_ms"] for r in records_224])
    r_mp1 = float(np.corrcoef(mp1, d1)[0, 1])
    r_mp2 = float(np.corrcoef(mp2, d2)[0, 1])
    ax2.scatter(mp1, d1, s=22, alpha=0.58, color=BLUE, edgecolor="none", label=f"Saída 192×192 (r={r_mp1:.3f}, R²={r_mp1**2:.3f})")
    ax2.scatter(mp2, d2, s=22, alpha=0.58, color=ORANGE, edgecolor="none", label=f"Saída 224×224 (r={r_mp2:.3f}, R²={r_mp2**2:.3f})")

    # Retas de tendência
    for mp_a, d_a, col in [(mp1, d1, BLUE), (mp2, d2, ORANGE)]:
        m, b = np.polyfit(mp_a, d_a, 1)
        xline = np.linspace(mp_a.min(), mp_a.max(), 100)
        ax2.plot(xline, m * xline + b, color=col, linestyle="--", linewidth=1.3)

    # Referências de sensores OV2640 dentro dos limites do eixo
    ymax_b = max(float(d1.max()), float(d2.max())) + 24.0
    ax2.set_ylim(38.0, ymax_b)
    for mp_ref, lbl_ref in [(0.0768, "QVGA"), (0.3072, "VGA"), (0.48, "SVGA")]:
        ax2.axvline(mp_ref, color="#718096", linestyle=":", linewidth=1.0, alpha=0.7)
        ax2.text(
            mp_ref, ymax_b - 6.0, lbl_ref, fontsize=6.9, color="#4A5568", rotation=90, va="top", ha="center",
            bbox={"boxstyle": "round,pad=0.10", "fc": "white", "ec": "none", "alpha": 0.85},
        )

    ax2.set_xlabel("Resolução Original da Imagem (Megapixels = W×H / 10⁶)")
    ax2.set_ylabel("Decodificação JPEG + BoxAvg (ms)")
    ax2.set_title("B) decode_ms vs. Megapixels: Degrau Fixo de 192 → 224 px")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.6)
    style_ax(ax2)

    fig.suptitle("Causa Física da Variação de decode_ms: Tamanho/Resolução do Arquivo vs. Classe Biológica (D1)", fontweight="bold", fontsize=12.4, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return {
        "r_kb_192": r_kb, "r2_kb_192": r_kb ** 2,
        "r_mp_192": r_mp1, "r2_mp_192": r_mp1 ** 2,
        "r_mp_224": r_mp2, "r2_mp_224": r_mp2 ** 2,
        "mean_delta_decode_ms": float(d2.mean() - d1.mean()),
        "missing": missing,
    }


# -----------------------------------------------------------------------------
# Gráfico 10b: Galeria Visual Top-K Extremos (Piores / Fronteira / Melhores)
# -----------------------------------------------------------------------------
def chart_10b_visual_gallery(v11_data: dict[str, list[dict[str, Any]]], d1_root: Path, out_path: Path) -> dict[str, Any]:
    d1 = [r for r in v11_data["v11_01_a035_r192_P1"] if r["bloco"] == "D1" and not math.isnan(r["margin"])]

    def attach_path(rows_list: list[dict[str, Any]], k: int):
        out = []
        for r in rows_list:
            p = d1_root / r["subpasta_classe"] / r["arquivo"]
            if p.is_file():
                out.append((r, p))
                if len(out) >= k:
                    break
        return out

    worst = attach_path(sorted(d1, key=lambda r: (r["margin"], -r["confianca"])), 6)
    boundary = attach_path(sorted(d1, key=lambda r: abs(r["margin"])), 6)

    # 1 melhor caso de cada uma das 6 classes para diversidade visual
    best = []
    for cls in CLASSES_V11:
        cls_rows = [r for r in d1 if r["classe_esperada"] == cls and r["correto_top1"] == 1]
        cls_rows.sort(key=lambda r: (-r["margin"], r["entropia_shannon"]))
        picked = attach_path(cls_rows, 1)
        if picked:
            best.append(picked[0])

    grid_rows = [
        ("Piores Casos\n(Menor Margem)", worst, RED),
        ("Casos de Fronteira\n(|Margem| ≈ 0)", boundary, ORANGE),
        ("Melhores Casos\n(1 por classe)", best, TEAL),
    ]

    fig, axes = plt.subplots(3, 6, figsize=(15.8, 9.2))
    for ri, (rlabel, items, border_col) in enumerate(grid_rows):
        for ci in range(6):
            ax = axes[ri, ci]
            if ci < len(items):
                rec, p = items[ci]
                with Image.open(p) as im:
                    ax.imshow(im.convert("RGB"))
                fname = rec["arquivo"]
                if len(fname) > 22:
                    fname = fname[:19] + "..."
                status_col = RED if rec["correto_top1"] == 0 else TEAL
                ax.set_title(
                    f"{rec['classe_esperada']} → {rec['classe_predita']}\n"
                    f"conf={rec['confianca']:.2f} | m={rec['margin']:+.2f} | H={rec['entropia_shannon']:.2f}\n"
                    f"{fname}",
                    fontsize=7.0,
                    color=status_col,
                    pad=4,
                )
                for sp in ax.spines.values():
                    sp.set_visible(True)
                    sp.set_edgecolor(status_col if ri != 1 else border_col)
                    sp.set_linewidth(2.4)
            ax.set_xticks([])
            ax.set_yticks([])
            if ci == 0:
                ax.set_ylabel(rlabel, fontsize=9.5, fontweight="bold", color=border_col, labelpad=8)

    fig.suptitle(
        "Galeria Visual de Extremos em D1 — Campeão Tempo Real (MobileNetV2 α=0.35@192, ESP32-S3)",
        fontweight="bold", fontsize=12.8, y=0.985,
    )
    fig.text(
        0.5, 0.008,
        "Achado da inspeção visual (D1, n=360): 99 imagens (27,5%) são em tons de cinza e concentram 24/45 erros (53,3%) — "
        "acurácia de 75,8% (cinza) vs. 92,0% (cor). Artefatos de borda também ocorrem em 'rotated_*'.",
        ha="center", fontsize=8.4, color=RED, fontweight="bold",
        bbox={"boxstyle": "round,pad=0.30", "fc": "#FFF5F5", "ec": RED, "lw": 0.8},
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.955))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return {
        "worst_files": [r["arquivo"] for r, _ in worst],
        "boundary_files": [r["arquivo"] for r, _ in boundary],
        "best_files": [r["arquivo"] for r, _ in best],
    }


# -----------------------------------------------------------------------------
# Índice Markdown consolidado
# -----------------------------------------------------------------------------
def write_index_md(out_dir: Path, stats: dict[str, Any]) -> None:
    s1 = stats["c01"]
    s2 = stats["c02"]
    s3 = stats["c03"]
    s4 = stats["c04"]
    s5 = stats["c05"]
    s6 = stats["c06"]
    s7 = stats["c07"]
    s8 = stats["c08"]
    s9 = stats["c09"]
    s10a = stats["c10a"]

    lines = [
        "# Índice dos Gráficos Analíticos de Pesquisa (Dados Reais Acumulados)",
        "",
        f"**Gerado em:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ",
        "**Script gerador:** [`scripts/generate_research_analytics_charts.py`](../../../scripts/generate_research_analytics_charts.py)  ",
        "**CSV de auditoria de paridade:** [`paridade_pc_vs_esp32_D1_360.csv`](paridade_pc_vs_esp32_D1_360.csv)",
        "",
        "| # | Arquivo | Achado Principal Medido |",
        "| :-: | :--- | :--- |",
        f"| 01 | `01_rejeicao_seletiva_e_calibracao_ece.png` | Em `D1`, `conf ≥ 0,80` no `α=0.35@224` atinge **{s1['α=0.35@224']['thr_0.80']['accuracy_pct']:.1f}%** de acerto com **{s1['α=0.35@224']['thr_0.80']['coverage_pct']:.1f}%** de cobertura (`ECE D1={s1['α=0.35@224']['ece_D1_pct']:.2f}%` vs. `ECE D2_B1={s1['α=0.35@224']['ece_D2_B1_pct']:.2f}%`). |",
        f"| 02 | `02_curvas_roc_ood_por_regime.png` | No `α=0.35@192`, `AUROC D1 vs OOD (-Entropia)` = **{s2['champ_roc']['D1 vs OOD (-Entropia)']:.1f}%**, `D2_B1 vs OOD` = **{s2['champ_roc']['D2_B1 vs OOD (-Entropia)']:.1f}%**, mistura `D1+D2_B1` (Benchmark 09) = **{s2['champ_roc']['Mistura D1+D2_B1 vs OOD (Conf.)']:.1f}%**. |",
        f"| 03 | `03_heatmap_cross_domain_e_afinidade_d2.png` | Em `α=0.35@224`, `D2_B1` = **{s3['v11_04_a035_r224_P1']['d2b1_acc_pct']:.1f}%**, `RedRot` absorve **{s3['v11_04_a035_r224_P1']['redrot_attractor_pct']:.1f}%** das amostras de `D2` e `Viral Disease → Mosaic` = **{s3['v11_04_a035_r224_P1']['viral_to_mosaic_pct']:.1f}%**. |",
        f"| 04 | `04_pareto_silicio_real_e_memoria_n16r8.png` | Corrige estimativas Colab com medições em silício (`01`: **{s4['models'][0]['inf_real']:.1f} ms** vs `02`: **{s4['models'][1]['inf_real']:.1f} ms** vs `04`: **{s4['models'][3]['inf_real']:.1f} ms**); mostra inversão `02 ↔ 04` e SRAM interna livre mín. de `54,2 KB`. |",
        f"| 05 | `05_auditoria_anti_leakage_dataset_v11.png` | `{s5['bruto']}` brutas → `{s5['limpos']}` limpas (`-{s5['dups_md5']}` MD5) → `{s5['grupos']}` grupos `dHash D4` (`{s5['train']}` treino / `{s5['val']}` val / `{s5['test']}` teste, `0%` leakage). |",
        f"| 06 | `06_paridade_numerica_pc_vs_esp32s3.png` | Paridade em `D1` (n={s6['α=0.35@192']['n_valid']}): `α=0.35@192` match **{s6['α=0.35@192']['match_pct']:.2f}%** (`MAE={s6['α=0.35@192']['mae']:.4f}`, `r={s6['α=0.35@192']['r']:.4f}`); `α=0.35@224` match **{s6['α=0.35@224']['match_pct']:.2f}%** (`MAE={s6['α=0.35@224']['mae']:.4f}`). |",
        f"| 07 | `07_gantt_dualcore_e_estabilidade_termica.png` | Gantt real 2 frames (`T1` {s7['t1_cycle']:.0f} ms → `T6` {s7['t6_cycle']:.0f} ms / `v11_01` {s7['v11_01_cycle']:.0f} ms) e `7.200` inferências contínuas entre **{s7['temp_min_c']:.1f}–{s7['temp_max_c']:.1f} °C** (folga térmica **{75.0 - s7['temp_max_c']:.1f} °C**). |",
        f"| 08 | `08_ablacao_fatorial_jpegdraw_e_bias_dc.png` | Viés DC `M0` = **{s8['bias_m0']:+.2f} LSB** vs `M7` = **{s8['bias_m7']:+.2f} LSB**; ganho isolado `M0→M7` em `v08 limpo` = **{s8['m7_v08_limpo']-s8['m0_v08_limpo']:+.2f} pp**, ganho limpeza MD5 (`v08 M7`) = **{s8['m7_v08_limpo']-s8['m7_v08_bruto']:+.2f} pp**. |",
        f"| 09 | `09_painel_hil_gabarito_predito_entropia.png` | Auditoria HIL: **{s9['ok']}/55** acertos, **{s9['fn_smut']}** FN de Carvão, **{s9['fp_healthy']}** FP de Sadia; ciclo total médio = **{s9['mean_tot']:.1f} ms** (`{s9['mean_stab']:.0f}+{s9['mean_dec']:.0f}+{s9['mean_inf']:.0f}+{s9['mean_ovh']:.0f}` ms) vs meta `1.850 ms`. |",
        f"| 10a | `10a_latencia_decode_vs_tamanho_jpeg.png` | Correlação `decode_ms` vs KB (`R²={s10a['r2_kb_192']:.3f}`) e vs Megapixels (`R²={s10a['r2_mp_192']:.3f}` em 192px / `R²={s10a['r2_mp_224']:.3f}` em 224px); degrau fixo médio = **+{s10a['mean_delta_decode_ms']:.1f} ms**. |",
        "| 10b | `10b_galeria_visual_extremos_D1.png` | Galeria `3×6` com miniaturas reais de `D1` (piores margens, fronteira e 1 melhor exemplo por classe) para `α=0.35@192`. |",
        "",
    ]
    (out_dir / "INDICE_GRAFICOS_PESQUISA.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Gera os 11 novos gráficos analíticos de pesquisa (dados reais acumulados).")
    parser.add_argument(
        "--out-dir",
        default=str(REPO_ROOT / "docs" / "05_testes_de_desempenho" / "graficos_analiticos_pesquisa"),
        help="Diretório de saída dos gráficos e índice.",
    )
    parser.add_argument(
        "--d1-root",
        default="/home/victor/Documents/datasets/Sugarcane Plant Diseases Dataset/Sugarcane_leafs",
        help="Caminho raiz do dataset D1 (para paridade, metadados JPEG e galeria).",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    d1_root = Path(args.d1_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    apply_style()

    print("[1/11] Carregando CSVs v11 (7.200 inferências reais)...")
    v11_data = load_v11_all()
    stats: dict[str, Any] = {}

    print("[2/11] Gerando 01_rejeicao_seletiva_e_calibracao_ece.png...")
    stats["c01"] = chart_01_selective_and_calibration(v11_data, out_dir / "01_rejeicao_seletiva_e_calibracao_ece.png")

    print("[3/11] Gerando 02_curvas_roc_ood_por_regime.png...")
    stats["c02"] = chart_02_roc_ood_regimes(v11_data, out_dir / "02_curvas_roc_ood_por_regime.png")

    print("[4/11] Gerando 03_heatmap_cross_domain_e_afinidade_d2.png...")
    stats["c03"] = chart_03_cross_domain_heatmap(v11_data, out_dir / "03_heatmap_cross_domain_e_afinidade_d2.png")

    print("[5/11] Gerando 04_pareto_silicio_real_e_memoria_n16r8.png...")
    stats["c04"] = chart_04_pareto_and_memory_real(v11_data, out_dir / "04_pareto_silicio_real_e_memoria_n16r8.png")

    print("[6/11] Gerando 05_auditoria_anti_leakage_dataset_v11.png...")
    stats["c05"] = chart_05_anti_leakage_audit(out_dir / "05_auditoria_anti_leakage_dataset_v11.png")

    print("[7/11] Gerando 06_paridade_numerica_pc_vs_esp32s3.png (+ CSV D1 360)...")
    stats["c06"] = chart_06_silicon_parity(
        v11_data,
        d1_root,
        out_dir / "06_paridade_numerica_pc_vs_esp32s3.png",
        out_dir / "paridade_pc_vs_esp32_D1_360.csv",
    )

    print("[8/11] Gerando 07_gantt_dualcore_e_estabilidade_termica.png...")
    stats["c07"] = chart_07_gantt_and_thermal(v11_data, out_dir / "07_gantt_dualcore_e_estabilidade_termica.png")

    print("[9/11] Gerando 08_ablacao_fatorial_jpegdraw_e_bias_dc.png...")
    stats["c08"] = chart_08_jpegdraw_ablation(out_dir / "08_ablacao_fatorial_jpegdraw_e_bias_dc.png")

    print("[10/11] Gerando 09_painel_hil_gabarito_predito_entropia.png...")
    stats["c09"] = chart_09_hil_audit_panel(out_dir / "09_painel_hil_gabarito_predito_entropia.png")

    print("[11/11] Gerando 10a_latencia_decode_vs_tamanho_jpeg.png e 10b_galeria_visual_extremos_D1.png...")
    stats["c10a"] = chart_10a_decode_vs_jpeg(v11_data, d1_root, out_dir / "10a_latencia_decode_vs_tamanho_jpeg.png")
    stats["c10b"] = chart_10b_visual_gallery(v11_data, d1_root, out_dir / "10b_galeria_visual_extremos_D1.png")

    write_index_md(out_dir, stats)

    print("\n=== RESUMO NUMÉRICO VERIFICADO ===")
    print(f"  01 Rejeição D1 (α=0.35@224, conf≥0.80): cov={stats['c01']['α=0.35@224']['thr_0.80']['coverage_pct']:.1f}%, acc={stats['c01']['α=0.35@224']['thr_0.80']['accuracy_pct']:.1f}% | ECE D1={stats['c01']['α=0.35@224']['ece_D1_pct']:.2f}% vs D2_B1={stats['c01']['α=0.35@224']['ece_D2_B1_pct']:.2f}%")
    print(f"  02 AUROC (α=0.35@192): D1(-H)={stats['c02']['champ_roc']['D1 vs OOD (-Entropia)']:.1f}%, D1(conf)={stats['c02']['champ_roc']['D1 vs OOD (Confiança)']:.1f}%, D2_B1(-H)={stats['c02']['champ_roc']['D2_B1 vs OOD (-Entropia)']:.1f}%, Mix(D1+D2_B1)={stats['c02']['champ_roc']['Mistura D1+D2_B1 vs OOD (Conf.)']:.1f}%")
    print(f"  03 Cross-Domain (α=0.35@224): D2_B1={stats['c03']['v11_04_a035_r224_P1']['d2b1_acc_pct']:.1f}%, RedRot={stats['c03']['v11_04_a035_r224_P1']['redrot_attractor_pct']:.1f}%, Viral→Mosaic={stats['c03']['v11_04_a035_r224_P1']['viral_to_mosaic_pct']:.1f}%")
    print(f"  05 Auditoria MD5/dHash: {stats['c05']['bruto']} -> {stats['c05']['limpos']} -> {stats['c05']['grupos']} grupos")
    print(f"  06 Paridade D1: 01={stats['c06']['α=0.35@192']['match_pct']:.2f}% (MAE={stats['c06']['α=0.35@192']['mae']:.4f}, r={stats['c06']['α=0.35@192']['r']:.4f}) | 04={stats['c06']['α=0.35@224']['match_pct']:.2f}% (MAE={stats['c06']['α=0.35@224']['mae']:.4f})")
    print(f"  07 Térmica 7.200 infs: {stats['c07']['temp_min_c']:.1f}–{stats['c07']['temp_max_c']:.1f} °C")
    print(f"  08 JPEGDraw: bias M0={stats['c08']['bias_m0']:+.2f}, M7={stats['c08']['bias_m7']:+.2f} | v08 limpo M0={stats['c08']['m0_v08_limpo']:.2f}% vs M7={stats['c08']['m7_v08_limpo']:.2f}%")
    print(f"  09 HIL 55 WPs: ok={stats['c09']['ok']}, FN_smut={stats['c09']['fn_smut']}, FP_healthy={stats['c09']['fp_healthy']}, ciclo={stats['c09']['mean_tot']:.1f} ms")
    print(f"  10a Decode corr: R²(KB,192)={stats['c10a']['r2_kb_192']:.3f}, R²(MP,192)={stats['c10a']['r2_mp_192']:.3f}, R²(MP,224)={stats['c10a']['r2_mp_224']:.3f}, Δ224-192=+{stats['c10a']['mean_delta_decode_ms']:.1f} ms")
    print(f"\n[SUCESSO] 11 gráficos + CSV + índice gerados em: {out_dir}")


if __name__ == "__main__":
    main()
