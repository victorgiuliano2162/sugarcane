#!/usr/bin/env python3
"""
M3.4 / M12 — Gerador de Boxplots por Classe e Analise de Melhores e Piores Casos (alem da Media)

Compativel com:
  - CSVs de silicio v11 ja existentes em docs/05_testes_de_desempenho/dados/v11_0*_P1.csv
  - CSVs futuros da v12 (silicio e treino/teste offline), com suporte automatico para:
      * Gap de quantizacao F32 -> INT8 por amostra e por classe (quando houver colunas F32)
      * Boxplots multi-seed por classe (quando houver coluna 'seed' com >= 2 seeds)
      * Galeria visual Top-K melhores / piores / fronteira (quando --dataset-root for informado)

Dependencias: apenas stdlib + numpy + matplotlib (+ Pillow opcional para galeria de imagens).

Exemplo (Baseline v11 completo):
  .venv/bin/python scripts/plot_class_distributions_and_extremes.py \
      --csvs docs/05_testes_de_desempenho/dados/v11_0*_P1.csv \
      --champion v11_01_a035_r192_P1 \
      --out-dir docs/05_testes_de_desempenho/graficos_v11_baseline
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# Paleta limpa e consistente para publicacao tecnica/academica
COLOR_OK = "#1b9e77"
COLOR_ERR = "#d95f02"
COLOR_CRIT = "#c62828"
COLOR_BLUE = "#2b6cb0"
COLOR_PURPLE = "#6b46c1"
COLOR_GRAY = "#4a5568"
COLOR_GOLD = "#d69e2e"


def safe_float(val: Any, default: float = math.nan) -> float:
    if val is None or val == "":
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def safe_int(val: Any, default: int = 0) -> int:
    if val is None or val == "":
        return default
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return default


def parse_probabilities(raw: str | None) -> dict[str, float]:
    """Extrai mapa {label: score} da coluna JSON 'todas_probabilidades'."""
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            out: dict[str, float] = {}
            for item in parsed:
                if isinstance(item, dict) and "label" in item and "score" in item:
                    out[str(item["label"])] = float(item["score"])
            return out
        if isinstance(parsed, dict):
            return {str(k): float(v) for k, v in parsed.items()}
    except Exception:
        return {}
    return {}


def load_csv_records(csv_path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    model_id = csv_path.stem
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            probs = parse_probabilities(row.get("todas_probabilidades"))
            y_true = (row.get("classe_esperada") or "").strip()
            y_pred = (row.get("classe_predita") or "").strip()
            conf = safe_float(row.get("confianca"))
            ent = safe_float(row.get("entropia_shannon"))
            correct_top1 = safe_int(row.get("correto_top1"))

            # Probabilidade atribuida a classe verdadeira e margem de decisao
            prob_true = safe_float(row.get("prob_true"))
            if math.isnan(prob_true) and y_true and probs:
                prob_true = probs.get(y_true, math.nan)

            margin = safe_float(row.get("margin"))
            if math.isnan(margin) and not math.isnan(prob_true) and probs:
                other_scores = [v for k, v in probs.items() if k != y_true]
                max_other = max(other_scores) if other_scores else 0.0
                margin = prob_true - max_other

            # Campos opcionais v12 (F32 vs INT8 e multi-seed)
            prob_true_f32 = safe_float(row.get("prob_true_f32"))
            gap_f32_int8 = (
                prob_true - prob_true_f32
                if not math.isnan(prob_true) and not math.isnan(prob_true_f32)
                else math.nan
            )
            correct_f32 = row.get("correto_top1_f32")
            flip_f32_to_int8 = (
                safe_int(correct_f32) == 1 and correct_top1 == 0
                if correct_f32 not in (None, "")
                else False
            )

            records.append(
                {
                    "model_id": model_id,
                    "bloco": (row.get("bloco") or "ALL").strip(),
                    "subpasta_classe": (row.get("subpasta_classe") or "").strip(),
                    "arquivo": (row.get("arquivo") or "").strip(),
                    "classe_esperada": y_true,
                    "classe_predita": y_pred,
                    "top2_predita": (row.get("top2_predita") or "").strip(),
                    "confianca": conf,
                    "entropia_shannon": ent,
                    "correto_top1": correct_top1,
                    "correto_top2": safe_int(row.get("correto_top2")),
                    "prob_true": prob_true,
                    "margin": margin,
                    "prob_true_f32": prob_true_f32,
                    "gap_f32_int8": gap_f32_int8,
                    "flip_f32_to_int8": flip_f32_to_int8,
                    "seed": (row.get("seed") or "").strip(),
                    "decode_ms": safe_float(row.get("decode_ms")),
                    "inferencia_ms": safe_float(row.get("inferencia_ms")),
                    "total_dev_ms": safe_float(row.get("total_dev_ms")),
                    "rtt_ms": safe_float(row.get("rtt_ms")),
                    "chip_temp_c": safe_float(row.get("chip_temp_c")),
                }
            )
    return records


def summarize_quantiles(values: list[float]) -> dict[str, float]:
    clean = np.array([v for v in values if not math.isnan(v)], dtype=float)
    if clean.size == 0:
        return {k: math.nan for k in ["n", "min", "p5", "q1", "median", "mean", "q3", "p95", "max", "iqr", "std"]}
    q1 = float(np.percentile(clean, 25))
    q3 = float(np.percentile(clean, 75))
    return {
        "n": int(clean.size),
        "min": float(np.min(clean)),
        "p5": float(np.percentile(clean, 5)),
        "q1": q1,
        "median": float(np.percentile(clean, 50)),
        "mean": float(np.mean(clean)),
        "q3": q3,
        "p95": float(np.percentile(clean, 95)),
        "max": float(np.max(clean)),
        "iqr": q3 - q1,
        "std": float(np.std(clean)),
    }


def short_model_label(model_id: str) -> str:
    # Ex.: v11_01_a035_r192_P1 -> a0.35@192
    parts = model_id.split("_")
    alpha = next((p for p in parts if p.startswith("a") and p[1:].isdigit()), "")
    res = next((p for p in parts if p.startswith("r") and p[1:].isdigit()), "")
    if alpha and res:
        a_val = f"0.{alpha[2:]}" if alpha[1:].startswith("0") else alpha[1:]
        return f"α={a_val}@{res[1:]}"
    return model_id


def style_axes(ax: plt.Axes) -> None:
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#cbd5e0")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def draw_annotated_boxplot(
    ax: plt.Axes,
    groups: list[list[float]],
    labels: list[str],
    correct_flags: list[list[int]] | None = None,
    ylabel: str = "",
    title: str = "",
    hline: float | None = None,
    danger_below: float | None = None,
    ylim: tuple[float, float] | None = None,
) -> None:
    positions = np.arange(1, len(groups) + 1)
    clean_groups = [[v for v in g if not math.isnan(v)] for g in groups]

    bp = ax.boxplot(
        clean_groups,
        positions=positions,
        widths=0.52,
        patch_artist=True,
        showfliers=False,
        whis=(5, 95),  # Bigodes P5-P95 para evidenciar caudas + pontos reais para Min/Max
        medianprops={"color": "#1a202c", "linewidth": 2.0},
        whiskerprops={"color": "#4a5568", "linewidth": 1.2},
        capprops={"color": "#4a5568", "linewidth": 1.2},
    )
    for patch in bp["boxes"]:
        patch.set_facecolor("#edf2f7")
        patch.set_edgecolor("#4a5568")
        patch.set_linewidth(1.1)

    rng = np.random.default_rng(42)
    for idx, (vals, pos) in enumerate(zip(groups, positions)):
        xs_ok, ys_ok, xs_err, ys_err = [], [], [], []
        flags = correct_flags[idx] if correct_flags is not None else [1] * len(vals)
        for v, fl in zip(vals, flags):
            if math.isnan(v):
                continue
            jitter = rng.uniform(-0.16, 0.16)
            if fl == 1:
                xs_ok.append(pos + jitter)
                ys_ok.append(v)
            else:
                xs_err.append(pos + jitter)
                ys_err.append(v)

        if xs_ok:
            ax.scatter(xs_ok, ys_ok, s=16, alpha=0.50, color=COLOR_OK, edgecolors="none", label="Acerto" if idx == 0 else None, zorder=3)
        if xs_err:
            ax.scatter(xs_err, ys_err, s=24, alpha=0.85, color=COLOR_CRIT, marker="x", linewidths=1.2, label="Erro" if idx == 0 else None, zorder=4)

        arr = np.array([v for v in vals if not math.isnan(v)], dtype=float)
        if arr.size > 0:
            mean_v = float(np.mean(arr))
            min_v = float(np.min(arr))
            ax.scatter([pos], [mean_v], marker="D", s=42, color=COLOR_BLUE, edgecolor="white", linewidth=0.7,
                       label="Média" if idx == 0 else None, zorder=5)
            # Marca explicita do pior caso (Min)
            ax.scatter([pos], [min_v], marker="v", s=34, color=COLOR_ERR, edgecolor="black", linewidth=0.5,
                       label="Pior caso (Min)" if idx == 0 else None, zorder=5)

    if danger_below is not None and ylim is not None:
        ax.axhspan(ylim[0], danger_below, color="#fed7d7", alpha=0.35, zorder=0, label=f"Zona crítica (< {danger_below})")
    if hline is not None:
        ax.axhline(hline, color="#2d3748", linestyle=":", linewidth=1.3, zorder=2)

    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=9.5)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(title, fontweight="bold", fontsize=11)
    if ylim is not None:
        ax.set_ylim(*ylim)
    style_axes(ax)


def plot_prob_and_margin_boxplots(records: list[dict[str, Any]], model_id: str, bloco: str, out_path: Path) -> None:
    sub = [r for r in records if r["bloco"] == bloco and r["classe_esperada"]]
    if not sub:
        return
    classes = sorted({r["classe_esperada"] for r in sub})

    prob_groups, margin_groups, flags_groups, labels = [], [], [], []
    for cls in classes:
        cls_rows = [r for r in sub if r["classe_esperada"] == cls]
        acc = 100.0 * sum(r["correto_top1"] for r in cls_rows) / max(1, len(cls_rows))
        labels.append(f"{cls}\n(n={len(cls_rows)}, {acc:.1f}%)")
        prob_groups.append([r["prob_true"] for r in cls_rows])
        margin_groups.append([r["margin"] for r in cls_rows])
        flags_groups.append([r["correto_top1"] for r in cls_rows])

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2))
    draw_annotated_boxplot(
        axes[0],
        prob_groups,
        labels,
        flags_groups,
        ylabel="Probabilidade na classe verdadeira p(y_true)",
        title=f"A) Distribuição de p(y_true) por Classe — {bloco} ({short_model_label(model_id)})",
        hline=0.5,
        ylim=(-0.03, 1.05),
    )
    draw_annotated_boxplot(
        axes[1],
        margin_groups,
        labels,
        flags_groups,
        ylabel="Margem de Decisão: p(y_true) − max p(outras)",
        title=f"B) Margem de Decisão por Classe (Erros < 0) — {bloco} ({short_model_label(model_id)})",
        hline=0.0,
        danger_below=-0.5,
        ylim=(-1.05, 1.05),
    )

    handles, leg_labels = axes[1].get_legend_handles_labels()
    # Deduplica entradas de legenda mantendo ordem
    seen = {}
    for h, l in zip(handles, leg_labels):
        if l not in seen:
            seen[l] = h
    fig.legend(seen.values(), seen.keys(), loc="lower center", ncol=min(6, len(seen)), frameon=True, fontsize=9)
    fig.suptitle(
        f"Boxplots por Classe (Bigodes P5–P95, Mediana vs. Média e Pior Caso) — {model_id}",
        fontweight="bold",
        fontsize=12.5,
        y=0.98,
    )
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_entropy_and_regimes(records: list[dict[str, Any]], model_id: str, bloco: str, out_path: Path) -> None:
    sub = [r for r in records if r["bloco"] == bloco and r["classe_esperada"]]
    if not sub:
        return
    classes = sorted({r["classe_esperada"] for r in sub})

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8))

    # Painel A: Entropia por classe separando Acertos vs Erros (com pontos individuais)
    ax = axes[0]
    pos_base = np.arange(len(classes)) * 2.3
    width = 0.72
    rng_j = np.random.default_rng(7)
    x_lbls = []
    for idx, cls in enumerate(classes):
        ok_ent = [r["entropia_shannon"] for r in sub if r["classe_esperada"] == cls and r["correto_top1"] == 1 and not math.isnan(r["entropia_shannon"])]
        err_ent = [r["entropia_shannon"] for r in sub if r["classe_esperada"] == cls and r["correto_top1"] == 0 and not math.isnan(r["entropia_shannon"])]
        x_lbls.append(f"{cls}\n({len(ok_ent)}ok / {len(err_ent)}err)")

        if ok_ent:
            bp1 = ax.boxplot([ok_ent], positions=[pos_base[idx] - 0.38], widths=width, patch_artist=True, whis=(5, 95), showfliers=False,
                             medianprops={"color": "#1a202c", "linewidth": 1.8})
            bp1["boxes"][0].set_facecolor("#c6f6d5")
            bp1["boxes"][0].set_edgecolor(COLOR_OK)
            ax.scatter(pos_base[idx] - 0.38 + rng_j.uniform(-0.14, 0.14, len(ok_ent)), ok_ent, s=11, alpha=0.45, color=COLOR_OK, zorder=3)
        if err_ent:
            bp2 = ax.boxplot([err_ent], positions=[pos_base[idx] + 0.38], widths=width, patch_artist=True, whis=(5, 95), showfliers=False,
                             medianprops={"color": "#1a202c", "linewidth": 1.8})
            bp2["boxes"][0].set_facecolor("#fed7d7")
            bp2["boxes"][0].set_edgecolor(COLOR_CRIT)
            ax.scatter(pos_base[idx] + 0.38 + rng_j.uniform(-0.14, 0.14, len(err_ent)), err_ent, s=18, alpha=0.80, color=COLOR_CRIT, marker="x", linewidths=1.0, zorder=4)

    ax.set_xticks(pos_base)
    ax.set_xticklabels(x_lbls, rotation=18, ha="right", fontsize=8.8)
    ax.set_ylabel("Entropia de Shannon (bits)")
    ax.set_title(f"A) Entropia por Classe: Acertos vs. Erros ({bloco})", fontweight="bold", fontsize=11)
    # Legenda manual limpa
    ax.scatter([], [], marker="s", s=70, color="#c6f6d5", edgecolor=COLOR_OK, label="Acertos (Top-1)")
    ax.scatter([], [], marker="s", s=70, color="#fed7d7", edgecolor=COLOR_CRIT, label="Erros (baixa entropia = superconfiança)")
    ax.legend(loc="upper right", fontsize=8.3, frameon=True)
    style_axes(ax)

    # Painel B: Confiança máxima por regime/bloco (distingue blocos sem gabarito / OOD)
    ax2 = axes[1]
    order_pref = ["D1", "D3", "D2_B1", "D2_B2", "D2_B3", "D2-B1", "D2-B2", "D2-B3"]
    blocos_present = [b for b in order_pref if any(r["bloco"] == b for r in records)]
    for b in sorted({r["bloco"] for r in records}):
        if b not in blocos_present:
            blocos_present.append(b)

    positions = np.arange(1, len(blocos_present) + 1)
    conf_groups = [[r["confianca"] for r in records if r["bloco"] == b] for b in blocos_present]
    bp_b = ax2.boxplot(
        conf_groups, positions=positions, widths=0.52, patch_artist=True, showfliers=False, whis=(5, 95),
        medianprops={"color": "#1a202c", "linewidth": 2.0},
        whiskerprops={"color": "#4a5568", "linewidth": 1.2},
        capprops={"color": "#4a5568", "linewidth": 1.2},
    )
    b_labels = []
    ood_blocks = {"D2_B2", "D2_B3", "D2-B2", "D2-B3"}
    legend_flags = {"ok": False, "err": False, "ood": False, "mean": False}
    for idx, (b, pos) in enumerate(zip(blocos_present, positions)):
        b_rows = [r for r in records if r["bloco"] == b]
        is_ood = (b in ood_blocks) or all(not r["classe_esperada"] for r in b_rows)
        if is_ood:
            bp_b["boxes"][idx].set_facecolor("#e9d8fd")
            bp_b["boxes"][idx].set_edgecolor(COLOR_PURPLE)
            hi_pct = 100.0 * sum(1 for r in b_rows if r["confianca"] >= 0.80) / max(1, len(b_rows))
            b_labels.append(f"{b}\n(n={len(b_rows)}, ≥0.8: {hi_pct:.0f}%)")
            vals = [r["confianca"] for r in b_rows]
            ax2.scatter(pos + rng_j.uniform(-0.16, 0.16, len(vals)), vals, s=18, alpha=0.65,
                        color=COLOR_PURPLE, marker="d", label="Sem gabarito / OOD (superconfiança)" if not legend_flags["ood"] else None, zorder=3)
            legend_flags["ood"] = True
        else:
            bp_b["boxes"][idx].set_facecolor("#edf2f7")
            bp_b["boxes"][idx].set_edgecolor("#4a5568")
            acc = 100.0 * sum(r["correto_top1"] for r in b_rows) / max(1, len(b_rows))
            b_labels.append(f"{b}\n(n={len(b_rows)}, acc={acc:.1f}%)")
            ok_v = [r["confianca"] for r in b_rows if r["correto_top1"] == 1]
            err_v = [r["confianca"] for r in b_rows if r["correto_top1"] == 0]
            if ok_v:
                ax2.scatter(pos + rng_j.uniform(-0.16, 0.16, len(ok_v)), ok_v, s=15, alpha=0.50,
                            color=COLOR_OK, edgecolors="none", label="Acerto (in-domain / shift)" if not legend_flags["ok"] else None, zorder=3)
                legend_flags["ok"] = True
            if err_v:
                ax2.scatter(pos + rng_j.uniform(-0.16, 0.16, len(err_v)), err_v, s=22, alpha=0.80,
                            color=COLOR_CRIT, marker="x", linewidths=1.1, label="Erro (in-domain / shift)" if not legend_flags["err"] else None, zorder=4)
                legend_flags["err"] = True
        arr = np.array([r["confianca"] for r in b_rows if not math.isnan(r["confianca"])], dtype=float)
        if arr.size > 0:
            ax2.scatter([pos], [float(np.mean(arr))], marker="D", s=40, color=COLOR_BLUE, edgecolor="white", linewidth=0.7,
                        label="Média" if not legend_flags["mean"] else None, zorder=5)
            legend_flags["mean"] = True

    ax2.axhline(0.80, color="#2d3748", linestyle=":", linewidth=1.3, zorder=2, label="Limiar conf = 0,80")
    ax2.set_xticks(positions)
    ax2.set_xticklabels(b_labels, rotation=16, ha="right", fontsize=8.8)
    ax2.set_ylabel("Confiança Máxima Predita max p(c)")
    ax2.set_title("B) Confiança por Regime (Domínio vs. Shift vs. OOD)", fontweight="bold", fontsize=11)
    ax2.set_ylim(0.0, 1.05)
    ax2.legend(loc="lower left", fontsize=7.6, frameon=True, framealpha=0.94)
    style_axes(ax2)

    fig.suptitle(f"Incerteza, Superconfiança e Regimes de Avaliação — {model_id}", fontweight="bold", fontsize=12.5, y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_latency_boxplots(records: list[dict[str, Any]], model_id: str, bloco: str, out_path: Path) -> None:
    sub = [r for r in records if r["bloco"] == bloco and r["classe_esperada"]]
    if not sub:
        return
    classes = sorted({r["classe_esperada"] for r in sub})

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8))

    for ax, field, label in [
        (axes[0], "decode_ms", "Decodificação JPEG + BoxAvg (ms)"),
        (axes[1], "total_dev_ms", "Ciclo On-Chip Total: Decode + Inferência (ms)"),
    ]:
        groups = [[r[field] for r in sub if r["classe_esperada"] == c and not math.isnan(r[field])] for c in classes]
        positions = np.arange(1, len(classes) + 1)
        bp = ax.boxplot(
            groups,
            positions=positions,
            widths=0.52,
            patch_artist=True,
            whis=(5, 95),
            medianprops={"color": "#1a202c", "linewidth": 2.0},
            flierprops={"marker": "o", "markersize": 4.2, "markerfacecolor": COLOR_ERR, "alpha": 0.75},
        )
        for patch in bp["boxes"]:
            patch.set_facecolor("#ebf8ff")
            patch.set_edgecolor(COLOR_BLUE)

        for pos, g in zip(positions, groups):
            if not g:
                continue
            arr = np.array(g, dtype=float)
            ax.scatter([pos], [float(np.mean(arr))], marker="D", s=38, color=COLOR_PURPLE, edgecolor="white", zorder=5,
                       label="Média" if pos == 1 else None)
            ax.scatter([pos], [float(np.max(arr))], marker="^", s=38, color=COLOR_CRIT, zorder=5,
                       label="Pior caso (Max)" if pos == 1 else None)
            ax.scatter([pos], [float(np.min(arr))], marker="v", s=34, color=COLOR_OK, zorder=5,
                       label="Melhor caso (Min)" if pos == 1 else None)

        ax.set_xticks(positions)
        ax.set_xticklabels(classes, rotation=18, ha="right", fontsize=9.5)
        ax.set_ylabel(label)
        ax.set_title(f"{label} por Classe ({bloco})", fontweight="bold", fontsize=11)
        ax.legend(loc="upper right", fontsize=8.5)
        style_axes(ax)

    # Anotacao do pior pico absoluto de decode_ms + nota de causalidade física
    worst_dec = max((r for r in sub if not math.isnan(r["decode_ms"])), key=lambda r: r["decode_ms"], default=None)
    inf_vals = [r["inferencia_ms"] for r in sub if not math.isnan(r["inferencia_ms"])]
    inf_note = f"inferencia_ms é determinística ({np.mean(inf_vals):.1f}±{np.std(inf_vals):.1f} ms); " if inf_vals else ""
    if worst_dec:
        fig.text(
            0.5,
            0.008,
            f"Nota: {inf_note}a variação de decode_ms reflete o tamanho/resolução dos JPEGs do dataset (não a patologia). "
            f"Pico em {bloco}: {worst_dec['decode_ms']:.0f} ms ({worst_dec['classe_esperada']}, {worst_dec['arquivo']}).",
            ha="center",
            fontsize=8.3,
            color="#4a5568",
        )

    fig.suptitle(f"Boxplots de Latência Embarcada por Classe (Melhores vs. Piores Casos) — {model_id}", fontweight="bold", fontsize=12.5, y=0.98)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_best_worst_focus(records: list[dict[str, Any]], model_id: str, bloco: str, out_path: Path) -> None:
    sub = [r for r in records if r["bloco"] == bloco and r["classe_esperada"]]
    if not sub:
        return
    classes = sorted({r["classe_esperada"] for r in sub})

    fig, axes = plt.subplots(1, 2, figsize=(16.2, 6.2), gridspec_kw={"width_ratios": [1.05, 1.25]})

    # Painel A: Dumbbell / Faixa de Quantis por Classe (Min, P5, Mediana, Média, P95, Max)
    ax = axes[0]
    y_pos = np.arange(len(classes))
    for idx, cls in enumerate(classes):
        vals = [r["prob_true"] for r in sub if r["classe_esperada"] == cls]
        q = summarize_quantiles(vals)
        if math.isnan(q["median"]):
            continue
        ax.plot([q["min"], q["max"]], [idx, idx], color="#cbd5e0", linewidth=2.0, zorder=1)
        ax.plot([q["p5"], q["p95"]], [idx, idx], color=COLOR_BLUE, linewidth=5.0, alpha=0.45, zorder=2,
                label="Faixa P5–P95" if idx == 0 else None)
        ax.scatter([q["min"]], [idx], color=COLOR_CRIT, s=55, marker="v", zorder=4, label="Pior amostra (Min)" if idx == 0 else None)
        ax.scatter([q["p5"]], [idx], color=COLOR_ERR, s=48, marker="s", zorder=4, label="Cauda pior (P5)" if idx == 0 else None)
        ax.scatter([q["median"]], [idx], color="#1a202c", s=60, marker="|", linewidths=2.5, zorder=5, label="Mediana (P50)" if idx == 0 else None)
        ax.scatter([q["mean"]], [idx], color=COLOR_BLUE, s=50, marker="D", zorder=5, label="Média" if idx == 0 else None)
        ax.scatter([q["max"]], [idx], color=COLOR_OK, s=55, marker="^", zorder=4, label="Melhor amostra (Max)" if idx == 0 else None)

        cls_rows = [r for r in sub if r["classe_esperada"] == cls]
        cat_errs = sum(1 for r in cls_rows if r["correto_top1"] == 0 and r["confianca"] >= 0.80)
        ax.text(1.02, idx, f"P5={q['p5']:.2f} | Err≥0.8: {cat_errs}", va="center", fontsize=8.5, color="#2d3748")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(classes, fontsize=9.5)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlim(-0.04, 1.38)
    ax.set_ylim(-0.55, len(classes) - 0.45)
    ax.set_xlabel("Probabilidade na classe verdadeira p(y_true)")
    ax.set_title(f"A) Além da Média: Extremos e Quantis por Classe ({bloco})", fontweight="bold", fontsize=11)
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.13), fontsize=8.2, ncol=3, frameon=True)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Painel B: Top-12 Piores Erros (menor margem = erro mais confiante)
    ax2 = axes[1]
    errors = [r for r in sub if r["correto_top1"] == 0 and not math.isnan(r["margin"])]
    errors.sort(key=lambda r: (r["margin"], -r["confianca"]))
    top_worst = errors[:12]

    if top_worst:
        y2 = np.arange(len(top_worst))
        margins = [r["margin"] for r in top_worst]
        colors = [COLOR_CRIT if r["confianca"] >= 0.80 else COLOR_ERR for r in top_worst]
        bars = ax2.barh(y2, margins, color=colors, alpha=0.85, edgecolor="#1a202c", linewidth=0.5)
        ax2.invert_yaxis()
        lbls = []
        for r in top_worst:
            fname = r["arquivo"]
            if len(fname) > 26:
                fname = fname[:23] + "..."
            lbls.append(f"{r['classe_esperada']}→{r['classe_predita']}\n{fname}")
        ax2.set_yticks(y2)
        ax2.set_yticklabels(lbls, fontsize=8.0)
        ax2.set_xlim(-1.12, 0.05)
        ax2.axvline(-0.5, color=COLOR_CRIT, linestyle="--", linewidth=1.1, alpha=0.7)
        for bar, r in zip(bars, top_worst):
            ax2.text(
                bar.get_width() + 0.02,
                bar.get_y() + bar.get_height() / 2,
                f"conf={r['confianca']:.2f}",
                va="center",
                ha="left",
                fontsize=7.8,
                color="white",
                fontweight="bold",
            )
        ax2.set_xlabel("Margem Negativa: p(y_true) − p(classe errada predita)")
        ax2.set_title(f"B) Top-{len(top_worst)} Piores Casos (Erros Mais Confiantes em {bloco})", fontweight="bold", fontsize=11)
        ax2.grid(axis="x", linestyle="--", alpha=0.35)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
    else:
        ax2.text(0.5, 0.5, f"Sem erros em {bloco}", ha="center", va="center", fontsize=12)
        ax2.axis("off")

    fig.suptitle(f"Foco em Melhores e Piores Casos (além da Média) — {model_id}", fontweight="bold", fontsize=12.5, y=0.98)
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_multi_model_comparison(all_models: dict[str, list[dict[str, Any]]], bloco: str, out_path: Path) -> None:
    if len(all_models) < 2:
        return

    model_ids = sorted(all_models.keys())
    classes = sorted({
        r["classe_esperada"]
        for recs in all_models.values()
        for r in recs
        if r["bloco"] == bloco and r["classe_esperada"]
    })
    if not classes:
        return

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.8))

    # Painel A: Boxplot do Recall por classe entre os modelos
    ax = axes[0]
    recall_by_class: list[list[float]] = []
    for cls in classes:
        cls_recalls = []
        for mid in model_ids:
            rows = [r for r in all_models[mid] if r["bloco"] == bloco and r["classe_esperada"] == cls]
            if rows:
                cls_recalls.append(100.0 * sum(r["correto_top1"] for r in rows) / len(rows))
        recall_by_class.append(cls_recalls)

    pos = np.arange(1, len(classes) + 1)
    bp = ax.boxplot(recall_by_class, positions=pos, widths=0.5, patch_artist=True,
                    medianprops={"color": "#1a202c", "linewidth": 2.0})
    for patch in bp["boxes"]:
        patch.set_facecolor("#e9d8fd")
        patch.set_edgecolor(COLOR_PURPLE)
    for p, vals in zip(pos, recall_by_class):
        ax.scatter([p] * len(vals), vals, s=28, color=COLOR_PURPLE, alpha=0.8, zorder=4)
        if vals:
            ax.scatter([p], [min(vals)], marker="v", s=44, color=COLOR_CRIT, zorder=5, label="Pior modelo" if p == 1 else None)
            ax.scatter([p], [max(vals)], marker="^", s=44, color=COLOR_OK, zorder=5, label="Melhor modelo" if p == 1 else None)
    ax.set_xticks(pos)
    ax.set_xticklabels(classes, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("Recall (%)")
    ax.set_ylim(50, 103)
    ax.set_title(f"A) Dispersão de Recall por Classe ({len(model_ids)} modelos)", fontweight="bold", fontsize=10.5)
    ax.legend(loc="lower left", fontsize=8.5)
    style_axes(ax)

    # Painel B: Média Global vs Pior Classe (Worst-Class Recall) vs P5(p_true)
    ax2 = axes[1]
    x = np.arange(len(model_ids))
    macro_means, worst_cls_vals, worst_cls_names, p5_vals = [], [], [], []
    for mid in model_ids:
        sub = [r for r in all_models[mid] if r["bloco"] == bloco and r["classe_esperada"]]
        cls_accs = {}
        for cls in classes:
            rows = [r for r in sub if r["classe_esperada"] == cls]
            if rows:
                cls_accs[cls] = 100.0 * sum(r["correto_top1"] for r in rows) / len(rows)
        macro_means.append(float(np.mean(list(cls_accs.values()))) if cls_accs else 0.0)
        w_cls = min(cls_accs, key=cls_accs.get) if cls_accs else "—"
        worst_cls_vals.append(cls_accs.get(w_cls, 0.0))
        worst_cls_names.append(w_cls)
        q_all = summarize_quantiles([r["prob_true"] for r in sub])
        p5_vals.append(100.0 * q_all["p5"] if not math.isnan(q_all["p5"]) else 0.0)

    w = 0.26
    ax2.bar(x - w, macro_means, width=w, color=COLOR_BLUE, label="Média Macro Recall (%)")
    bars_w = ax2.bar(x, worst_cls_vals, width=w, color=COLOR_CRIT, label="Pior Classe — Worst-Class (%)")
    ax2.bar(x + w, p5_vals, width=w, color=COLOR_GOLD, label="P5 de p(y_true) × 100 (escala confiança)")
    for bar, wname, wval in zip(bars_w, worst_cls_names, worst_cls_vals):
        ax2.text(
            bar.get_x() + bar.get_width() / 2, wval + 1.8, f"{wval:.1f}%\n({wname[:3]})",
            ha="center", va="bottom", fontsize=6.8, color=COLOR_CRIT, fontweight="bold",
            bbox={"boxstyle": "round,pad=0.14", "fc": "white", "ec": COLOR_CRIT, "alpha": 0.90, "lw": 0.5},
            zorder=5,
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels([short_model_label(m) for m in model_ids], rotation=20, ha="right", fontsize=8.8)
    ax2.set_ylabel("Percentual (%)")
    ax2.set_ylim(0, 118)
    ax2.set_title(f"B) Média vs. Pior Classe e Cauda P5 ({bloco})", fontweight="bold", fontsize=10.5)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), fontsize=8.0, ncol=1, frameon=True)
    style_axes(ax2)

    # Painel C: Boxplot de latência total_dev_ms entre modelos
    ax3 = axes[2]
    lat_groups = [
        [r["total_dev_ms"] for r in all_models[mid] if r["bloco"] == bloco and not math.isnan(r["total_dev_ms"])]
        for mid in model_ids
    ]
    pos3 = np.arange(1, len(model_ids) + 1)
    bp3 = ax3.boxplot(lat_groups, positions=pos3, widths=0.5, patch_artist=True, whis=(5, 95),
                      medianprops={"color": "#1a202c", "linewidth": 2.0},
                      flierprops={"markersize": 3.2, "markerfacecolor": COLOR_ERR, "alpha": 0.6})
    for patch in bp3["boxes"]:
        patch.set_facecolor("#ebf8ff")
        patch.set_edgecolor(COLOR_BLUE)
    for p, g in zip(pos3, lat_groups):
        if g:
            ax3.scatter([p], [max(g)], marker="^", s=34, color=COLOR_CRIT, zorder=5, label="Pior caso (Max)" if p == 1 else None)
            ax3.scatter([p], [min(g)], marker="v", s=30, color=COLOR_OK, zorder=5, label="Melhor caso (Min)" if p == 1 else None)
    ax3.set_xticks(pos3)
    ax3.set_xticklabels([short_model_label(m) for m in model_ids], rotation=20, ha="right", fontsize=8.8)
    ax3.set_ylabel("Ciclo On-Chip Total (ms)")
    ax3.set_title(f"C) Boxplots de Latência On-Chip ({bloco})", fontweight="bold", fontsize=10.5)
    ax3.legend(loc="upper left", fontsize=8.5)
    style_axes(ax3)

    fig.suptitle(f"Comparativo Multi-Modelo: Boxplots por Classe, Pior Caso e Latência ({bloco})", fontweight="bold", fontsize=12.5, y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_f32_int8_gap_if_present(records: list[dict[str, Any]], model_id: str, bloco: str, out_path: Path) -> bool:
    sub = [r for r in records if r["bloco"] == bloco and r["classe_esperada"] and not math.isnan(r["gap_f32_int8"])]
    if not sub:
        return False
    classes = sorted({r["classe_esperada"] for r in sub})
    groups = [[r["gap_f32_int8"] for r in sub if r["classe_esperada"] == c] for c in classes]
    flags = [[0 if r["flip_f32_to_int8"] else 1 for r in sub if r["classe_esperada"] == c] for c in classes]

    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    draw_annotated_boxplot(
        ax,
        groups,
        classes,
        flags,
        ylabel="Δp_i = p_INT8(y_true) − p_F32(y_true)",
        title=f"Gap de Quantização F32 → INT8 por Classe (Flips em Vermelho) — {model_id}",
        hline=0.0,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_multiseed_if_present(records: list[dict[str, Any]], model_id: str, bloco: str, out_path: Path) -> bool:
    sub = [r for r in records if r["bloco"] == bloco and r["classe_esperada"] and r["seed"]]
    seeds = sorted({r["seed"] for r in sub})
    if len(seeds) < 2:
        return False
    classes = sorted({r["classe_esperada"] for r in sub})
    groups = []
    for cls in classes:
        vals = []
        for s in seeds:
            rows = [r for r in sub if r["classe_esperada"] == cls and r["seed"] == s]
            if rows:
                vals.append(100.0 * sum(r["correto_top1"] for r in rows) / len(rows))
        groups.append(vals)

    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    pos = np.arange(1, len(classes) + 1)
    bp = ax.boxplot(groups, positions=pos, widths=0.5, patch_artist=True, medianprops={"color": "#1a202c", "linewidth": 2.0})
    for patch in bp["boxes"]:
        patch.set_facecolor("#fefcbf")
        patch.set_edgecolor(COLOR_GOLD)
    for p, vals in zip(pos, groups):
        ax.scatter([p] * len(vals), vals, s=36, color=COLOR_BLUE, zorder=4)
    ax.set_xticks(pos)
    ax.set_xticklabels(classes, rotation=18, ha="right")
    ax.set_ylabel("Recall por Seed (%)")
    ax.set_title(f"Boxplots Multi-Seed por Classe ({len(seeds)} seeds) — {model_id}", fontweight="bold")
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return True


def generate_image_gallery_if_available(
    records: list[dict[str, Any]],
    model_id: str,
    bloco: str,
    dataset_root: Path,
    out_path: Path,
    top_k: int = 6,
) -> bool:
    try:
        from PIL import Image
    except ImportError:
        return False

    sub = [r for r in records if r["bloco"] == bloco and r["classe_esperada"] and not math.isnan(r["margin"])]
    if not sub:
        return False

    # Indexa nomes de arquivo no dataset_root
    file_index: dict[str, Path] = {}
    for p in dataset_root.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            file_index.setdefault(p.name, p)

    def pick_existing(sorted_rows: list[dict[str, Any]], k: int) -> list[tuple[dict[str, Any], Path]]:
        picked = []
        for r in sorted_rows:
            p = file_index.get(r["arquivo"])
            if p is not None:
                picked.append((r, p))
                if len(picked) >= k:
                    break
        return picked

    worst = pick_existing(sorted(sub, key=lambda r: (r["margin"], -r["confianca"])), top_k)
    boundary = pick_existing(sorted(sub, key=lambda r: abs(r["margin"])), top_k)
    best = pick_existing(sorted(sub, key=lambda r: (-r["margin"], r["entropia_shannon"])), top_k)

    rows_data = [("Piores Casos (Menor Margem)", worst), ("Casos de Fronteira (|Margem| ≈ 0)", boundary), ("Melhores Casos (Maior Margem)", best)]
    if not any(items for _, items in rows_data):
        return False

    cols = max(1, max(len(items) for _, items in rows_data))
    fig, axes = plt.subplots(3, cols, figsize=(cols * 2.8, 9.2))
    if cols == 1:
        axes = np.array(axes).reshape(3, 1)

    for row_idx, (row_title, items) in enumerate(rows_data):
        for col_idx in range(cols):
            ax = axes[row_idx, col_idx]
            if col_idx < len(items):
                rec, img_path = items[col_idx]
                with Image.open(img_path) as im:
                    ax.imshow(im.convert("RGB"))
                ax.set_title(
                    f"Real: {rec['classe_esperada']}\nPred: {rec['classe_predita']} ({rec['confianca']:.2f})\n"
                    f"m={rec['margin']:+.2f} | H={rec['entropia_shannon']:.2f}",
                    fontsize=7.5,
                    color=COLOR_CRIT if rec["correto_top1"] == 0 else COLOR_OK,
                )
            ax.set_xticks([])
            ax.set_yticks([])
            if col_idx == 0:
                ax.set_ylabel(row_title, fontsize=9.5, fontweight="bold")

    fig.suptitle(f"Galeria de Extremos: Piores, Fronteira e Melhores Casos ({bloco}) — {model_id}", fontweight="bold", fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return True


def build_summary_tables_and_report(
    all_models: dict[str, list[dict[str, Any]]],
    champion_id: str,
    bloco: str,
    out_dir: Path,
    generated_figs: list[str],
) -> None:
    # 1) CSV de quantis por classe e modelo
    quant_rows: list[dict[str, Any]] = []
    for mid in sorted(all_models.keys()):
        sub = [r for r in all_models[mid] if r["bloco"] == bloco and r["classe_esperada"]]
        for cls in sorted({r["classe_esperada"] for r in sub}):
            rows = [r for r in sub if r["classe_esperada"] == cls]
            qp = summarize_quantiles([r["prob_true"] for r in rows])
            qm = summarize_quantiles([r["margin"] for r in rows])
            qd = summarize_quantiles([r["decode_ms"] for r in rows])
            qi = summarize_quantiles([r["inferencia_ms"] for r in rows])
            n_tot = len(rows)
            n_err = sum(1 for r in rows if r["correto_top1"] == 0)
            n_cat = sum(1 for r in rows if r["correto_top1"] == 0 and r["confianca"] >= 0.80)
            quant_rows.append(
                {
                    "model_id": mid,
                    "bloco": bloco,
                    "classe": cls,
                    "n": n_tot,
                    "recall_pct": round(100.0 * (n_tot - n_err) / max(1, n_tot), 2),
                    "erros_total": n_err,
                    "erros_conf_ge_080": n_cat,
                    "p_true_min": round(qp["min"], 4),
                    "p_true_p5": round(qp["p5"], 4),
                    "p_true_q1": round(qp["q1"], 4),
                    "p_true_median": round(qp["median"], 4),
                    "p_true_mean": round(qp["mean"], 4),
                    "p_true_q3": round(qp["q3"], 4),
                    "p_true_p95": round(qp["p95"], 4),
                    "p_true_max": round(qp["max"], 4),
                    "p_true_iqr": round(qp["iqr"], 4),
                    "margin_min": round(qm["min"], 4),
                    "margin_p5": round(qm["p5"], 4),
                    "margin_median": round(qm["median"], 4),
                    "margin_max": round(qm["max"], 4),
                    "decode_p50_ms": round(qd["median"], 2),
                    "decode_p95_ms": round(qd["p95"], 2),
                    "decode_max_ms": round(qd["max"], 2),
                    "inf_p50_ms": round(qi["median"], 2),
                    "inf_p95_ms": round(qi["p95"], 2),
                    "inf_max_ms": round(qi["max"], 2),
                }
            )

    quant_csv = out_dir / "resumo_quantis_por_classe.csv"
    if quant_rows:
        with quant_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(quant_rows[0].keys()))
            writer.writeheader()
            writer.writerows(quant_rows)

    # 2) CSV de ranking de melhores, fronteira e piores casos do modelo campeao
    champ_sub = [r for r in all_models[champion_id] if r["bloco"] == bloco and r["classe_esperada"]]
    worst_errors = sorted(
        [r for r in champ_sub if r["correto_top1"] == 0 and not math.isnan(r["margin"])],
        key=lambda r: (r["margin"], -r["confianca"]),
    )[:15]
    boundary_cases = sorted(
        [r for r in champ_sub if not math.isnan(r["margin"])],
        key=lambda r: abs(r["margin"]),
    )[:10]
    best_cases = sorted(
        [r for r in champ_sub if r["correto_top1"] == 1 and not math.isnan(r["margin"])],
        key=lambda r: (-r["margin"], r["entropia_shannon"]),
    )[:10]
    worst_latency = sorted(
        [r for r in champ_sub if not math.isnan(r["total_dev_ms"])],
        key=lambda r: -r["total_dev_ms"],
    )[:10]

    ranking_rows: list[dict[str, Any]] = []
    for cat, items in [
        ("PIOR_ERRO_CONFIANTE", worst_errors),
        ("FRONTEIRA_INCERTA", boundary_cases),
        ("MELHOR_PREDICAO", best_cases),
        ("PIOR_LATENCIA_ONCHIP", worst_latency),
    ]:
        for rank, r in enumerate(items, start=1):
            ranking_rows.append(
                {
                    "categoria": cat,
                    "rank": rank,
                    "model_id": champion_id,
                    "bloco": r["bloco"],
                    "classe_esperada": r["classe_esperada"],
                    "classe_predita": r["classe_predita"],
                    "correto_top1": r["correto_top1"],
                    "prob_true": round(r["prob_true"], 4) if not math.isnan(r["prob_true"]) else "",
                    "margin": round(r["margin"], 4) if not math.isnan(r["margin"]) else "",
                    "confianca": round(r["confianca"], 4) if not math.isnan(r["confianca"]) else "",
                    "entropia_shannon": round(r["entropia_shannon"], 4) if not math.isnan(r["entropia_shannon"]) else "",
                    "decode_ms": r["decode_ms"],
                    "inferencia_ms": r["inferencia_ms"],
                    "total_dev_ms": r["total_dev_ms"],
                    "arquivo": r["arquivo"],
                }
            )

    rank_csv = out_dir / "ranking_melhores_piores_casos.csv"
    if ranking_rows:
        with rank_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(ranking_rows[0].keys()))
            writer.writeheader()
            writer.writerows(ranking_rows)

    # 3) Relatorio Markdown consolidado
    md: list[str] = []
    md.append(f"# Análise por Classe (Boxplots) e Melhores/Piores Casos — `{champion_id}` ({bloco})")
    md.append("")
    md.append("Relatório gerado automaticamente por `scripts/plot_class_distributions_and_extremes.py` (protocolo **M3.4 / M12**).")
    md.append("")
    md.append("## 1. Estatísticas Robustas por Classe (além da Média)")
    md.append("")
    md.append("| Classe | N | Recall | Erros (`conf ≥ 0,80`) | `Min (P0)` | `P5` | `Q1` | `Mediana` | `Média` | `P95` | `Max` | `IQR` | `Decode P50 / Max` |")
    md.append("| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |")
    champ_q = [q for q in quant_rows if q["model_id"] == champion_id]
    for q in champ_q:
        md.append(
            f"| `{q['classe']}` | {q['n']} | **{q['recall_pct']:.2f}%** | {q['erros_total']} ({q['erros_conf_ge_080']}) | "
            f"{q['p_true_min']:.4f} | {q['p_true_p5']:.4f} | {q['p_true_q1']:.4f} | **{q['p_true_median']:.4f}** | "
            f"{q['p_true_mean']:.4f} | {q['p_true_p95']:.4f} | {q['p_true_max']:.4f} | {q['p_true_iqr']:.4f} | "
            f"{q['decode_p50_ms']:.0f} / {q['decode_max_ms']:.0f} ms |"
        )

    if champ_q:
        worst_cls = min(champ_q, key=lambda q: q["recall_pct"])
        best_cls = max(champ_q, key=lambda q: q["recall_pct"])
        md.append("")
        md.append(
            f"- **Melhor classe ({bloco}):** `{best_cls['classe']}` (`Recall = {best_cls['recall_pct']:.2f}%`, `P5 = {best_cls['p_true_p5']:.4f}`)"
        )
        md.append(
            f"- **Pior classe ({bloco}):** `{worst_cls['classe']}` (`Recall = {worst_cls['recall_pct']:.2f}%`, `P5 = {worst_cls['p_true_p5']:.4f}`, `Erros conf≥0,80 = {worst_cls['erros_conf_ge_080']}`)"
        )

    md.append("")
    md.append(f"## 2. Top-10 Piores Casos — Erros Mais Confiantes (`{champion_id}`, {bloco})")
    md.append("")
    md.append("| # | Classe Real | Predita | `p(y_true)` | Margem | Confiança | Entropia | Arquivo |")
    md.append("| :-: | :--- | :--- | :-: | :-: | :-: | :-: | :--- |")
    for i, r in enumerate(worst_errors[:10], start=1):
        md.append(
            f"| {i} | `{r['classe_esperada']}` | `{r['classe_predita']}` | {r['prob_true']:.4f} | "
            f"**{r['margin']:+.4f}** | {r['confianca']:.4f} | {r['entropia_shannon']:.4f} | `{r['arquivo']}` |"
        )

    md.append("")
    md.append(f"## 3. Top-10 Piores Picos de Latência On-Chip (`{champion_id}`, {bloco})")
    md.append("")
    md.append("| # | Classe | `Decode (ms)` | `Inferência (ms)` | `Total On-Chip (ms)` | Arquivo |")
    md.append("| :-: | :--- | :-: | :-: | :-: | :--- |")
    for i, r in enumerate(worst_latency[:10], start=1):
        md.append(
            f"| {i} | `{r['classe_esperada']}` | **{r['decode_ms']:.0f}** | {r['inferencia_ms']:.0f} | "
            f"**{r['total_dev_ms']:.0f}** | `{r['arquivo']}` |"
        )

    if len(all_models) > 1:
        md.append("")
        md.append(f"## 4. Comparativo Multi-Modelo: Média Macro vs. Pior Classe ({bloco})")
        md.append("")
        md.append("| Modelo | Média Macro Recall | Pior Classe (`Worst-Class`) | `P5` Global `p(y_true)` | Erros `conf ≥ 0,80` | Ciclo On-Chip `P50 / P95 / Max` |")
        md.append("| :--- | :-: | :-: | :-: | :-: | :-: |")
        for mid in sorted(all_models.keys()):
            sub_q = [q for q in quant_rows if q["model_id"] == mid]
            sub_r = [r for r in all_models[mid] if r["bloco"] == bloco and r["classe_esperada"]]
            if not sub_q:
                continue
            macro = float(np.mean([q["recall_pct"] for q in sub_q]))
            w = min(sub_q, key=lambda q: q["recall_pct"])
            p5_g = summarize_quantiles([r["prob_true"] for r in sub_r])["p5"]
            cat_tot = sum(q["erros_conf_ge_080"] for q in sub_q)
            qlat = summarize_quantiles([r["total_dev_ms"] for r in sub_r])
            md.append(
                f"| `{mid}` | {macro:.2f}% | **`{w['classe']}` ({w['recall_pct']:.2f}%)** | {p5_g:.4f} | "
                f"{cat_tot} | {qlat['median']:.0f} / {qlat['p95']:.0f} / {qlat['max']:.0f} ms |"
            )

    md.append("")
    md.append("## 5. Figuras Geradas")
    md.append("")
    for fig_name in generated_figs:
        md.append(f"- `{fig_name}`")

    (out_dir / "RELATORIO_EXTREMOS_E_BOXPLOTS.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Gera boxplots por classe e analise de melhores/piores casos (v11 baseline e v12)."
    )
    parser.add_argument(
        "--csvs",
        nargs="+",
        required=True,
        help="Caminhos ou glob(s) de arquivos CSV (ex.: docs/05_testes_de_desempenho/dados/v11_0*_P1.csv)",
    )
    parser.add_argument(
        "--champion",
        help="Nome base (stem) do modelo foco para os graficos detalhados (padrao: primeiro CSV)",
    )
    parser.add_argument("--bloco", default="D1", help="Bloco principal para analise por classe (padrao: D1)")
    parser.add_argument("--out-dir", required=True, help="Diretorio de saida para PNGs, CSVs e relatorio MD")
    parser.add_argument(
        "--dataset-root",
        help="Diretorio raiz opcional com as imagens originais para gerar a galeria visual de melhores/piores casos",
    )
    args = parser.parse_args()

    csv_paths: list[Path] = []
    for pattern in args.csvs:
        matched = sorted(glob.glob(pattern))
        if matched:
            csv_paths.extend(Path(p) for p in matched)
        else:
            p = Path(pattern)
            if p.exists():
                csv_paths.append(p)

    # Deduplica mantendo ordem
    unique_paths = list(dict.fromkeys(csv_paths))
    if not unique_paths:
        raise SystemExit("Nenhum arquivo CSV encontrado para os padroes informados.")

    all_models: dict[str, list[dict[str, Any]]] = {}
    for p in unique_paths:
        all_models[p.stem] = load_csv_records(p)

    champion_id = args.champion if args.champion in all_models else unique_paths[0].stem
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    champ_recs = all_models[champion_id]
    generated_figs: list[str] = []

    fig1 = f"01_boxplots_prob_e_margem_{champion_id}.png"
    plot_prob_and_margin_boxplots(champ_recs, champion_id, args.bloco, out_dir / fig1)
    generated_figs.append(fig1)

    fig2 = f"02_boxplots_entropia_e_regimes_{champion_id}.png"
    plot_entropy_and_regimes(champ_recs, champion_id, args.bloco, out_dir / fig2)
    generated_figs.append(fig2)

    fig3 = f"03_boxplots_latencia_por_classe_{champion_id}.png"
    plot_latency_boxplots(champ_recs, champion_id, args.bloco, out_dir / fig3)
    generated_figs.append(fig3)

    fig4 = f"04_melhores_e_piores_casos_{champion_id}.png"
    plot_best_worst_focus(champ_recs, champion_id, args.bloco, out_dir / fig4)
    generated_figs.append(fig4)

    if len(all_models) >= 2:
        fig5 = f"05_comparativo_modelos_pior_classe_e_boxplots_{args.bloco}.png"
        plot_multi_model_comparison(all_models, args.bloco, out_dir / fig5)
        generated_figs.append(fig5)

    fig6 = f"06_boxplot_gap_f32_int8_{champion_id}.png"
    if plot_f32_int8_gap_if_present(champ_recs, champion_id, args.bloco, out_dir / fig6):
        generated_figs.append(fig6)

    fig7 = f"07_boxplots_multiseed_{champion_id}.png"
    if plot_multiseed_if_present(champ_recs, champion_id, args.bloco, out_dir / fig7):
        generated_figs.append(fig7)

    if args.dataset_root:
        fig8 = f"08_galeria_melhores_piores_{champion_id}.png"
        if generate_image_gallery_if_available(champ_recs, champion_id, args.bloco, Path(args.dataset_root), out_dir / fig8):
            generated_figs.append(fig8)

    build_summary_tables_and_report(all_models, champion_id, args.bloco, out_dir, generated_figs)
    print(f"[OK] Gerados {len(generated_figs)} graficos + tabelas e relatorio em: {out_dir}")
    for fn in generated_figs:
        print(f"  - {out_dir / fn}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
