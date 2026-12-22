#!/usr/bin/env python3
"""
Regenera in-place os gráficos corrigidos de models/v11/:
  1. models/v11/dashboard_codesign_pareto_esp32s3_n16r8.png
  2. models/v11/comparativo_barras_classes_6redes.png
  3. models/v11/0*/curvas_aprendizado_4estagios.png (6 arquivos)

Corrige:
  - Pareto usando medições reais em silício (P1) em vez de estimativas teóricas,
    eliminando colisões de legenda/rótulos e o duplo eixo de polaridades opostas.
  - Barras comparativas com eixo Y [50, 104], legenda externa e latências reais.
  - Curvas de aprendizado com eixos Y independentes para Focal Loss (F1–F2B)
    e CE Suave (F3_QAT), tornando visível a convergência das primeiras ~55 épocas.
"""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_V11 = REPO_ROOT / "models" / "v11"
BENCH_DIR = REPO_ROOT / "docs" / "05_testes_de_desempenho" / "dados"

# Paleta acessível (Tol / Okabe-Ito)
BLUE = "#0077BB"
CYAN = "#33BBEE"
TEAL = "#009988"
ORANGE = "#EE7733"
RED = "#CC3311"
MAGENTA = "#EE3377"
PURPLE = "#6B46C1"
GREY = "#666666"
DARK = "#1A202C"

SPECS = [
    ("01", "v11_01_a035_r192_P1", "α=0.35@192", "01_mobilenetv2_a035_192x192_boxavg_4stage_cleancooldown_qat_ce_int8", TEAL),
    ("02", "v11_02_a050_r192_P1", "α=0.50@192", "02_mobilenetv2_a050_192x192_boxavg_4stage_cleancooldown_qat_ce_int8", BLUE),
    ("03", "v11_03_a075_r192_P1", "α=0.75@192", "03_mobilenetv2_a075_192x192_boxavg_4stage_cleancooldown_qat_ce_int8", PURPLE),
    ("04", "v11_04_a035_r224_P1", "α=0.35@224", "04_mobilenetv2_a035_224x224_boxavg_4stage_cleancooldown_qat_ce_int8", CYAN),
    ("05", "v11_05_a050_r224_P1", "α=0.50@224", "05_mobilenetv2_a050_224x224_boxavg_4stage_cleancooldown_qat_ce_int8", ORANGE),
    ("06", "v11_06_a075_r224_P1", "α=0.75@224", "06_mobilenetv2_a075_224x224_boxavg_4stage_cleancooldown_qat_ce_int8", MAGENTA),
]

CLASSES_V11 = ["BacterialBlights", "Healthy", "Mosaic", "RedRot", "Rust", "Yellow"]


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 7.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.linestyle": "--",
        "grid.alpha": 0.35,
        "grid.color": "#A0AEC0",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 220,
    })


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_models_data():
    items = []
    for code, stem, short, subdir, color in SPECS:
        with (MODELS_V11 / subdir / "metrics_summary.json").open(encoding="utf-8") as f:
            ms = json.load(f)
        b_rows = load_csv(BENCH_DIR / f"{stem}.csv")
        inf_real = statistics.mean(float(r["inferencia_ms"]) for r in b_rows)
        dec_real = statistics.mean(float(r["decode_ms"]) for r in b_rows)
        arena_real_kb = int(float(b_rows[0]["arena_used_bytes"])) / 1024.0
        model_kb = int(float(b_rows[0]["model_bytes"])) / 1024.0
        m_f32 = ms["metricas_f32_test"]
        m_i8 = ms["metricas_int8_test"]
        hw = ms["hw"]
        items.append({
            "code": code,
            "stem": stem,
            "short": short,
            "subdir": subdir,
            "color": color,
            "res": int(hw["res"]),
            "grid": hw["grid_final"],
            "acc_f32": float(m_f32["acc_top1"]) * 100.0,
            "acc_i8": float(m_i8["acc_top1"]) * 100.0,
            "top2_i8": float(m_i8["acc_top2"]) * 100.0,
            "f1_macro_i8": float(m_i8["f1_macro"]) * 100.0,
            "kappa_i8": float(m_i8["kappa"]) * 100.0,
            "ece_i8": float(m_i8["ece"]) * 100.0,
            "acc_por_classe": {k: float(v) * 100.0 for k, v in m_i8["acc_por_classe"].items()},
            "inf_est": float(hw["esp32s3_latency_pure_ms"]),
            "inf_real": inf_real,
            "dec_real": dec_real,
            "cyc_real": inf_real + dec_real,
            "flash_mb": model_kb / 1024.0,
            "arena_real_mb": arena_real_kb / 1024.0,
            "psram_est_mb": float(hw["total_psram_est_kb"]) / 1024.0,
            "netscore": float(hw["netscore_db"]),
        })
    return items


def generate_dashboard_pareto(items) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 10.2))

    # A) Fronteira de Pareto (Silício Real ESP32-S3 vs. Estimativa Colab)
    ax = axes[0, 0]
    ax.axvspan(0, 550, color="#C6F6D5", alpha=0.32, zorder=0, label="Zona tempo real (≤ 550 ms)")
    ax.axvspan(550, 1000, color="#FEFCBF", alpha=0.28, zorder=0, label="Zona voo pairado (550–1000 ms)")
    ax.axvline(550, color=TEAL, linestyle="--", linewidth=1.1, alpha=0.8)

    offsets = {
        "01": (30, -0.45, "left"),
        "02": (30, 0.36, "left"),
        "03": (35, -0.04, "left"),
        "04": (35, 0.22, "left"),
        "05": (35, -0.35, "left"),
        "06": (-25, 0.36, "right"),
    }
    pareto_codes = {"01", "04"}
    for it in items:
        y = it["acc_i8"]
        is_p = it["code"] in pareto_codes
        col = TEAL if is_p else it["color"]
        marker = "o" if it["res"] == 192 else "s"
        ax.annotate(
            "",
            xy=(it["inf_real"], y),
            xytext=(it["inf_est"], y),
            arrowprops={"arrowstyle": "->", "color": GREY, "lw": 0.85, "ls": ":", "alpha": 0.7},
            zorder=2,
        )
        ax.scatter([it["inf_est"]], [y], marker="x", s=38, color=GREY, alpha=0.8, zorder=3)
        ax.plot([it["inf_real"], it["cyc_real"]], [y, y], color=col, linewidth=1.6, alpha=0.7, zorder=3)
        ax.scatter([it["inf_real"]], [y], marker=marker, s=110 if is_p else 82, color=col, edgecolor=DARK, linewidth=0.9, zorder=5)
        ax.scatter([it["cyc_real"]], [y], marker="D", s=44, color=ORANGE, edgecolor=DARK, linewidth=0.6, zorder=4)

        dx, dy, ha = offsets[it["code"]]
        lbl = f"{it['short']} (Inf={it['inf_real']:.0f}ms)\nTeste Int8: {y:.2f}%"
        ax.annotate(
            lbl,
            xy=(it["inf_real"], y),
            xytext=(it["inf_real"] + dx, y + dy),
            fontsize=7.2,
            ha=ha,
            va="center",
            fontweight="bold" if is_p else "normal",
            color=TEAL if is_p else DARK,
            bbox={"boxstyle": "round,pad=0.20", "fc": "white", "ec": col, "alpha": 0.90, "lw": 0.75},
            zorder=6,
        )

    ax.plot([items[0]["inf_real"], items[3]["inf_real"]], [items[0]["acc_i8"], items[3]["acc_i8"]],
            color=TEAL, linewidth=1.5, alpha=0.65, zorder=2)

    handles_a = [
        Line2D([0], [0], marker="x", color=GREY, ls=":", lw=1.0, markersize=6, label="Estimativa Colab (Inf.)"),
        Line2D([0], [0], marker="o", color=TEAL, ls="None", markeredgecolor=DARK, markersize=8, label="Silício Real Inf. (192px)"),
        Line2D([0], [0], marker="s", color=CYAN, ls="None", markeredgecolor=DARK, markersize=7.5, label="Silício Real Inf. (224px)"),
        Line2D([0], [0], marker="D", color=ORANGE, ls="None", markeredgecolor=DARK, markersize=6, label="Silício Real Ciclo (Inf+Dec)"),
    ]
    ax.legend(handles=handles_a, loc="lower right", frameon=True, framealpha=0.95, fontsize=7.1)
    ax.set_xlim(290, 1820)
    ax.set_ylim(86.85, 90.85)
    ax.set_xlabel("Latência no ESP32-S3 @ 240 MHz (ms) — Estimativa → Medido")
    ax.set_ylabel("Acurácia Top-1 Int8 no Teste Cego Colab (%)")
    ax.set_title("A) Fronteira de Pareto: Latência Real em Silício vs. Acurácia Int8")
    ax.grid(True)

    # B) Ocupação Real de Flash e PSRAM (ESP32-S3 N16R8)
    ax = axes[0, 1]
    x = np.arange(len(items))
    w = 0.27
    ax.bar(x - w, [it["flash_mb"] for it in items], width=w, color=CYAN, edgecolor=DARK, linewidth=0.5, label="Flash .tflite real (/storage 10 MB)")
    bars_ar = ax.bar(x, [it["arena_real_mb"] for it in items], width=w, color=PURPLE, edgecolor=DARK, linewidth=0.5, label="Arena real medida (PSRAM)")
    ax.bar(x + w, [it["psram_est_mb"] for it in items], width=w, color=ORANGE, edgecolor=DARK, linewidth=0.5, label="PSRAM total est. (Colab)")
    for b in bars_ar:
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2.0, v + 0.14, f"{v:.2f}", ha="center", va="bottom", fontsize=6.8, color=PURPLE, fontweight="bold")
    ax.axhline(2432 / 1024.0, color=BLUE, linestyle="--", linewidth=1.2, label="Teto Arena reservado (2,38 MB)")
    ax.axhline(8.0, color=RED, linestyle=":", linewidth=1.4, label="Teto físico PSRAM (8,0 MB)")
    ax.set_xticks(x)
    ax.set_xticklabels([it["short"].replace("@", "\n@") for it in items], fontsize=8.0)
    ax.set_ylim(0, 8.7)
    ax.set_ylabel("Memória (MB)")
    ax.set_title("B) Ocupação Real de Flash, Arena e PSRAM (ESP32-S3 N16R8)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=7.1, ncol=2)
    ax.grid(True, axis="y")

    # C) Resiliência à Quantização (F32 -> Int8 QAT)
    ax = axes[1, 0]
    wc = 0.34
    ax.bar(x - wc / 2, [it["acc_f32"] for it in items], width=wc, color="#4A5568", edgecolor=DARK, linewidth=0.5, label="Float32 (Teste Cego)")
    bars_i8 = ax.bar(x + wc / 2, [it["acc_i8"] for it in items], width=wc, color=TEAL, edgecolor=DARK, linewidth=0.5, label="Int8 QAT Loss Desacoplada (Teste Cego)")
    for b, it in zip(bars_i8, items):
        delta = it["acc_i8"] - it["acc_f32"]
        ax.text(b.get_x() + b.get_width() / 2.0, it["acc_i8"] + 0.35, f"{delta:+.2f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=DARK)
    ax.set_xticks(x)
    ax.set_xticklabels([it["short"].replace("@", "\n@") for it in items], fontsize=8.0)
    ax.set_ylim(80, 99)
    ax.set_ylabel("Acurácia Top-1 (%)")
    ax.set_title("C) Resiliência à Quantização Int8 (Δ = Int8 − F32 em p.p.)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=7.5)
    ax.grid(True, axis="y")

    # D) Scatter 2D NetScore vs ECE (sem duplo eixo de polaridades opostas)
    ax = axes[1, 1]
    # Região ótima: maior NetScore (direita) e menor ECE (baixo)
    ax.axvspan(62.5, 67.5, ymin=0.0, ymax=0.45, color="#C6F6D5", alpha=0.35, zorder=0)
    ax.text(65.0, 0.88, "Região ótima\n(↑ Ω e ↓ ECE)", fontsize=7.5, color=TEAL, ha="center", va="bottom", fontweight="bold")

    offsets_d = {
        "01": (-0.25, 0.28, "right"),
        "02": (0.25, -0.10, "left"),
        "03": (0.25, 0.14, "left"),
        "04": (-0.25, 0.28, "right"),
        "05": (-0.25, 0.22, "right"),
        "06": (0.25, 0.26, "left"),
    }
    for it in items:
        marker = "o" if it["res"] == 192 else "s"
        ax.scatter([it["netscore"]], [it["ece_i8"]], s=120, color=it["color"], marker=marker, edgecolor=DARK, linewidth=0.9, zorder=4)
        dx, dy, ha = offsets_d[it["code"]]
        ax.annotate(
            f"{it['short']}\n(Ω={it['netscore']:.1f}, ECE={it['ece_i8']:.2f}%)",
            xy=(it["netscore"], it["ece_i8"]),
            xytext=(it["netscore"] + dx, it["ece_i8"] + dy),
            fontsize=7.0,
            ha=ha,
            va="center",
            color=DARK,
            bbox={"boxstyle": "round,pad=0.16", "fc": "white", "ec": it["color"], "alpha": 0.90, "lw": 0.65},
            arrowprops={"arrowstyle": "-", "color": it["color"], "lw": 0.7, "alpha": 0.7},
            zorder=5,
        )

    ax.set_xlim(52.0, 67.6)
    ax.set_ylim(0.75, 3.65)
    ax.set_xlabel("Eficiência Composta NetScore Ω (dB)  [Maior = Melhor →]")
    ax.set_ylabel("Erro de Calibração ECE Int8 (%)  [← Menor = Melhor]")
    ax.set_title("D) Compromisso Eficiência (NetScore Ω) vs. Calibração (ECE)")
    ax.grid(True)

    fig.suptitle("Dashboard de Co-Design Hardware/Software — Grade v11 no ESP32-S3 N16R8 (Dados Reais P1)", fontweight="bold", fontsize=12.8, y=0.985)
    fig.tight_layout(rect=(0, 0, 1, 0.958))
    out_path = MODELS_V11 / "dashboard_codesign_pareto_esp32s3_n16r8.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] {out_path}")


def generate_comparative_bars(items) -> None:
    categories = list(CLASSES_V11) + ["[TOP-1]", "[TOP-2]", "[F1-MACRO]", "[KAPPA κ×100]"]
    n_cat = len(categories)
    n_mod = len(items)
    x = np.arange(n_cat)
    w = 0.13

    fig, ax = plt.subplots(figsize=(15.5, 6.2))
    for i, it in enumerate(items):
        vals = [it["acc_por_classe"][c] for c in CLASSES_V11] + [
            it["acc_i8"], it["top2_i8"], it["f1_macro_i8"], it["kappa_i8"],
        ]
        offset = (i - (n_mod - 1) / 2.0) * w
        lbl = f"{it['short']} ({it['acc_i8']:.2f}% | {it['inf_real']:.0f} ms real)"
        bars = ax.bar(x + offset, vals, width=w, color=it["color"], edgecolor=DARK, linewidth=0.45, label=lbl)
        # Anota topo apenas nas barras de métricas globais e classes críticas para manter legibilidade
        for ci, b in enumerate(bars):
            if ci in (2, 5, 6, 8):
                ax.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 0.45, f"{b.get_height():.0f}",
                        ha="center", va="bottom", fontsize=5.8, color=DARK, rotation=90)

    ax.axhline(90.0, color=RED, linestyle="--", linewidth=1.3, label="Referência 90% (aplica-se a Acurácia/Recall; não a κ)")
    ax.axvline(5.5, color=DARK, linestyle=":", linewidth=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, rotation=18, ha="right", fontsize=8.8, fontweight="bold")
    ax.set_ylim(50, 106)
    ax.set_ylabel("Desempenho Int8 no Teste Hold-Out Cego (%)")
    ax.set_title("Comparativo por Patologia e Indicadores Globais — 6 Redes Int8 QAT (Teste Cego v11, Latência Real ESP32-S3)", pad=10)
    ax.grid(True, axis="y")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=True, framealpha=0.95, fontsize=7.9)

    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    out_path = MODELS_V11 / "comparativo_barras_classes_6redes.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] {out_path}")


def generate_learning_curves(it) -> None:
    hist_path = MODELS_V11 / it["subdir"] / "historico_epocas.csv"
    rows = load_csv(hist_path)
    ep = np.array([int(r["epoca_global"]) for r in rows])
    fases = [r["fase"].strip() for r in rows]
    acc = np.array([float(r["accuracy"]) for r in rows])
    val_acc = np.array([float(r["val_accuracy"]) for r in rows])
    loss = np.array([float(r["loss"]) for r in rows])
    val_loss = np.array([float(r["val_loss"]) for r in rows])

    # Índices de transição entre estágios
    transitions = {}
    for i in range(1, len(fases)):
        if fases[i] != fases[i - 1]:
            transitions[fases[i]] = ep[i] - 0.5

    mask_focal = np.array([f != "F3_QAT" for f in fases])
    mask_qat = ~mask_focal

    fig = plt.figure(figsize=(14.4, 5.8))
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.12, 1.0], height_ratios=[1.0, 1.0], hspace=0.42, wspace=0.20)

    ax_acc = fig.add_subplot(gs[:, 0])
    ax_foc = fig.add_subplot(gs[0, 1])
    ax_qat = fig.add_subplot(gs[1, 1])

    stage_colors = {"F2A": PURPLE, "F2B": TEAL, "F3_QAT": RED}

    # Coluna esquerda: Acurácia nas 4 fases
    ax_acc.plot(ep, acc, color=TEAL, linewidth=2.0, label="Treino")
    ax_acc.plot(ep, val_acc, color=ORANGE, linewidth=2.0, label="Validação (10%)")
    for st, xtr in transitions.items():
        ax_acc.axvline(xtr, color=stage_colors.get(st, GREY), linestyle="--", linewidth=1.2, label=f"Início {st}")
    ax_acc.set_xlabel("Época Acumulada (4 Estágios)")
    ax_acc.set_ylabel("Acurácia")
    ax_acc.set_title(f"Acurácia — MobileNetV2 ({it['short']} — Grid {it['grid']})")
    ax_acc.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=7.6)
    ax_acc.grid(True)

    # Superior direito: Focal Loss (F1–F2B) em escala própria
    if mask_focal.any():
        ax_foc.plot(ep[mask_focal], loss[mask_focal], color=BLUE, linewidth=1.9, label="Treino (Focal γ=2,0)")
        ax_foc.plot(ep[mask_focal], val_loss[mask_focal], color=RED, linewidth=1.9, label="Validação (Focal γ=2,0)")
        for st in ("F2A", "F2B"):
            if st in transitions:
                ax_foc.axvline(transitions[st], color=stage_colors[st], linestyle="--", linewidth=1.1, label=f"Início {st}")
        ymax_f = float(max(loss[mask_focal].max(), val_loss[mask_focal].max())) * 1.12
        ax_foc.set_ylim(0.0, ymax_f)
    ax_foc.set_ylabel("Focal Loss")
    ax_foc.set_title("Loss F1–F2B: Focal Loss (γ=2,0) — Escala Dedicada")
    ax_foc.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=7.2, ncol=2)
    ax_foc.grid(True)

    # Inferior direito: CE Suave (F3_QAT) em escala própria
    if mask_qat.any():
        ax_qat.plot(ep[mask_qat], loss[mask_qat], color=BLUE, linewidth=1.9, label="Treino (CE smooth=0,02)")
        ax_qat.plot(ep[mask_qat], val_loss[mask_qat], color=RED, linewidth=1.9, label="Validação (CE smooth=0,02)")
        ymin_q = max(0.0, float(min(loss[mask_qat].min(), val_loss[mask_qat].min())) - 0.08)
        ymax_q = float(max(loss[mask_qat].max(), val_loss[mask_qat].max())) * 1.08
        ax_qat.set_ylim(ymin_q, ymax_q)
    ax_qat.set_xlabel("Época Acumulada (Fase 3 — QAT)")
    ax_qat.set_ylabel("CE Suave Loss")
    ax_qat.set_title("Loss F3_QAT: CategoricalCrossentropy (ε=0,02) — Escala Dedicada")
    ax_qat.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=7.2)
    ax_qat.grid(True)

    fig.suptitle(f"Curvas de Aprendizado em 4 Estágios (Loss Desacoplada em Escalas Separadas) — {it['short']}", fontweight="bold", fontsize=12.0, y=0.99)
    fig.subplots_adjust(top=0.88, bottom=0.11, left=0.06, right=0.98)
    out_path = MODELS_V11 / it["subdir"] / "curvas_aprendizado_4estagios.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] {out_path}")


def main() -> None:
    apply_style()
    items = load_models_data()
    generate_dashboard_pareto(items)
    generate_comparative_bars(items)
    for it in items:
        generate_learning_curves(it)
    print("\n[SUCESSO] Todos os 8 gráficos de models/v11/ regenerados com sucesso!")


if __name__ == "__main__":
    main()
