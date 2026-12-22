#!/usr/bin/env python3
"""Gera figuras de padrão editorial (paleta Tol/Okabe-Ito) a partir dos CSVs reais do projeto Sugarcane."""

import csv
import os
import shutil
import statistics
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = "/home/victor/projects/sugarcane"
OUT_DIR = os.path.join(ROOT, "tcc", "academic_paper_ars", "07_final_publication", "figures")
os.makedirs(OUT_DIR, exist_ok=True)

# Tipografia e estilo editorial limpo (sem chartjunk)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
})

# Paleta acessível a daltonismo (Tol Qualitative)
BLUE = "#0077BB"
CYAN = "#33BBEE"
TEAL = "#009988"
ORANGE = "#EE7733"
RED = "#CC3311"
GREY = "#888888"


def load_csv(rel_path):
    with open(os.path.join(ROOT, rel_path), newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fig1_hardware_evolution():
    """Figura 1: Evolução da latência on-chip (Decodificação + Inferência) e acurácia ao longo das gerações."""
    files = [
        ("T1: Baseline\nSingle-Core\n(v07, N=550)", "docs/05_testes_de_desempenho/dados/01_baseline_single_core_v07_550.csv"),
        ("T2: Dual-Core\ns/ SRAM\n(v07, N=550)", "docs/05_testes_de_desempenho/dados/02_pipeline_dual_core_v07_550.csv"),
        ("T5: SRAM 48KB\n+ Fork-Join\n(v08, N=550)", "docs/05_testes_de_desempenho/dados/03_sram_fork_join_240mhz_bruto_550.csv"),
        ("T6: PSRAM 80MHz\n+ BoxAcc 8B\n(v08, N=550)", "docs/05_testes_de_desempenho/dados/04_psram80mhz_v08_limpo_550.csv"),
        ("T7: Stress Test\nPrimário\n(v08, N=6.748)", "docs/05_testes_de_desempenho/dados/05_dataset_completo_9269.csv"),
        ("T8: SPA Vue 3\n+ Telemetria 1Hz\n(v08, N=132)", "docs/05_testes_de_desempenho/dados/06_homologacao_fase2_telemetria_132.csv"),
    ]

    labels, dec_means, inf_means, accs = [], [], [], []
    for label, rel in files:
        rows = load_csv(rel)
        if "05_dataset_completo" in rel:
            rows = [r for r in rows if r["dataset_origem"] == "primary"]
            acc = sum(int(float(r["correto_direto"])) for r in rows) / len(rows) * 100
        else:
            acc = sum(int(float(r["correto"])) for r in rows) / len(rows) * 100
        dec = statistics.mean(float(r["tempo_decodificacao_ms"]) for r in rows)
        inf = statistics.mean(float(r["tempo_inferencia_ms"]) for r in rows)
        labels.append(label)
        dec_means.append(dec)
        inf_means.append(inf)
        accs.append(acc)

    x = np.arange(len(labels))
    fig, ax1 = plt.subplots(figsize=(8.2, 3.8))

    w = 0.54
    p1 = ax1.bar(x, dec_means, w, label="Decodificação JPEG (ms)", color=CYAN, edgecolor="white")
    p2 = ax1.bar(x, inf_means, w, bottom=dec_means, label="Inferência TFLite INT8 (ms)", color=BLUE, edgecolor="white")

    for i, (d, inf) in enumerate(zip(dec_means, inf_means)):
        tot = d + inf
        ax1.text(i, tot + 35, f"{tot:.1f} ms", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#222222")

    ax1.set_ylabel("Latência Média On-Chip (ms)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.5)
    ax1.set_ylim(0, 2150)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    # Conecta apenas a série controlada N=550 (T1 -> T2 -> T5 -> T6); T7 e T8 são lotes distintos do mesmo firmware v08
    ax2.plot(x[:4], accs[:4], color=ORANGE, marker="o", linewidth=2.0, markersize=6, label="Acurácia N=550 (evolução T1–T6)")
    ax2.scatter(x[4:], accs[4:], color=ORANGE, marker="D", s=48, edgecolor=RED, linewidth=0.9, zorder=5, label="Acurácia (outros lotes v08)")
    ax1.axvline(3.5, color="#666666", linestyle=":", linewidth=1.3)
    ax1.text(4.5, 1980, "Mesmo firmware v08\n(lotes/escopos distintos)", ha="center", va="top", fontsize=7.0, color="#4A5568",
             bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "#CBD5E0", "alpha": 0.9})
    for i, a in enumerate(accs):
        y_off = 1.6 if i >= 2 else 1.8
        ax2.text(
            i, a + y_off, f"{a:.1f}%", ha="center", va="bottom", fontsize=7.3, color=RED, fontweight="bold",
            bbox={"boxstyle": "round,pad=0.14", "fc": "white", "ec": "none", "alpha": 0.88},
            zorder=6,
        )
    ax2.set_ylabel("Acurácia Global (%)", color=RED)
    ax2.set_ylim(65, 100)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=True, framealpha=0.95, fontsize=7.6)
    ax1.set_title("Evolução da Latência On-Chip e Acurácia no Hardware ESP32-S3 (Testes 1 a 8)", pad=10)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig1_hardware_evolution.pdf"))
    plt.savefig(os.path.join(OUT_DIR, "fig1_hardware_evolution.png"), dpi=300)
    plt.close()


def fig2_jpegdraw_fidelity():
    """Figura 2: Comparação das 8 variantes de JPEGDraw() no lote limpo v08 (N=550/modo): PSNR vs. Acurácia e Viés DC."""
    rows = load_csv("docs/03_processamento_de_imagem/dados/03_jpegdraw_8modos_v08_550limpas.csv")
    by_m = defaultdict(list)
    for r in rows:
        by_m[r["metodo"]].append(r)

    order = [
        ("0_Atual_RGB565_ZeroFill_Overwrite", "M0: RGB565 ZeroFill"),
        ("1_RGB565_BitRep_Overwrite", "M1: RGB565 BitRep"),
        ("2_RGB8888_Nativo_Overwrite", "M2: RGB8888 Overwrite"),
        ("3_RGB565_BitRep_FastLUT", "M3: RGB565 FastLUT"),
        ("4_RGB8888_Nativo_FastLUT", "M4: RGB8888 FastLUT"),
        ("5_RGB565_ZeroFill_BoxAvg", "M5: RGB565 ZF+BoxAvg"),
        ("6_RGB565_BitRep_BoxAvg", "M6: RGB565 BR+BoxAvg"),
        ("7_RGB8888_Nativo_BoxAvg_Ref", "M7: RGB8888 BoxAvg (Prop.)"),
    ]

    names, accs, psnrs, maes = [], [], [], []
    for key, short in order:
        rlist = by_m[key]
        acc = sum(int(float(r["correto"])) for r in rlist) / len(rlist) * 100
        mae = statistics.mean(float(r["mae_sinal"]) for r in rlist)
        psnr_vals = [float(r["psnr_db"]) for r in rlist]
        psnr = statistics.mean(psnr_vals)
        names.append(short)
        accs.append(acc)
        maes.append(mae)
        psnrs.append(psnr)

    y = np.arange(len(names))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.6), sharey=True)

    colors = [GREY] * 5 + [CYAN, CYAN, TEAL]
    ax1.barh(y, accs, color=colors, height=0.62)
    for i, v in enumerate(accs):
        ax1.text(v + 0.12, i, f"{v:.2f}%", va="center", fontsize=7.5, fontweight="bold" if i == 7 else "normal")
    ax1.set_xlim(88.0, 92.2)
    ax1.set_xlabel("Acurácia Global no Lote Limpo (%)")
    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=8)
    ax1.invert_yaxis()
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.set_title("Acurácia Diagnóstica (v08, N=550)")

    ax2.barh(y, maes, color=[RED if m > 2.0 else BLUE for m in maes], height=0.62)
    for i, (m, p) in enumerate(zip(maes, psnrs)):
        p_txt = "PSNR=∞" if p >= 99.0 else f"PSNR={p:.1f} dB"
        ax2.text(m + 0.2, i, f"{m:.2f} LSB ({p_txt})", va="center", fontsize=7.3)
    ax2.set_xlim(0, 14.5)
    ax2.set_xlabel("Erro Absoluto Médio vs. Keras area (LSB)")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.set_title("Erro Radiométrico (MAE) e PSNR")

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig2_jpegdraw_fidelity.pdf"))
    plt.savefig(os.path.join(OUT_DIR, "fig2_jpegdraw_fidelity.png"), dpi=300)
    plt.close()


def fig3_class_recovery_md5():
    """Figura 3: Acurácia por classe no hardware ESP32-S3: v07 (Modo 0, bruto) vs v08 (Modo 7, limpo MD5)."""
    r_v07 = load_csv("docs/05_testes_de_desempenho/dados/01_baseline_single_core_v07_550.csv")
    r_v08 = load_csv("docs/05_testes_de_desempenho/dados/04_psram80mhz_v08_limpo_550.csv")

    def per_class_acc(rows):
        d = defaultdict(list)
        for r in rows:
            d[r["classe_real"]].append(int(float(r["correto"])))
        return {k: sum(v) / len(v) * 100 for k, v in d.items()}

    a07 = per_class_acc(r_v07)
    a08 = per_class_acc(r_v08)
    classes = sorted(a08.keys(), key=lambda c: a08[c] - a07.get(c, 0), reverse=True)

    y = np.arange(len(classes))
    h = 0.36
    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    v07_vals = [a07[c] for c in classes]
    v08_vals = [a08[c] for c in classes]

    ax.barh(y - h / 2, v07_vals, h, label="Modelo v07 (Modo 0, Lote Bruto)", color=GREY)
    ax.barh(y + h / 2, v08_vals, h, label="Modelo v08 (Modo 7, Lote Limpo MD5)", color=TEAL)

    for i, (v7, v8) in enumerate(zip(v07_vals, v08_vals)):
        diff = v8 - v7
        sign = "+" if diff > 0 else ""
        color_txt = TEAL if diff > 5 else ("#CC3311" if diff < -5 else "#333333")
        ax.text(max(v7, v8) + 1.2, i, f"{v8:.0f}% ({sign}{diff:.0f} p.p.)", va="center", fontsize=7.5, color=color_txt, fontweight="bold" if abs(diff) >= 15 else "normal")

    ax.set_yticks(y)
    ax.set_yticklabels(classes, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 118)
    ax.set_xlabel("Sensibilidade / Acurácia por Classe no ESP32-S3 (%)")
    ax.set_title("Efeito Combinado: v07 Modo 0 (Bruto) vs. v08 Modo 7 (Limpo MD5, N=50/classe)")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=True, framealpha=0.95)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig3_class_recovery_md5.pdf"))
    plt.savefig(os.path.join(OUT_DIR, "fig3_class_recovery_md5.png"), dpi=300)
    plt.close()


def copy_hil_figures():
    src_dir = os.path.join(ROOT, "docs", "06_simulacao_hil_e_sig", "mapas_e_dados")
    for fname in ["mapa_infestacao_talhao_2d.png", "mapa_foco_ferrugem_brownrust.png"]:
        shutil.copy2(os.path.join(src_dir, fname), os.path.join(OUT_DIR, fname))


if __name__ == "__main__":
    fig1_hardware_evolution()
    fig2_jpegdraw_fidelity()
    fig3_class_recovery_md5()
    copy_hil_figures()
    print("Figuras geradas com sucesso em:", OUT_DIR)
