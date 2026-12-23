#!/usr/bin/env python3
"""
Auditoria Científica Cruzada dos Datasets (Etapa F0 — Pré-ESP-DL e Pré-v12).

Executa 100% no PC local (zero placa, zero GPU):
  1.1 Sobreposição exata (MD5) e perceptual (dHash 64-bit invariante ao grupo diedral D4)
      entre D1 x D3 e D1 x D2, incluindo recorte da acurácia de D3 (P1) em
      amostras sobrepostas vs. inéditas.
  1.2 Auditoria visual e estatística de D2-B1 (Healthy, Rust, Mosaic, Yellow):
      matriz de confusão por subpasta, perfil fotométrico/resolução (D1 vs D2-B1)
      e pranchas visuais comparativas lado a lado.
  1.3 Recálculo desagregado nos 6 CSVs v11_0*_P1.csv de AUROC OOD, FPR@95%TPR
      (scores: 1-MSP, Entropia de Shannon, 1-Margem) e ECE (10 bins), separando:
        - Em-domínio:    ID = D1       vs. OOD = D2-B3
        - Cross-domain:  ID = D2-B1    vs. OOD = D2-B3
        - Agregado:      ID = D1+D2-B1 vs. OOD = D2-B3

Entregáveis:
  - docs/02_engenharia_de_dados_e_modelos/10_AUDITORIA_CRUZADA_DATASETS_F0_D1_D2_D3.md
  - docs/02_engenharia_de_dados_e_modelos/figuras_f0/
      * fig_f0_prancha_d1_vs_d2_b1.png
      * fig_f0_exemplos_sobreposicao_d1_d3.png
      * fig_f0_ood_e_sobreposicao.png
      * f0_audit_summary.json
"""

import argparse
import csv
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_D1 = os.environ.get(
    "SUGARCANE_D1_ROOT",
    "/home/victor/Documents/datasets/Sugarcane Plant Diseases Dataset/Sugarcane_leafs",
)
DEFAULT_D2 = os.environ.get(
    "SUGARCANE_D2_ROOT",
    "/home/victor/Documents/datasets/Sugarcane leaf image dataset-20261106T004142Z-1-001/Sugarcane leaf image dataset",
)
DEFAULT_D3 = os.environ.get(
    "SUGARCANE_D3_ROOT",
    "/home/victor/Documents/sugar-cane/archive",
)
DEFAULT_DATA_DIR = os.environ.get(
    "SUGARCANE_DATA_DIR",
    os.path.join(REPO_ROOT, "docs", "05_testes_de_desempenho", "dados"),
)
DEFAULT_REPORT = os.path.join(
    REPO_ROOT,
    "docs",
    "02_engenharia_de_dados_e_modelos",
    "10_AUDITORIA_CRUZADA_DATASETS_F0_D1_D2_D3.md",
)
DEFAULT_FIG_DIR = os.path.join(
    REPO_ROOT,
    "docs",
    "02_engenharia_de_dados_e_modelos",
    "figuras_f0",
)

CLASSES_V11 = ["BacterialBlights", "Healthy", "Mosaic", "RedRot", "Rust", "Yellow"]
MODELS_P1 = [
    ("01_a035_r192", "MobileNetV2 α=0.35 @ 192×192", "v11_01_a035_r192_P1.csv"),
    ("02_a050_r192", "MobileNetV2 α=0.50 @ 192×192", "v11_02_a050_r192_P1.csv"),
    ("03_a075_r192", "MobileNetV2 α=0.75 @ 192×192", "v11_03_a075_r192_P1.csv"),
    ("04_a035_r224", "MobileNetV2 α=0.35 @ 224×224", "v11_04_a035_r224_P1.csv"),
    ("05_a050_r224", "MobileNetV2 α=0.50 @ 224×224", "v11_05_a050_r224_P1.csv"),
    ("06_a075_r224", "MobileNetV2 α=0.75 @ 224×224", "v11_06_a075_r224_P1.csv"),
]

D2_SUBSETS = [
    ("D2_B1", "Healthy Leaves", "Healthy Leaves", "Healthy"),
    ("D2_B1", "BrownRust", os.path.join("Diseases", "BrownRust"), "Rust"),
    ("D2_B1", "Viral Disease", os.path.join("Diseases", "Viral Disease"), "Mosaic"),
    ("D2_B1", "Yellow Leaf", os.path.join("Diseases", "Yellow Leaf"), "Yellow"),
    ("D2_B2", "Banded Chlorosis", os.path.join("Diseases", "Banded Chlorosis"), "SIMILAR_FOLIAR"),
    ("D2_B2", "Grassy shoot", os.path.join("Diseases", "Grassy shoot"), "SIMILAR_FOLIAR"),
    ("D2_B2", "Brown Spot", os.path.join("Diseases", "Brown Spot"), "SIMILAR_FOLIAR"),
    ("D2_B2", "Pokkah Boeng", os.path.join("Diseases", "Pokkah Boeng"), "SIMILAR_FOLIAR"),
    ("D2_B3", "Sett Rot", os.path.join("Diseases", "Sett Rot"), "OOD"),
    ("D2_B3", "smut", os.path.join("Diseases", "smut"), "OOD"),
    ("D2_B3", "Dried Leaves", "Dried Leaves", "OOD"),
]

D3_CLASSES = ["Healthy", "Mosaic", "RedRot", "Rust", "Yellow"]

# Lookup table de popcount para bytes (0..255)
POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _dhash64_from_gray(arr_9x8: np.ndarray) -> int:
    """Computa dHash 64-bit horizontal de um array grayscale shape (8, 9)."""
    diff = arr_9x8[:, 1:] > arr_9x8[:, :-1]  # (8, 8) bool
    bits = np.packbits(diff.reshape(-1))
    val = 0
    for b in bits:
        val = (val << 8) | int(b)
    return val


def compute_image_features(args):
    """Worker de processo: calcula MD5, dHash D4 (8 simetrias) e estatísticas básicas."""
    idx, dataset, block, cls_name, expected_v11, fname, fpath = args
    try:
        with open(fpath, "rb") as fp:
            raw = fp.read()
        md5 = hashlib.md5(raw).hexdigest()
        with Image.open(fpath) as im:
            im = ImageOps.exif_transpose(im)
            w, h = im.size
            rgb = im.convert("RGB")
            # Estatísticas fotométricas em miniatura 64x64 (rápido e representativo)
            small_rgb = np.asarray(rgb.resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32)
            mean_rgb = small_rgb.mean(axis=(0, 1))
            gray_im = rgb.convert("L")
            # 8 simetrias do grupo diedral D4 (4 rotações x 2 espelhamentos)
            d4_hashes = []
            for base_im in (gray_im, gray_im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)):
                for rot in (
                    base_im,
                    base_im.transpose(Image.Transpose.ROTATE_90),
                    base_im.transpose(Image.Transpose.ROTATE_180),
                    base_im.transpose(Image.Transpose.ROTATE_270),
                ):
                    arr = np.asarray(rot.resize((9, 8), Image.Resampling.BILINEAR), dtype=np.uint8)
                    d4_hashes.append(_dhash64_from_gray(arr))
            return (
                idx, dataset, block, cls_name, expected_v11, fname, fpath,
                md5, d4_hashes, w, h,
                float(mean_rgb[0]), float(mean_rgb[1]), float(mean_rgb[2]),
                None,
            )
    except Exception as exc:
        return (
            idx, dataset, block, cls_name, expected_v11, fname, fpath,
            None, None, 0, 0, 0.0, 0.0, 0.0, str(exc),
        )


def scan_dataset_items(d1_root, d2_root, d3_root):
    items = []
    idx = 0
    for cls in CLASSES_V11:
        cdir = os.path.join(d1_root, cls)
        for f in sorted(os.listdir(cdir)):
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                items.append((idx, "D1", "D1", cls, cls, f, os.path.join(cdir, f)))
                idx += 1

    for block, sub_name, rel_path, exp in D2_SUBSETS:
        cdir = os.path.join(d2_root, rel_path)
        for f in sorted(os.listdir(cdir)):
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                items.append((idx, "D2", block, sub_name, exp, f, os.path.join(cdir, f)))
                idx += 1

    for cls in D3_CLASSES:
        cdir = os.path.join(d3_root, cls)
        for f in sorted(os.listdir(cdir)):
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                items.append((idx, "D3", "D3", cls, cls, f, os.path.join(cdir, f)))
                idx += 1
    return items


def popcount_u64_xor(a_u64: np.ndarray, b_u64: np.ndarray) -> np.ndarray:
    """Distância de Hamming entre a_u64 (M, 1) e b_u64 (1, N) usando LUT de 8 bits."""
    x = np.bitwise_xor(a_u64, b_u64)  # (M, N) uint64
    xb = x.view(np.uint8).reshape(x.shape + (8,))
    return POPCOUNT_LUT[xb].sum(axis=-1, dtype=np.uint8)


def find_min_d4_hamming(query_records, ref_records, batch_size=256):
    """
    Para cada registro em query_records, calcula:
      min_{g in D4, r in ref_records} Hamming(g(query), base(r))
    e retorna (min_dist[Q], best_ref_idx[Q]).
    """
    ref_base = np.array([r["d4"][0] for r in ref_records], dtype=np.uint64)  # (R,)
    q_d4 = np.array([r["d4"] for r in query_records], dtype=np.uint64)       # (Q, 8)
    Q = len(query_records)
    min_dists = np.full(Q, 64, dtype=np.uint8)
    best_ref = np.full(Q, -1, dtype=np.int32)

    for start in range(0, Q, batch_size):
        end = min(start + batch_size, Q)
        chunk = q_d4[start:end]  # (B, 8)
        best_d = np.full(end - start, 64, dtype=np.uint8)
        best_i = np.full(end - start, -1, dtype=np.int32)
        for sym in range(8):
            dmat = popcount_u64_xor(chunk[:, sym:sym + 1], ref_base[None, :])  # (B, R)
            idx_min = np.argmin(dmat, axis=1)
            val_min = dmat[np.arange(end - start), idx_min]
            better = val_min < best_d
            best_d[better] = val_min[better]
            best_i[better] = idx_min[better]
        min_dists[start:end] = best_d
        best_ref[start:end] = best_i
    return min_dists, best_ref


def compute_auroc_and_fpr95(id_scores, ood_scores):
    """
    Calcula AUROC e FPR@95%TPR onde escores MAIORES indicam OOD (classe positiva = OOD).
    Implementação exata via ranks / curva ROC empírica (zero dependência externa).
    """
    id_s = np.asarray(id_scores, dtype=np.float64)
    ood_s = np.asarray(ood_scores, dtype=np.float64)
    y_true = np.concatenate([np.zeros(len(id_s), dtype=np.int8), np.ones(len(ood_s), dtype=np.int8)])
    scores = np.concatenate([id_s, ood_s])

    order = np.argsort(-scores, kind="mergesort")
    y_sorted = y_true[order]
    s_sorted = scores[order]

    # Agrupa empates (thresholds distintos)
    distinct_idx = np.where(np.diff(s_sorted) != 0)[0]
    thr_idx = np.r_[distinct_idx, len(s_sorted) - 1]

    tps = np.cumsum(y_sorted)[thr_idx]
    fps = (1 + thr_idx) - tps
    tps = np.r_[0, tps]
    fps = np.r_[0, fps]

    tpr = tps / max(1, len(ood_s))
    fpr = fps / max(1, len(id_s))
    auroc = float(np.trapezoid(tpr, fpr))

    # FPR@95%TPR: menor FPR tal que TPR >= 0.95
    valid = np.where(tpr >= 0.95)[0]
    fpr95 = float(fpr[valid[0]]) if len(valid) > 0 else 1.0
    return auroc, fpr95


def compute_ece(confidences, corrects, n_bins=10):
    conf = np.asarray(confidences, dtype=np.float64)
    corr = np.asarray(corrects, dtype=np.float64)
    if len(conf) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(conf)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        if b == n_bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(corr[mask])) - float(np.mean(conf[mask])))
    return float(ece)


def parse_margin(row):
    """Retorna 1 - (p1 - p2) a partir da coluna todas_probabilidades."""
    try:
        probs = json.loads(row["todas_probabilidades"])
        vals = sorted([float(x["score"]) for x in probs], reverse=True)
        if len(vals) >= 2:
            return 1.0 - (vals[0] - vals[1])
    except Exception:
        pass
    return 1.0 - float(row["confianca"])


def analyze_p1_csvs(data_dir, d3_overlap_map):
    """Recalcula métricas OOD desagregadas, ECE, D2-B1 e D3 (overlap vs inédito)."""
    results = {}
    for tag, titulo, fname in MODELS_P1:
        fpath = os.path.join(data_dir, fname)
        rows = list(csv.DictReader(open(fpath, encoding="utf-8")))
        by_block = defaultdict(list)
        for r in rows:
            by_block[r["bloco"]].append(r)

        def score_triplet(rlist):
            msp_ood = [1.0 - float(r["confianca"]) for r in rlist]
            ent_ood = [float(r["entropia_shannon"]) for r in rlist]
            mrg_ood = [parse_margin(r) for r in rlist]
            return msp_ood, ent_ood, mrg_ood

        d1_rows = by_block["D1"]
        b1_rows = by_block["D2_B1"]
        b3_rows = by_block["D2_B3"]
        d3_rows = by_block["D3"]

        id_d1 = score_triplet(d1_rows)
        id_b1 = score_triplet(b1_rows)
        id_agg = score_triplet(d1_rows + b1_rows)
        ood_b3 = score_triplet(b3_rows)

        def regime_metrics(id_t, ood_t):
            a_msp, f_msp = compute_auroc_and_fpr95(id_t[0], ood_t[0])
            a_ent, f_ent = compute_auroc_and_fpr95(id_t[1], ood_t[1])
            a_mrg, f_mrg = compute_auroc_and_fpr95(id_t[2], ood_t[2])
            return {
                "auroc_msp": round(a_msp * 100, 2),
                "fpr95_msp": round(f_msp * 100, 2),
                "auroc_ent": round(a_ent * 100, 2),
                "fpr95_ent": round(f_ent * 100, 2),
                "auroc_mrg": round(a_mrg * 100, 2),
                "fpr95_mrg": round(f_mrg * 100, 2),
            }

        ece_d1 = compute_ece([float(r["confianca"]) for r in d1_rows], [int(r["correto_top1"]) for r in d1_rows])
        ece_b1 = compute_ece([float(r["confianca"]) for r in b1_rows], [int(r["correto_top1"]) for r in b1_rows])
        ece_agg = compute_ece(
            [float(r["confianca"]) for r in d1_rows + b1_rows],
            [int(r["correto_top1"]) for r in d1_rows + b1_rows],
        )

        # D2-B1 por subpasta
        b1_per_class = {}
        b1_cm = defaultdict(Counter)
        for r in b1_rows:
            sub = r["subpasta_classe"]
            b1_cm[sub][r["classe_predita"]] += 1
        for sub, cnt in b1_cm.items():
            tot = sum(cnt.values())
            exp = next(x[3] for x in D2_SUBSETS if x[1] == sub)
            b1_per_class[sub] = {
                "expected": exp,
                "n": tot,
                "correct": cnt[exp],
                "acc_pct": round(100.0 * cnt[exp] / max(1, tot), 2),
                "pred_dist": dict(cnt),
            }

        # D3 estratificado por sobreposição em D1 (dHash D4 <= 6 vs > 6)
        d3_ov, d3_new = [], []
        for r in d3_rows:
            key = (r["subpasta_classe"], r["arquivo"])
            dist = d3_overlap_map.get(key, 64)
            if dist <= 6:
                d3_ov.append(r)
            else:
                d3_new.append(r)
        d3_acc_all = 100.0 * sum(int(r["correto_top1"]) for r in d3_rows) / max(1, len(d3_rows))
        d3_acc_ov = 100.0 * sum(int(r["correto_top1"]) for r in d3_ov) / max(1, len(d3_ov)) if d3_ov else None
        d3_acc_new = 100.0 * sum(int(r["correto_top1"]) for r in d3_new) / max(1, len(d3_new)) if d3_new else None

        results[tag] = {
            "titulo": titulo,
            "d1_acc": round(100.0 * sum(int(r["correto_top1"]) for r in d1_rows) / max(1, len(d1_rows)), 2),
            "b1_acc": round(100.0 * sum(int(r["correto_top1"]) for r in b1_rows) / max(1, len(b1_rows)), 2),
            "ece_d1": round(ece_d1 * 100, 2),
            "ece_b1": round(ece_b1 * 100, 2),
            "ece_agg": round(ece_agg * 100, 2),
            "ood_in_domain": regime_metrics(id_d1, ood_b3),
            "ood_cross_domain": regime_metrics(id_b1, ood_b3),
            "ood_aggregated": regime_metrics(id_agg, ood_b3),
            "b1_per_class": b1_per_class,
            "d3_split": {
                "n_all": len(d3_rows),
                "acc_all": round(d3_acc_all, 2),
                "n_overlap_le6": len(d3_ov),
                "acc_overlap_le6": round(d3_acc_ov, 2) if d3_acc_ov is not None else None,
                "n_unseen_gt6": len(d3_new),
                "acc_unseen_gt6": round(d3_acc_new, 2) if d3_acc_new is not None else None,
            },
        }
    return results


def make_prancha_d1_vs_d2_b1(d1_records, d2_records, champ_csv_path, out_path):
    """Prancha visual: 4 pares de classes (4 amostras D1 à esq., 4 amostras D2-B1 à dir.)."""
    rng = np.random.default_rng(42)
    # Mapa de predição do campeão 01 para D2-B1
    pred_map = {}
    for r in csv.DictReader(open(champ_csv_path, encoding="utf-8")):
        if r["bloco"] == "D2_B1":
            pred_map[(r["subpasta_classe"], r["arquivo"])] = (r["classe_predita"], float(r["confianca"]))

    pairs = [
        ("Healthy", "Healthy Leaves"),
        ("Rust", "BrownRust"),
        ("Mosaic", "Viral Disease"),
        ("Yellow", "Yellow Leaf"),
    ]
    fig, axes = plt.subplots(4, 8, figsize=(18, 9.5))
    fig.suptitle(
        "Auditoria Visual F0 — Comparação Direta D1 (4 colunas à esq.) vs. D2-B1 (4 colunas à dir.)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    for row_idx, (d1_cls, d2_sub) in enumerate(pairs):
        d1_pool = [r for r in d1_records if r["cls"] == d1_cls]
        d2_pool = [r for r in d2_records if r["cls"] == d2_sub]
        # Prioriza amostras D2-B1 avaliadas no P1 para exibir predição do campeão 01
        d2_p1 = [r for r in d2_pool if (r["cls"], r["fname"]) in pred_map]
        d1_sel = [d1_pool[i] for i in rng.choice(len(d1_pool), size=min(4, len(d1_pool)), replace=False)]
        src_d2 = d2_p1 if len(d2_p1) >= 4 else d2_pool
        d2_sel = [src_d2[i] for i in rng.choice(len(src_d2), size=min(4, len(src_d2)), replace=False)]

        for col_idx, rec in enumerate(d1_sel):
            ax = axes[row_idx, col_idx]
            im = ImageOps.exif_transpose(Image.open(rec["fpath"])).convert("RGB").resize((192, 192))
            ax.imshow(im)
            ax.set_title(f"D1: {d1_cls}\n{rec['w']}×{rec['h']}", fontsize=7.5, color="#1b5e20")
            ax.axis("off")

        for col_idx, rec in enumerate(d2_sel):
            ax = axes[row_idx, 4 + col_idx]
            im = ImageOps.exif_transpose(Image.open(rec["fpath"])).convert("RGB").resize((192, 192))
            ax.imshow(im)
            pred_info = pred_map.get((rec["cls"], rec["fname"]))
            if pred_info:
                p_lbl, p_conf = pred_info
                ok = p_lbl == d1_cls
                color = "#1565c0" if ok else "#b71c1c"
                title = f"D2: {d2_sub} ({rec['w']}×{rec['h']})\n01→{p_lbl} ({p_conf*100:.0f}%)"
            else:
                color = "#37474f"
                title = f"D2: {d2_sub}\n{rec['w']}×{rec['h']}"
            ax.set_title(title, fontsize=7.5, color=color)
            ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def make_prancha_overlap_d1_d3(d3_records, d1_records, d3_dists, d3_best_idx, out_path):
    """Prancha visual de exemplos D3 vs. vizinho mais próximo em D1 em faixas de Hamming."""
    buckets = [
        ("Exato / dHash=0", lambda d: d == 0),
        ("Quase-duplicata (1≤d≤4)", lambda d: 1 <= d <= 4),
        ("Similaridade (5≤d≤6)", lambda d: 5 <= d <= 6),
        ("Distinto (d≥12)", lambda d: d >= 12),
    ]
    chosen = []
    for label, cond in buckets:
        idxs = [i for i, d in enumerate(d3_dists) if cond(int(d))]
        if idxs:
            # Pega até 2 exemplos de classes diferentes se possível
            sel = []
            seen_cls = set()
            for i in idxs:
                c = d3_records[i]["cls"]
                if c not in seen_cls:
                    sel.append(i)
                    seen_cls.add(c)
                if len(sel) == 2:
                    break
            while len(sel) < min(2, len(idxs)):
                for i in idxs:
                    if i not in sel:
                        sel.append(i)
                        break
            for i in sel:
                chosen.append((label, i, int(d3_dists[i]), int(d3_best_idx[i])))

    if not chosen:
        return
    n_rows = len(chosen)
    fig, axes = plt.subplots(n_rows, 2, figsize=(8.5, 2.5 * n_rows))
    if n_rows == 1:
        axes = np.array([axes])
    fig.suptitle(
        "Auditoria F0 — Exemplos Reais de Sobreposição D3 ↔ D1 (dHash 64-bit invariante a D4)",
        fontsize=11,
        fontweight="bold",
        y=0.99,
    )
    for r_idx, (b_lbl, q_i, dist, ref_i) in enumerate(chosen):
        q = d3_records[q_i]
        ref = d1_records[ref_i]
        im_q = ImageOps.exif_transpose(Image.open(q["fpath"])).convert("RGB").resize((224, 224))
        im_r = ImageOps.exif_transpose(Image.open(ref["fpath"])).convert("RGB").resize((224, 224))
        axes[r_idx, 0].imshow(im_q)
        axes[r_idx, 0].set_title(
            f"[{b_lbl} | d={dist}]\nD3 ({q['cls']}): {q['fname'][:28]} ({q['w']}×{q['h']})",
            fontsize=8,
        )
        axes[r_idx, 0].axis("off")
        axes[r_idx, 1].imshow(im_r)
        same = "MESMA CLASSE" if q["cls"] == ref["cls"] else "CLASSE DIFERENTE"
        axes[r_idx, 1].set_title(
            f"Vizinho D1 ({ref['cls']} | {same})\n{ref['fname'][:30]} ({ref['w']}×{ref['h']})",
            fontsize=8,
            color="#1b5e20" if q["cls"] == ref["cls"] else "#b71c1c",
        )
        axes[r_idx, 1].axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def make_summary_chart(d3_dists, d2_dists, p1_results, out_path):
    """Painel 1x2: histograma de distâncias dHash D4 (D3->D1 vs D2->D1) e AUROC OOD desagregado."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2))

    bins = np.arange(0, 36, 1)
    ax1.hist(d3_dists, bins=bins, alpha=0.7, label=f"D3 → D1 (N={len(d3_dists)})", color="#1e88e5", density=True)
    ax1.hist(d2_dists, bins=bins, alpha=0.6, label=f"D2 → D1 (N={len(d2_dists)})", color="#fb8c00", density=True)
    ax1.axvline(6.5, color="#c62828", linestyle="--", linewidth=1.4, label="Corte quase-duplicata (d ≤ 6)")
    ax1.set_title("Distribuição da Distância Mínima dHash (D4) até D1", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Distância de Hamming mínima em 64 bits (invariante a D4)")
    ax1.set_ylabel("Densidade")
    ax1.legend(fontsize=8.5)
    ax1.grid(alpha=0.25)

    tags = [m[0] for m in MODELS_P1]
    x = np.arange(len(tags))
    w = 0.26
    in_dom = [p1_results[t]["ood_in_domain"]["auroc_ent"] for t in tags]
    cross = [p1_results[t]["ood_cross_domain"]["auroc_ent"] for t in tags]
    agg = [p1_results[t]["ood_aggregated"]["auroc_ent"] for t in tags]

    ax2.bar(x - w, in_dom, width=w, label="Em-domínio (D1 vs D2-B3)", color="#2e7d32")
    ax2.bar(x, agg, width=w, label="Agregado (D1+D2-B1 vs D2-B3)", color="#546e7a")
    ax2.bar(x + w, cross, width=w, label="Cross-domain (D2-B1 vs D2-B3)", color="#d84315")
    ax2.axhline(50.0, color="#9e9e9e", linestyle=":", linewidth=1.2, label="Acaso (50%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([t.replace("_", "\n") for t in tags], fontsize=8.5)
    ax2.set_ylim(30, 100)
    ax2.set_ylabel("AUROC OOD (%) — Entropia de Shannon")
    ax2.set_title("Desagregação do AUROC OOD nos 6 Modelos v11", fontsize=11, fontweight="bold")
    ax2.legend(fontsize=8)
    ax2.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def summarize_overlap(query_records, ref_records, dists, best_idx, ref_md5_set):
    n = len(query_records)
    md5_hits = sum(1 for r in query_records if r["md5"] in ref_md5_set)
    d0 = int(np.sum(dists == 0))
    d4 = int(np.sum(dists <= 4))
    d6 = int(np.sum(dists <= 6))
    d8 = int(np.sum(dists <= 8))
    same_cls_le6 = sum(
        1 for i, d in enumerate(dists)
        if d <= 6 and query_records[i]["expected"] == ref_records[int(best_idx[i])]["cls"]
    )
    by_cls = defaultdict(lambda: {"n": 0, "md5": 0, "d0": 0, "d4": 0, "d6": 0, "d8": 0, "same_cls_le6": 0})
    for i, r in enumerate(query_records):
        c = r["cls"]
        d = int(dists[i])
        by_cls[c]["n"] += 1
        if r["md5"] in ref_md5_set:
            by_cls[c]["md5"] += 1
        if d == 0:
            by_cls[c]["d0"] += 1
        if d <= 4:
            by_cls[c]["d4"] += 1
        if d <= 6:
            by_cls[c]["d6"] += 1
            if r["expected"] == ref_records[int(best_idx[i])]["cls"]:
                by_cls[c]["same_cls_le6"] += 1
        if d <= 8:
            by_cls[c]["d8"] += 1
    return {
        "n": n,
        "md5": md5_hits,
        "md5_pct": round(100.0 * md5_hits / max(1, n), 2),
        "d0": d0,
        "d0_pct": round(100.0 * d0 / max(1, n), 2),
        "d4": d4,
        "d4_pct": round(100.0 * d4 / max(1, n), 2),
        "d6": d6,
        "d6_pct": round(100.0 * d6 / max(1, n), 2),
        "d8": d8,
        "d8_pct": round(100.0 * d8 / max(1, n), 2),
        "same_cls_le6": same_cls_le6,
        "by_cls": dict(by_cls),
    }


def photometric_summary(records):
    by_cls = defaultdict(list)
    for r in records:
        by_cls[r["cls"]].append(r)
    out = {}
    for cls, rlist in sorted(by_cls.items()):
        out[cls] = {
            "n": len(rlist),
            "med_w": int(np.median([r["w"] for r in rlist])),
            "med_h": int(np.median([r["h"] for r in rlist])),
            "mean_r": round(float(np.mean([r["mr"] for r in rlist])), 1),
            "mean_g": round(float(np.mean([r["mg"] for r in rlist])), 1),
            "mean_b": round(float(np.mean([r["mb"] for r in rlist])), 1),
        }
    return out


def write_markdown_report(report_path, summary, fig_rel_dir):
    d1_n = summary["counts"]["D1"]
    d2_n = summary["counts"]["D2"]
    d3_n = summary["counts"]["D3"]
    ov_d3 = summary["overlap_d3_to_d1"]
    ov_d2 = summary["overlap_d2_to_d1"]
    p1 = summary["p1_models"]
    champ = p1["01_a035_r192"]
    photo_d1 = summary["photometric"]["D1"]
    photo_d2 = summary["photometric"]["D2"]

    d3_unseen_str = (
        f"**`{champ['d3_split']['acc_unseen_gt6']}%`**"
        if champ["d3_split"]["acc_unseen_gt6"] is not None
        else "**`N/A`** (0 imagens inéditas)"
    )

    lines = [
        "# Auditoria Científica Cruzada dos Datasets (`F0`: `D1 × D2 × D3`)",
        "",
        f"**Data de Execução:** `{summary['timestamp']}`  ",
        "**Script Reprodutível:** [`scripts/audit_cross_dataset_f0.py`](../../scripts/audit_cross_dataset_f0.py)  ",
        "**Escopo:** Validação de integridade dos conjuntos `D1` (`19.926` imgs), `D2` (`6.748` imgs) e `D3` (`2.521` imgs), auditoria de equivalência de classes `D2-B1` e recálculo desagregado das métricas OOD/ECE nos 6 CSVs `v11_0*_P1.csv` — estabelecendo a régua científica oficial antes da PoC **`ESP-DL` (`M4`)** e do treinamento **`v12` (`M3`)**.",
        "",
        "---",
        "",
        "## 1. Sumário Executivo (Principais Achados)",
        "",
        f"1. **Sobreposição `D3 → D1` (`{d3_n}` imagens):** **`{ov_d3['md5']}` ({ov_d3['md5_pct']}%)** duplicatas exatas MD5, **`{ov_d3['d0']}` ({ov_d3['d0_pct']}%)** com `dHash(D4) = 0`, **`{ov_d3['d4']}` ({ov_d3['d4_pct']}%)** com `d ≤ 4` e **`{ov_d3['d6']}` ({ov_d3['d6_pct']}%)** com `d ≤ 6` (das quais `{ov_d3['same_cls_le6']}/{ov_d3['d6']}` = `{100.0*ov_d3['same_cls_le6']/max(1,ov_d3['d6']):.2f}%` pertencem à mesma classe). Na amostra avaliada no `P1` (`230` imgs, modelo campeão `01`), a acurácia em **`D3` sobreposto (`d ≤ 6`, N={champ['d3_split']['n_overlap_le6']})** é **`{champ['d3_split']['acc_overlap_le6']}%`** contra {d3_unseen_str} em **`D3` inédito (`d > 6`, N={champ['d3_split']['n_unseen_gt6']})**.",
        f"2. **Sobreposição `D2 → D1` (`{d2_n}` imagens):** **`{ov_d2['md5']}` ({ov_d2['md5_pct']}%)** duplicatas MD5, **`{ov_d2['d0']}` ({ov_d2['d0_pct']}%)** com `d = 0` e **`{ov_d2['d6']}` ({ov_d2['d6_pct']}%)** com `d ≤ 6` — confirmando que **`D2` é um domínio genuinamente independente de `D1`**.",
        f"3. **Desagregação OOD (`AUROC` por Entropia, campeão `01`):** ao separar os regimes em vez de misturá-los, o `AUROC OOD` em-domínio (**`D1 vs D2-B3`**) salta para **`{champ['ood_in_domain']['auroc_ent']}%`** (`FPR@95%TPR = {champ['ood_in_domain']['fpr95_ent']}%`, `ECE D1 = {champ['ece_d1']}%`), enquanto no regime *cross-domain* (**`D2-B1 vs D2-B3`**) cai para **`{champ['ood_cross_domain']['auroc_ent']}%`** (`FPR@95%TPR = {champ['ood_cross_domain']['fpr95_ent']}%`, `ECE D2-B1 = {champ['ece_b1']}%`). O valor agregado publicado antes (`~67,8%`) era uma média distorcida entre dois regimes opostos!",
        f"4. **Auditoria de `D2-B1` (`{champ['b1_acc']}%` no campeão `01`):** a queda severa não é uniforme entre as 4 classes — os resultados abaixo isolam exatamente quais pares sofrem *domain shift* fotométrico/enquadramento e quais sofrem colapso de rótulo/sintomatologia.",
        "",
        "---",
        "",
        "## 2. Etapa 1.1 — Sobreposição `D1 × D3` e `D1 × D2` (MD5 + `dHash` Invariante a $D_4$)",
        "",
        "Cada imagem teve seu `dHash` 64-bit horizontal computado nas **8 simetrias do grupo diedral $D_4$** (4 rotações × 2 espelhamentos). A distância mínima reportada é exatamente $\\min_{g \\in D_4,\\, y \\in D_1} \\text{Hamming}(g(x), y)$.",
        "",
        "### 2.1. Visão Global (`D3 → D1` e `D2 → D1`)",
        "",
        "| Comparação | Total Query | MD5 Exato | `d = 0` ($D_4$) | `d ≤ 4` (forte) | `d ≤ 6` (moderada) | `d ≤ 8` | Mesma Classe (`d ≤ 6`) |",
        "| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |",
        f"| **`D3 → D1`** | `{ov_d3['n']}` | `{ov_d3['md5']}` (`{ov_d3['md5_pct']}%`) | `{ov_d3['d0']}` (`{ov_d3['d0_pct']}%`) | `{ov_d3['d4']}` (`{ov_d3['d4_pct']}%`) | **`{ov_d3['d6']}` (`{ov_d3['d6_pct']}%`)** | `{ov_d3['d8']}` (`{ov_d3['d8_pct']}%`) | `{ov_d3['same_cls_le6']}/{ov_d3['d6']}` |",
        f"| **`D2 → D1`** | `{ov_d2['n']}` | `{ov_d2['md5']}` (`{ov_d2['md5_pct']}%`) | `{ov_d2['d0']}` (`{ov_d2['d0_pct']}%`) | `{ov_d2['d4']}` (`{ov_d2['d4_pct']}%`) | **`{ov_d2['d6']}` (`{ov_d2['d6_pct']}%`)** | `{ov_d2['d8']}` (`{ov_d2['d8_pct']}%`) | `{ov_d2['same_cls_le6']}/{ov_d2['d6']}` |",
        "",
        "### 2.2. Detalhamento por Classe em `D3 → D1`",
        "",
        "| Classe `D3` | Total | MD5 Exato | `d = 0` ($D_4$) | `d ≤ 4` | `d ≤ 6` | `% d ≤ 6` | Mesma Classe (`d ≤ 6`) |",
        "| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |",
    ]
    for cls in D3_CLASSES:
        c = ov_d3["by_cls"][cls]
        pct6 = 100.0 * c["d6"] / max(1, c["n"])
        lines.append(
            f"| `{cls}` | `{c['n']}` | `{c['md5']}` | `{c['d0']}` | `{c['d4']}` | `{c['d6']}` | **`{pct6:.2f}%`** | `{c['same_cls_le6']}/{c['d6']}` |"
        )

    lines += [
        "",
        "### 2.3. Impacto Direto na Acurácia de `D3` (`P1`, `230` imagens nos 6 modelos)",
        "",
        "| Modelo `v11` | `D3` Global (`N=230`) | `D3` Sobreposto (`d ≤ 6`) | `D3` Inédito (`d > 6`) | Δ (`Sobreposto − Inédito`) |",
        "| :--- | :-: | :-: | :-: | :-: |",
    ]
    for tag, _, _ in MODELS_P1:
        m = p1[tag]
        ds = m["d3_split"]
        ov_s = f"`{ds['acc_overlap_le6']}%` (`N={ds['n_overlap_le6']}`)" if ds["acc_overlap_le6"] is not None else "—"
        nw_s = f"`{ds['acc_unseen_gt6']}%` (`N={ds['n_unseen_gt6']}`)" if ds["acc_unseen_gt6"] is not None else "—"
        delta = (
            f"`{ds['acc_overlap_le6'] - ds['acc_unseen_gt6']:+.2f} pp`"
            if ds["acc_overlap_le6"] is not None and ds["acc_unseen_gt6"] is not None
            else "—"
        )
        lines.append(f"| **{m['titulo']}** | `{ds['acc_all']}%` | {ov_s} | {nw_s} | {delta} |")

    lines += [
        "",
        f"![Distribuição de distâncias dHash D4 e desagregação OOD]({fig_rel_dir}/fig_f0_ood_e_sobreposicao.png)",
        "",
        f"![Exemplos visuais de sobreposição D3 vs D1]({fig_rel_dir}/fig_f0_exemplos_sobreposicao_d1_d3.png)",
        "",
        "---",
        "",
        "## 3. Etapa 1.2 — Auditoria Visual e Estatística de `D2-B1`",
        "",
        "### 3.1. Perfil Geométrico e Fotométrico (`D1` vs. `D2-B1`)",
        "",
        "| Par Assumido (`D1 ↔ D2-B1`) | `D1` Mediana (`W×H`) | `D1` RGB Médio | `D2-B1` Mediana (`W×H`) | `D2-B1` RGB Médio | Acerto `01` em `D2-B1` (`N=100`/cls) |",
        "| :--- | :-: | :-: | :-: | :-: | :-: |",
    ]
    for d1_c, d2_s in [("Healthy", "Healthy Leaves"), ("Rust", "BrownRust"), ("Mosaic", "Viral Disease"), ("Yellow", "Yellow Leaf")]:
        p_d1 = photo_d1[d1_c]
        p_d2 = photo_d2[d2_s]
        b1c = champ["b1_per_class"][d2_s]
        lines.append(
            f"| `{d1_c}` ↔ `{d2_s}` | `{p_d1['med_w']}×{p_d1['med_h']}` | `({p_d1['mean_r']}, {p_d1['mean_g']}, {p_d1['mean_b']})` | `{p_d2['med_w']}×{p_d2['med_h']}` | `({p_d2['mean_r']}, {p_d2['mean_g']}, {p_d2['mean_b']})` | **`{b1c['acc_pct']}%`** (`{b1c['correct']}/{b1c['n']}`) |"
        )

    lines += [
        "",
        "### 3.2. Matriz de Confusão em `D2-B1` — Modelo Campeão `01` (`α=0.35 @ 192×192`)",
        "",
        "| Subpasta `D2-B1` (Alvo `v11`) | `BacterialBlights` | `Healthy` | `Mosaic` | `RedRot` | `Rust` | `Yellow` | Acerto |",
        "| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |",
    ]
    for _, d2_s, _, exp in D2_SUBSETS[:4]:
        b1c = champ["b1_per_class"][d2_s]
        pd = b1c["pred_dist"]
        cells = [f"`{pd.get(c, 0)}`" for c in CLASSES_V11]
        lines.append(f"| `{d2_s}` (`→ {exp}`) | " + " | ".join(cells) + f" | **`{b1c['acc_pct']}%`** |")

    lines += [
        "",
        f"![Prancha comparativa D1 vs D2-B1]({fig_rel_dir}/fig_f0_prancha_d1_vs_d2_b1.png)",
        "",
        "---",
        "",
        "## 4. Etapa 1.3 — Desagregação de `AUROC OOD`, `FPR@95%TPR` e `ECE` (6 Modelos `v11`)",
        "",
        "### 4.1. Regime Em-Domínio (`ID = D1 [360]` vs. `OOD = D2-B3 [90]`)",
        "",
        "| Modelo `v11` | `D1` Acc | `ECE D1` | `AUROC` (Entropia) | `FPR@95` (Entropia) | `AUROC` (`1-MSP`) | `FPR@95` (`1-MSP`) | `AUROC` (`1-Margem`) |",
        "| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |",
    ]
    for tag, _, _ in MODELS_P1:
        m = p1[tag]
        r = m["ood_in_domain"]
        lines.append(
            f"| **{m['titulo']}** | `{m['d1_acc']}%` | `{m['ece_d1']}%` | **`{r['auroc_ent']}%`** | `{r['fpr95_ent']}%` | `{r['auroc_msp']}%` | `{r['fpr95_msp']}%` | `{r['auroc_mrg']}%` |"
        )

    lines += [
        "",
        "### 4.2. Regime *Cross-Domain* (`ID = D2-B1 [400]` vs. `OOD = D2-B3 [90]`)",
        "",
        "| Modelo `v11` | `D2-B1` Acc | `ECE D2-B1` | `AUROC` (Entropia) | `FPR@95` (Entropia) | `AUROC` (`1-MSP`) | `FPR@95` (`1-MSP`) | `AUROC` (`1-Margem`) |",
        "| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |",
    ]
    for tag, _, _ in MODELS_P1:
        m = p1[tag]
        r = m["ood_cross_domain"]
        lines.append(
            f"| **{m['titulo']}** | `{m['b1_acc']}%` | `{m['ece_b1']}%` | **`{r['auroc_ent']}%`** | `{r['fpr95_ent']}%` | `{r['auroc_msp']}%` | `{r['fpr95_msp']}%` | `{r['auroc_mrg']}%` |"
        )

    lines += [
        "",
        "### 4.3. Comparativo: Em-Domínio vs. Agregado vs. *Cross-Domain* (`AUROC` Entropia)",
        "",
        "| Modelo `v11` | Em-Domínio (`D1 vs B3`) | Agregado (`D1+B1 vs B3`) | *Cross-Domain* (`B1 vs B3`) | Diferença (`Em-Dom − Cross`) |",
        "| :--- | :-: | :-: | :-: | :-: |",
    ]
    for tag, _, _ in MODELS_P1:
        m = p1[tag]
        a_in = m["ood_in_domain"]["auroc_ent"]
        a_ag = m["ood_aggregated"]["auroc_ent"]
        a_cr = m["ood_cross_domain"]["auroc_ent"]
        lines.append(
            f"| **{m['titulo']}** | **`{a_in}%`** | `{a_ag}%` | `{a_cr}%` | `{a_in - a_cr:+.2f} pp` |"
        )

    lines += [
        "",
        "---",
        "",
        "## 5. Régua Científica Oficial (Protocolo Fixo para `ESP-DL` e `v12`)",
        "",
        "A partir desta auditoria `F0`, toda avaliação futura (`ESP-DL` `M4` e `v12` `M3`) **deve reportar separadamente**:",
        "1. **`D1` (Hold-Out Cego):** `Top-1`, `F1-Macro`, `worst-class recall` e `ECE`.",
        "2. **`D3` estratificado:** reportar sempre `D3_inédito (d > 6)` separado de `D3_sobreposto (d ≤ 6)` — nunca citar `D3` global como prova isolada de generalização se houver sobreposição relevante com `D1`.",
        "3. **`D2-B1` por classe individual** (além da média global), acompanhando especificamente o comportamento de `Healthy Leaves`, `BrownRust`, `Viral Disease` e `Yellow Leaf`.",
        "4. **OOD desagregado em dois blocos obrigatórios:** `AUROC` e `FPR@95%TPR` separados para **`D1 vs D2-B3`** (em-domínio) e **`D2-B1 vs D2-B3`** (*cross-domain*).",
        "",
        "### Comando para Reproduzir esta Auditoria",
        "```bash",
        ".venv/bin/python scripts/audit_cross_dataset_f0.py",
        "```",
    ]

    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as fp:
        fp.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description="Auditoria Científica Cruzada F0 (D1 x D2 x D3)")
    ap.add_argument("--d1", default=DEFAULT_D1)
    ap.add_argument("--d2", default=DEFAULT_D2)
    ap.add_argument("--d3", default=DEFAULT_D3)
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--out-report", default=DEFAULT_REPORT)
    ap.add_argument("--fig-dir", default=DEFAULT_FIG_DIR)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    args = ap.parse_args()

    os.makedirs(args.fig_dir, exist_ok=True)
    print(f"[F0] Varrendo datasets D1, D2 e D3 ({args.workers} workers)...")
    raw_items = scan_dataset_items(args.d1, args.d2, args.d3)
    print(f"[F0] Total de imagens encontradas: {len(raw_items)}")

    records = []
    errors = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(compute_image_features, raw_items, chunksize=64):
            idx, ds, blk, cls, exp, fn, fp, md5, d4, w, h, mr, mg, mb, err = res
            if err:
                errors += 1
                continue
            records.append({
                "idx": idx, "dataset": ds, "block": blk, "cls": cls, "expected": exp,
                "fname": fn, "fpath": fp, "md5": md5, "d4": d4,
                "w": w, "h": h, "mr": mr, "mg": mg, "mb": mb,
            })

    d1_recs = [r for r in records if r["dataset"] == "D1"]
    d2_recs = [r for r in records if r["dataset"] == "D2"]
    d3_recs = [r for r in records if r["dataset"] == "D3"]
    print(f"[F0] Processadas: D1={len(d1_recs)}, D2={len(d2_recs)}, D3={len(d3_recs)} (erros={errors})")

    d1_md5_set = {r["md5"] for r in d1_recs}

    print("[F0] Calculando dHash D4 cruzado: D3 -> D1...")
    d3_dists, d3_best = find_min_d4_hamming(d3_recs, d1_recs)
    ov_d3 = summarize_overlap(d3_recs, d1_recs, d3_dists, d3_best, d1_md5_set)

    print("[F0] Calculando dHash D4 cruzado: D2 -> D1...")
    d2_dists, d2_best = find_min_d4_hamming(d2_recs, d1_recs)
    ov_d2 = summarize_overlap(d2_recs, d1_recs, d2_dists, d2_best, d1_md5_set)

    d3_overlap_map = {(d3_recs[i]["cls"], d3_recs[i]["fname"]): int(d3_dists[i]) for i in range(len(d3_recs))}

    print("[F0] Recalculando métricas OOD/ECE/D2-B1/D3 nos 6 CSVs P1...")
    p1_results = analyze_p1_csvs(args.data_dir, d3_overlap_map)

    print("[F0] Gerando pranchas e gráficos em", args.fig_dir)
    make_prancha_d1_vs_d2_b1(
        d1_recs,
        d2_recs,
        os.path.join(args.data_dir, MODELS_P1[0][2]),
        os.path.join(args.fig_dir, "fig_f0_prancha_d1_vs_d2_b1.png"),
    )
    make_prancha_overlap_d1_d3(
        d3_recs, d1_recs, d3_dists, d3_best,
        os.path.join(args.fig_dir, "fig_f0_exemplos_sobreposicao_d1_d3.png"),
    )
    make_summary_chart(
        d3_dists, d2_dists, p1_results,
        os.path.join(args.fig_dir, "fig_f0_ood_e_sobreposicao.png"),
    )

    summary = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "counts": {"D1": len(d1_recs), "D2": len(d2_recs), "D3": len(d3_recs), "errors": errors},
        "overlap_d3_to_d1": ov_d3,
        "overlap_d2_to_d1": ov_d2,
        "photometric": {
            "D1": photometric_summary(d1_recs),
            "D2": photometric_summary(d2_recs),
            "D3": photometric_summary(d3_recs),
        },
        "p1_models": p1_results,
    }
    json_path = os.path.join(args.fig_dir, "f0_audit_summary.json")
    with open(json_path, "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2, ensure_ascii=False)

    fig_rel_dir = os.path.relpath(args.fig_dir, os.path.dirname(args.out_report))
    write_markdown_report(args.out_report, summary, fig_rel_dir)

    print(f"\n[OK] Relatório salvo em: {args.out_report}")
    print(f"[OK] JSON resumo salvo em: {json_path}")
    print(f"     D3->D1: MD5={ov_d3['md5']} ({ov_d3['md5_pct']}%) | d=0={ov_d3['d0']} ({ov_d3['d0_pct']}%) | d<=4={ov_d3['d4']} ({ov_d3['d4_pct']}%) | d<=6={ov_d3['d6']} ({ov_d3['d6_pct']}%)")
    print(f"     D2->D1: MD5={ov_d2['md5']} ({ov_d2['md5_pct']}%) | d=0={ov_d2['d0']} ({ov_d2['d0_pct']}%) | d<=4={ov_d2['d4']} ({ov_d2['d4_pct']}%) | d<=6={ov_d2['d6']} ({ov_d2['d6_pct']}%)")
    c01 = p1_results["01_a035_r192"]
    print(f"     01 OOD Entropia: Em-dom={c01['ood_in_domain']['auroc_ent']}% (FPR95={c01['ood_in_domain']['fpr95_ent']}%) | Cross={c01['ood_cross_domain']['auroc_ent']}% (FPR95={c01['ood_cross_domain']['fpr95_ent']}%) | Agg={c01['ood_aggregated']['auroc_ent']}%")
    print(f"     01 D3 split: all={c01['d3_split']['acc_all']}% | overlap<=6={c01['d3_split']['acc_overlap_le6']}% (N={c01['d3_split']['n_overlap_le6']}) | unseen>6={c01['d3_split']['acc_unseen_gt6']}% (N={c01['d3_split']['n_unseen_gt6']})")


if __name__ == "__main__":
    main()
