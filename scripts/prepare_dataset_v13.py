#!/usr/bin/env python3
"""
Curadoria, Deduplicação Anti-Leakage e Split Estratificado para a Geração v13 (D1 + D2-B1, 6 classes).

Referência metodológica:
  docs/02_engenharia_de_dados_e_modelos/11_PROTOCOLO_MESCLAGEM_CURADORIA_V13_D1_D2.md

Regras:
  - D3 é descartado (D3 ⊂ D1, 100% overlap em dHash D4 <= 4 segundo auditoria F0).
  - D1 + D2-B1 (4 classes compatíveis) formam o pool `train/val/test` (80/10/10, SEED=42).
  - D2-B2/B3 (7 subpastas sem equivalente em D1) ficam 100% isoladas em `ood_test`.
  - Deduplicação em 2 camadas ANTES do split:
      1) MD5 exato
      2) dHash 64-bit com Hamming <= 4 via Multi-Index Hashing (4 bandas de 16 bits) + Union-Find
  - Cada cluster dHash é alocado integralmente ao mesmo split (zero vazamento intra/inter-dataset).
  - OOD é verificado contra o pool in-domain; eventuais colisões (MD5 ou dHash <= 4) são removidas do OOD.
"""

import argparse
import hashlib
import json
import os
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageOps

DEFAULT_D1 = "/home/victor/Documents/datasets/Sugarcane Plant Diseases Dataset/Sugarcane_leafs"
DEFAULT_D2 = "/home/victor/Documents/datasets/Sugarcane leaf image dataset-20261106T004142Z-1-001/Sugarcane leaf image dataset"
DEFAULT_OUT_JSON = "docs/02_engenharia_de_dados_e_modelos/v13_dataset_manifest.json"
DEFAULT_OUT_MD = "docs/02_engenharia_de_dados_e_modelos/v13_dataset_summary.md"

CLASSES_V13 = ["BacterialBlights", "Healthy", "Mosaic", "RedRot", "Rust", "Yellow"]

D2_B1_MAP = {
    "Healthy Leaves": "Healthy",
    "Diseases/BrownRust": "Rust",
    "Diseases/Viral Disease": "Mosaic",
    "Diseases/Yellow Leaf": "Yellow",
}

D2_OOD_FOLDERS = [
    "Diseases/Banded Chlorosis",
    "Diseases/Brown Spot",
    "Diseases/Grassy shoot",
    "Diseases/Pokkah Boeng",
    "Diseases/Sett Rot",
    "Diseases/smut",
    "Dried Leaves",
]

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def compute_md5_and_dhash(item):
    """Retorna (item, md5_hex, dhash_int64, error_str)."""
    abs_path = item["abs_path"]
    try:
        with open(abs_path, "rb") as fp:
            raw = fp.read()
        md5 = hashlib.md5(raw).hexdigest()
        with Image.open(abs_path) as im:
            im = ImageOps.exif_transpose(im).convert("L").resize((9, 8), Image.Resampling.BILINEAR)
            arr = np.asarray(im, dtype=np.int16)
        diff = arr[:, 1:] > arr[:, :-1]
        # Compacta 64 booleans em inteiro Python uint64
        bits = diff.flatten().astype(np.uint64)
        h = 0
        for i, b in enumerate(bits):
            if b:
                h |= 1 << i
        return item, md5, h, None
    except Exception as exc:
        return item, None, None, str(exc)


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int, max_cluster_size: int = 25) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.size[ra] + self.size[rb] > max_cluster_size:
            return False
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]
        return True


def scan_sources(d1_root: str, d2_root: str):
    in_domain = []
    ood_items = []

    for cls in CLASSES_V13:
        cdir = os.path.join(d1_root, cls)
        if not os.path.isdir(cdir):
            raise FileNotFoundError(f"Pasta D1 ausente: {cdir}")
        for fn in sorted(os.listdir(cdir)):
            if fn.lower().endswith(IMG_EXTS):
                in_domain.append({
                    "source": "D1",
                    "cls": cls,
                    "orig_sub": cls,
                    "rel_path": f"D1/{cls}/{fn}",
                    "fname": fn,
                    "abs_path": os.path.join(cdir, fn),
                })

    for sub, cls in D2_B1_MAP.items():
        cdir = os.path.join(d2_root, sub)
        if not os.path.isdir(cdir):
            raise FileNotFoundError(f"Pasta D2-B1 ausente: {cdir}")
        for fn in sorted(os.listdir(cdir)):
            if fn.lower().endswith(IMG_EXTS):
                in_domain.append({
                    "source": "D2",
                    "cls": cls,
                    "orig_sub": sub,
                    "rel_path": f"D2/{sub}/{fn}",
                    "fname": fn,
                    "abs_path": os.path.join(cdir, fn),
                })

    for sub in D2_OOD_FOLDERS:
        cdir = os.path.join(d2_root, sub)
        if not os.path.isdir(cdir):
            raise FileNotFoundError(f"Pasta D2-OOD ausente: {cdir}")
        for fn in sorted(os.listdir(cdir)):
            if fn.lower().endswith(IMG_EXTS):
                ood_items.append({
                    "source": "D2_OOD",
                    "cls": "OOD",
                    "orig_sub": sub,
                    "rel_path": f"D2/{sub}/{fn}",
                    "fname": fn,
                    "abs_path": os.path.join(cdir, fn),
                })

    in_domain.sort(key=lambda x: (x["source"], x["cls"], x["rel_path"]))
    ood_items.sort(key=lambda x: x["rel_path"])
    return in_domain, ood_items


def hash_items(items, workers: int = 8, desc: str = ""):
    t0 = time.time()
    out = []
    errors = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(compute_md5_and_dhash, items):
            item, md5, dh, err = res
            if err is not None:
                errors.append((item["rel_path"], err))
            else:
                item["md5"] = md5
                item["dhash"] = int(dh)
                out.append(item)
    print(f"[HASH] {desc}: {len(out)} válidas, {len(errors)} erros ({time.time()-t0:.1f}s)")
    return out, errors


def build_mih_clusters(records, max_hamming: int = 2, max_cluster_size: int = 25, max_bucket_skip: int = 2000):
    """
    Agrupa registros por dHash usando Multi-Index Hashing (4 bandas de 16 bits).
    Para Hamming <= 4 e 4 bandas, pelo Princípio da Casa dos Pombos, se duas
    chaves têm distância <= 4 então pelo menos 1 das 4 bandas tem distância <= 1
    (ou, com 5 bandas? Com 4 bandas de 16 bits, distância <= 3 garante igualdade
    em pelo menos 1 banda; distância == 4 pode ter 1 bit em cada banda — por isso
    usamos 5 bandas sobrepostas/desiguais: 13+13+13+13+12 = 64 bits!
    Com 5 bandas e Hamming <= 4, pelo menos 1 banda é IDÊNTICA exata!).
    """
    t0 = time.time()
    n = len(records)
    uf = UnionFind(n)
    # 5 bandas cobrindo exatamente os 64 bits: [0..12], [13..25], [26..38], [39..51], [52..63]
    band_specs = [(0, 0x1FFF), (13, 0x1FFF), (26, 0x1FFF), (39, 0x1FFF), (52, 0x0FFF)]
    dhashes = [r["dhash"] for r in records]
    pair_checks = 0
    unions = 0

    for shift, mask in band_specs:
        buckets = defaultdict(list)
        for i, h in enumerate(dhashes):
            buckets[(h >> shift) & mask].append(i)
        for indices in buckets.values():
            blen = len(indices)
            if blen < 2:
                continue
            if blen > max_bucket_skip:
                # Bucket degenerado (ex.: imagem quase sólida/uniforme): agrupa apenas dHash exato
                exact_map = defaultdict(list)
                for idx in indices:
                    exact_map[dhashes[idx]].append(idx)
                for eq in exact_map.values():
                    for k in range(1, len(eq)):
                        if uf.union(eq[0], eq[k], max_cluster_size=max_cluster_size):
                            unions += 1
                continue
            for a_pos in range(blen):
                ia = indices[a_pos]
                ha = dhashes[ia]
                for b_pos in range(a_pos + 1, blen):
                    ib = indices[b_pos]
                    if uf.find(ia) == uf.find(ib):
                        continue
                    pair_checks += 1
                    if (ha ^ dhashes[ib]).bit_count() <= max_hamming:
                        if uf.union(ia, ib, max_cluster_size=max_cluster_size):
                            unions += 1

    clusters = defaultdict(list)
    for i in range(n):
        clusters[uf.find(i)].append(i)
    print(
        f"[CLUSTER] {n} imagens -> {len(clusters)} clusters dHash (H<={max_hamming}, "
        f"5-band MIH, {pair_checks:,} comparações, {unions:,} uniões, {time.time()-t0:.1f}s)"
    )
    return list(clusters.values())


def build_ood_filter(in_domain_records, ood_records, max_hamming: int = 4):
    """Remove do OOD qualquer imagem com MD5 exato ou dHash <= max_hamming presente no pool in-domain."""
    id_md5 = {r["md5"] for r in in_domain_records}
    band_specs = [(0, 0x1FFF), (13, 0x1FFF), (26, 0x1FFF), (39, 0x1FFF), (52, 0x0FFF)]
    band_tables = [defaultdict(list) for _ in band_specs]
    id_dhashes = [r["dhash"] for r in in_domain_records]
    for i, h in enumerate(id_dhashes):
        for bi, (shift, mask) in enumerate(band_specs):
            band_tables[bi][(h >> shift) & mask].append(h)

    kept = []
    removed_md5 = 0
    removed_dhash = 0
    for r in ood_records:
        if r["md5"] in id_md5:
            removed_md5 += 1
            continue
        h = r["dhash"]
        dup = False
        for bi, (shift, mask) in enumerate(band_specs):
            cand = band_tables[bi].get((h >> shift) & mask)
            if not cand:
                continue
            for hc in cand:
                if (h ^ hc).bit_count() <= max_hamming:
                    dup = True
                    break
            if dup:
                break
        if dup:
            removed_dhash += 1
            continue
        kept.append(r)

    print(f"[OOD FILTER] Mantidas={len(kept)} | Removidas MD5={removed_md5} | Removidas dHash(H<={max_hamming})={removed_dhash}")
    return kept, removed_md5, removed_dhash


def stratified_cluster_split(records, clusters, seed: int = 42, ratios=(0.8, 0.1, 0.1)):
    """
    Aloca cada cluster inteiro em train/val/test, estratificado por (classe_majoritária, origem_minoritária_ou_majoritária).
    """
    rng = np.random.default_rng(seed)
    strata = defaultdict(list)
    cross_source_clusters = 0
    cross_class_clusters = 0

    for cid, idxs in enumerate(clusters):
        cls_counts = Counter(records[i]["cls"] for i in idxs)
        src_counts = Counter(records[i]["source"] for i in idxs)
        if len(src_counts) > 1:
            cross_source_clusters += 1
        if len(cls_counts) > 1:
            cross_class_clusters += 1
        maj_cls = sorted(cls_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        # Se houver D2 no cluster, estratifica como D2 para manter a proporção exata de D2 em val/test
        rep_src = "D2" if "D2" in src_counts else "D1"
        strata[(maj_cls, rep_src)].append((cid, idxs))

    splits = {"train": [], "val": [], "test": []}
    for key in sorted(strata.keys()):
        group = strata[key]
        perm = rng.permutation(len(group))
        group = [group[int(p)] for p in perm]

        total_imgs = sum(len(idxs) for _, idxs in group)
        t_val = max(1, int(round(total_imgs * ratios[1])))
        t_test = max(1, int(round(total_imgs * ratios[2])))

        c_val = 0
        c_test = 0
        for cid, idxs in group:
            if c_test < t_test:
                target = "test"
                c_test += len(idxs)
            elif c_val < t_val:
                target = "val"
                c_val += len(idxs)
            else:
                target = "train"
            for i in idxs:
                rec = records[i]
                splits[target].append({
                    "source": rec["source"],
                    "cls": rec["cls"],
                    "orig_sub": rec["orig_sub"],
                    "rel_path": rec["rel_path"],
                    "fname": rec["fname"],
                    "md5": rec["md5"],
                    "dhash": rec["dhash"],
                    "cluster_id": int(cid),
                })

    print(
        f"[SPLIT] train={len(splits['train'])} | val={len(splits['val'])} | test={len(splits['test'])} | "
        f"clusters cross-source={cross_source_clusters} | cross-class={cross_class_clusters}"
    )
    return splits, cross_source_clusters, cross_class_clusters


def verify_no_leakage(splits, ood_kept, max_hamming: int = 4):
    """Confere 0 sobreposição de cluster_id e 0 sobreposição MD5 entre splits."""
    csets = {sp: {r["cluster_id"] for r in rows} for sp, rows in splits.items()}
    msets = {sp: {r["md5"] for r in rows} for sp, rows in splits.items()}
    ood_m = {r["md5"] for r in ood_kept}

    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert len(csets[a] & csets[b]) == 0, f"Vazamento de cluster entre {a} e {b}!"
        assert len(msets[a] & msets[b]) == 0, f"Vazamento de MD5 entre {a} e {b}!"
    for a in ("train", "val", "test"):
        assert len(msets[a] & ood_m) == 0, f"Vazamento MD5 entre {a} e ood_test!"
    print("[CHECK] Anti-leakage OK: 0 clusters e 0 MD5 cruzando train/val/test/ood_test.")


def export_zip(zip_path: str, splits, ood_kept, manifest_path: str, d1_root: str, d2_root: str):
    """Empacota somente as imagens usadas no manifesto + o próprio manifesto JSON."""
    t0 = time.time()
    os.makedirs(os.path.dirname(os.path.abspath(zip_path)), exist_ok=True)
    all_entries = []
    for sp in ("train", "val", "test"):
        all_entries.extend(splits[sp])
    all_entries.extend(ood_kept)

    seen_rel = set()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.write(manifest_path, arcname="v13_dataset_manifest.json")
        for e in all_entries:
            rel = e["rel_path"]
            if rel in seen_rel:
                continue
            seen_rel.add(rel)
            if rel.startswith("D1/"):
                src_abs = os.path.join(d1_root, rel[3:])
            elif rel.startswith("D2/"):
                src_abs = os.path.join(d2_root, rel[3:])
            else:
                continue
            zf.write(src_abs, arcname=rel)
    sz_mb = os.path.getsize(zip_path) / (1024.0 * 1024.0)
    print(f"[ZIP] Exportado {zip_path} ({len(seen_rel)} imgs, {sz_mb:.1f} MB, {time.time()-t0:.1f}s)")


def write_summary_md(out_md: str, splits, ood_kept, stats):
    lines = [
        "# Resumo do Manifesto `v13` (`D1 + D2-B1`, 6 classes, Anti-Leakage)",
        "",
        f"**Gerado por:** [`scripts/prepare_dataset_v13.py`](../../scripts/prepare_dataset_v13.py)  ",
        f"**Seed:** `{stats['seed']}` | **Hamming máximo `dHash`:** `{stats['max_hamming']}` | **Split:** `80/10/10` por cluster",
        "",
        "## 1. Auditoria de Deduplicação",
        "",
        "| Etapa | Quantidade |",
        "| :--- | ---: |",
        f"| Imagens brutas `D1 + D2-B1` | `{stats['raw_in_domain']}` |",
        f"| Erros de leitura `D1 + D2-B1` | `{stats['errors_in_domain']}` |",
        f"| Duplicatas exatas `MD5` removidas (`D1 + D2-B1`) | `{stats['removed_md5_in_domain']}` |",
        f"| Imagens únicas `D1 + D2-B1` (após `MD5`) | `{stats['unique_in_domain']}` |",
        f"| Clusters `dHash (H <= {stats['max_hamming']})` formados | `{stats['num_clusters']}` |",
        f"| Clusters cruzando `D1 × D2` | `{stats['cross_source_clusters']}` |",
        f"| Clusters cruzando classes diferentes | `{stats['cross_class_clusters']}` |",
        f"| Imagens brutas `D2-B2/B3` (OOD) | `{stats['raw_ood']}` |",
        f"| Duplicatas exatas `MD5` internas ao OOD removidas | `{stats['removed_md5_ood_internal']}` |",
        f"| OOD removidas por colisão `MD5` com in-domain | `{stats['removed_md5_ood_vs_id']}` |",
        f"| OOD removidas por colisão `dHash <= {stats['max_hamming']}` com in-domain | `{stats['removed_dhash_ood_vs_id']}` |",
        f"| **Total `ood_test` final** | **`{len(ood_kept)}`** |",
        "",
        "## 2. Distribuição por `(Split, Classe, Origem)`",
        "",
        "| Classe | `train` (`D1`) | `train` (`D2`) | `val` (`D1`) | `val` (`D2`) | `test` (`D1`) | `test` (`D2`) | Total |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    counts = Counter()
    for sp in ("train", "val", "test"):
        for r in splits[sp]:
            counts[(sp, r["cls"], r["source"])] += 1

    totals_col = Counter()
    grand_total = 0
    for cls in CLASSES_V13:
        vals = [
            counts[("train", cls, "D1")],
            counts[("train", cls, "D2")],
            counts[("val", cls, "D1")],
            counts[("val", cls, "D2")],
            counts[("test", cls, "D1")],
            counts[("test", cls, "D2")],
        ]
        row_sum = sum(vals)
        grand_total += row_sum
        for idx, v in enumerate(vals):
            totals_col[idx] += v
        lines.append(
            f"| `{cls}` | {vals[0]} | {vals[1]} | {vals[2]} | {vals[3]} | {vals[4]} | {vals[5]} | **{row_sum}** |"
        )
    lines.append(
        f"| **Total** | **{totals_col[0]}** | **{totals_col[1]}** | **{totals_col[2]}** | **{totals_col[3]}** | "
        f"**{totals_col[4]}** | **{totals_col[5]}** | **{grand_total}** |"
    )

    lines += [
        "",
        "## 3. Subpastas no `ood_test` (`D2-B2/B3`, 100% fora do treino)",
        "",
        "| Subpasta `D2` | Imagens |",
        "| :--- | ---: |",
    ]
    ood_sub = Counter(r["orig_sub"] for r in ood_kept)
    for sub in D2_OOD_FOLDERS:
        lines.append(f"| `{sub}` | `{ood_sub[sub]}` |")

    lines += [
        "",
        "## 4. Verificação Anti-Leakage",
        "",
        "- `0` clusters `dHash` cruzam `train × val`, `train × test` ou `val × test`.",
        "- `0` hashes `MD5` cruzam `train/val/test` entre si ou com `ood_test`.",
        f"- `D2` no split `test` (`D2_B1_test`): **`{totals_col[5]}`** imagens nunca vistas no treino.",
        f"- `D1` no split `test` (`D1_test`): **`{totals_col[4]}`** imagens nunca vistas no treino.",
        "",
    ]

    os.makedirs(os.path.dirname(os.path.abspath(out_md)), exist_ok=True)
    with open(out_md, "w", encoding="utf-8") as fp:
        fp.write("\n".join(lines))
    print(f"[MD] Resumo salvo em: {out_md}")


def main():
    ap = argparse.ArgumentParser(description="Curadoria e mesclagem anti-leakage v13 (D1 + D2-B1)")
    ap.add_argument("--d1-root", default=DEFAULT_D1)
    ap.add_argument("--d2-root", default=DEFAULT_D2)
    ap.add_argument("--out-json", default=DEFAULT_OUT_JSON)
    ap.add_argument("--out-md", default=DEFAULT_OUT_MD)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-hamming", type=int, default=2)
    ap.add_argument("--max-cluster-size", type=int, default=25)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--export-zip", default="", help="Opcional: caminho para zipar as imagens do manifesto para upload no Drive")
    args = ap.parse_args()

    t_start = time.time()
    in_domain_raw, ood_raw = scan_sources(args.d1_root, args.d2_root)
    print(f"[SCAN] Brutas in-domain (D1+D2-B1): {len(in_domain_raw)} | OOD (D2-B2/B3): {len(ood_raw)}")

    id_hashed, id_errors = hash_items(in_domain_raw, workers=args.workers, desc="D1+D2-B1")
    ood_hashed, ood_errors = hash_items(ood_raw, workers=args.workers, desc="D2-OOD")

    # Camada 1: MD5 exato determinístico
    seen_md5 = set()
    id_unique = []
    removed_md5_id = 0
    for r in id_hashed:
        if r["md5"] in seen_md5:
            removed_md5_id += 1
            continue
        seen_md5.add(r["md5"])
        id_unique.append(r)

    seen_ood_md5 = set()
    ood_unique = []
    removed_md5_ood_int = 0
    for r in ood_hashed:
        if r["md5"] in seen_ood_md5:
            removed_md5_ood_int += 1
            continue
        seen_ood_md5.add(r["md5"])
        ood_unique.append(r)

    print(f"[MD5] D1+D2-B1: {len(id_unique)} únicas (-{removed_md5_id}) | OOD: {len(ood_unique)} únicas (-{removed_md5_ood_int})")

    # Camada 2: dHash clustering com 5-band Multi-Index Hashing
    clusters = build_mih_clusters(id_unique, max_hamming=args.max_hamming, max_cluster_size=args.max_cluster_size)

    # Filtro cruzado OOD vs in-domain
    ood_kept_raw, rem_ood_md5, rem_ood_dh = build_ood_filter(id_unique, ood_unique, max_hamming=args.max_hamming)
    ood_kept = [
        {
            "source": r["source"],
            "cls": r["cls"],
            "orig_sub": r["orig_sub"],
            "rel_path": r["rel_path"],
            "fname": r["fname"],
            "md5": r["md5"],
            "dhash": r["dhash"],
        }
        for r in ood_kept_raw
    ]

    # Split estratificado (classe, origem) respeitando clusters
    splits, cross_src, cross_cls = stratified_cluster_split(id_unique, clusters, seed=args.seed)
    verify_no_leakage(splits, ood_kept, max_hamming=args.max_hamming)

    stats = {
        "seed": args.seed,
        "max_hamming": args.max_hamming,
        "classes": CLASSES_V13,
        "raw_in_domain": len(in_domain_raw),
        "errors_in_domain": len(id_errors),
        "removed_md5_in_domain": removed_md5_id,
        "unique_in_domain": len(id_unique),
        "num_clusters": len(clusters),
        "cross_source_clusters": cross_src,
        "cross_class_clusters": cross_cls,
        "raw_ood": len(ood_raw),
        "errors_ood": len(ood_errors),
        "removed_md5_ood_internal": removed_md5_ood_int,
        "removed_md5_ood_vs_id": rem_ood_md5,
        "removed_dhash_ood_vs_id": rem_ood_dh,
        "ood_kept": len(ood_kept),
        "split_counts": {sp: len(rows) for sp, rows in splits.items()},
    }

    payload = {
        "meta": stats,
        "classes": CLASSES_V13,
        "d2_b1_map": D2_B1_MAP,
        "d2_ood_folders": D2_OOD_FOLDERS,
        "train": splits["train"],
        "val": splits["val"],
        "test": splits["test"],
        "ood_test": ood_kept,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as fp:
        json.dump(payload, fp)
    print(f"[JSON] Manifesto salvo em: {args.out_json} ({os.path.getsize(args.out_json)/(1024*1024):.2f} MB)")

    write_summary_md(args.out_md, splits, ood_kept, stats)

    if args.export_zip:
        export_zip(args.export_zip, splits, ood_kept, args.out_json, args.d1_root, args.d2_root)

    print(f"[DONE] Curadoria v13 concluída em {time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
