#!/usr/bin/env python3
"""
Suite T6 — Coleta e Analise de Tempo de CPU e Consumo de Memoria por Task (ESP32-S3)

Consulta o endpoint sob demanda GET /api/tasks do firmware (Camada A: RunTimeStats +
Stack High-Water Mark; Camada B no build [env:esp32-s3-profile]: Heap SRAM/PSRAM por task),
calcula deltas unsigned de 32 bits entre T0 e T1 e exporta tabela Markdown + CSV + JSON.

Exemplos de uso:
  1) Snapshot unico:
     .venv/bin/python scripts/profile_tasks.py --host 192.168.4.1 --mode snapshot

  2) Janela de 15s (ex.: enquanto roda benchmark manualmente):
     .venv/bin/python scripts/profile_tasks.py --host 192.168.4.1 --mode window --duration 15 \
       --out-prefix docs/05_testes_de_desempenho/dados/t6_tasks

  3) Envolvendo um comando de benchmark (T6 automatizado):
     .venv/bin/python scripts/profile_tasks.py --host 192.168.4.1 --mode window \
       --cmd ".venv/bin/python model_inference_tests/run_silicon_parity_v11.py --host 192.168.4.1 --per-class 10" \
       --out-prefix docs/05_testes_de_desempenho/dados/t6_parity

  4) Reprocessamento offline de dois snapshots JSON salvos:
     .venv/bin/python scripts/profile_tasks.py --from-json t0.json t1.json
"""

from __future__ import annotations

import argparse
import csv
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from urllib.request import urlopen


UINT32_MASK = 0xFFFFFFFF


def u32_delta(end_val: int | float, start_val: int | float) -> int:
    """Calcula delta unsigned de 32 bits imune ao wrap-around (~71,5 min em 1 MHz)."""
    return (int(end_val) - int(start_val)) & UINT32_MASK


def fetch_tasks_snapshot(host: str, timeout: float = 10.0) -> dict[str, Any]:
    url = host if host.startswith("http://") or host.startswith("https://") else f"http://{host}/api/tasks"
    if not url.rstrip("/").endswith("/api/tasks") and "://" in url and url.count("/") == 2:
        url = url.rstrip("/") + "/api/tasks"
    with urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def index_tasks(snapshot: dict[str, Any]) -> dict[tuple[str, int], dict[str, Any]]:
    """Indexa tasks por (name, task_number) para evitar colisao em nomes repetidos."""
    indexed: dict[tuple[str, int], dict[str, Any]] = {}
    for t in snapshot.get("tasks", []):
        key = (str(t.get("name", "")), int(t.get("task_number", 0)))
        indexed[key] = t
    return indexed


def compute_task_metrics(
    snap_end: dict[str, Any],
    snap_start: dict[str, Any] | None = None,
) -> dict[str, Any]:
    num_cores = int(snap_end.get("num_cores", 2) or 2)
    runtime_enabled = bool(snap_end.get("runtime_stats_enabled", False))
    heap_enabled = bool(snap_end.get("heap_task_tracking_enabled", False))

    if snap_start is not None:
        window_uptime_us = max(1, int(snap_end["uptime_us"]) - int(snap_start["uptime_us"]))
        total_rt_delta_us = u32_delta(
            snap_end.get("total_runtime_us", 0),
            snap_start.get("total_runtime_us", 0),
        )
        start_map = index_tasks(snap_start)
    else:
        window_uptime_us = max(1, int(snap_end.get("uptime_us", 1)))
        total_rt_delta_us = int(snap_end.get("total_runtime_us", 0))
        start_map = {}

    # Base temporal por 1 nucleo: preferimos window_uptime_us (esp_timer 64-bit),
    # com fallback para total_rt_delta_us quando apropriado.
    base_core_us = float(window_uptime_us) if window_uptime_us > 0 else float(max(1, total_rt_delta_us))

    rows: list[dict[str, Any]] = []
    for t_end in snap_end.get("tasks", []):
        key = (str(t_end.get("name", "")), int(t_end.get("task_number", 0)))
        t_start = start_map.get(key)

        rt_end = t_end.get("runtime_us")
        if runtime_enabled and rt_end is not None:
            if snap_start is not None and t_start is not None and t_start.get("runtime_us") is not None:
                delta_cpu_us = u32_delta(rt_end, t_start["runtime_us"])
            elif snap_start is not None:
                # Task criada durante a janela
                delta_cpu_us = int(rt_end)
            else:
                delta_cpu_us = int(rt_end)
            delta_cpu_ms = delta_cpu_us / 1000.0
            pct_one_core = (100.0 * delta_cpu_us) / base_core_us
            pct_chip = pct_one_core / float(num_cores)
        else:
            delta_cpu_us = None
            delta_cpu_ms = None
            pct_one_core = None
            pct_chip = None

        hw_bytes = t_end.get("stack_high_water_bytes")
        alloc_bytes = t_end.get("stack_allocated_bytes")
        peak_used = t_end.get("stack_peak_used_bytes")
        peak_pct = t_end.get("stack_peak_pct")
        stack_free_pct = (100.0 - float(peak_pct)) if peak_pct is not None else None
        stack_warning = (stack_free_pct is not None and stack_free_pct < 30.0)

        h_sram = t_end.get("heap_sram_bytes") if heap_enabled else None
        h_psram = t_end.get("heap_psram_bytes") if heap_enabled else None
        h_sram_delta = None
        h_psram_delta = None
        if heap_enabled and snap_start is not None and t_start is not None:
            if h_sram is not None and t_start.get("heap_sram_bytes") is not None:
                h_sram_delta = int(h_sram) - int(t_start["heap_sram_bytes"])
            if h_psram is not None and t_start.get("heap_psram_bytes") is not None:
                h_psram_delta = int(h_psram) - int(t_start["heap_psram_bytes"])

        rows.append(
            {
                "name": t_end.get("name", ""),
                "task_number": int(t_end.get("task_number", 0)),
                "core_id": int(t_end.get("core_id", -1)),
                "priority": int(t_end.get("priority", 0)),
                "state": str(t_end.get("state", "")),
                "cpu_delta_us": delta_cpu_us,
                "cpu_delta_ms": round(delta_cpu_ms, 3) if delta_cpu_ms is not None else None,
                "cpu_pct_one_core": round(pct_one_core, 2) if pct_one_core is not None else None,
                "cpu_pct_chip": round(pct_chip, 2) if pct_chip is not None else None,
                "stack_allocated_bytes": alloc_bytes,
                "stack_high_water_bytes": hw_bytes,
                "stack_peak_used_bytes": peak_used,
                "stack_peak_pct": round(float(peak_pct), 2) if peak_pct is not None else None,
                "stack_free_pct": round(stack_free_pct, 2) if stack_free_pct is not None else None,
                "stack_margin_alert": stack_warning,
                "heap_sram_bytes": h_sram,
                "heap_sram_delta_bytes": h_sram_delta,
                "heap_psram_bytes": h_psram,
                "heap_psram_delta_bytes": h_psram_delta,
            }
        )

    # Ordena por tempo de CPU decrescente (IDLE ao final opcionalmente mantendo clareza)
    rows.sort(key=lambda r: (r["name"].startswith("IDLE"), -(r["cpu_delta_us"] or 0), r["name"]))

    summary = {
        "mode": "window" if snap_start is not None else "snapshot",
        "window_duration_ms": round(window_uptime_us / 1000.0, 2),
        "num_cores": num_cores,
        "runtime_stats_enabled": runtime_enabled,
        "heap_task_tracking_enabled": heap_enabled,
        "sram_free_bytes": snap_end.get("sram_free_bytes"),
        "sram_min_free_bytes": snap_end.get("sram_min_free_bytes"),
        "psram_free_bytes": snap_end.get("psram_free_bytes"),
        "psram_min_free_bytes": snap_end.get("psram_min_free_bytes"),
        "heap_unassigned": snap_end.get("heap_unassigned"),
        "tasks": rows,
    }
    return summary


def fmt_opt_bytes(val: Any) -> str:
    if val is None:
        return "—"
    return f"{int(val):,} B".replace(",", ".")


def fmt_opt_ms(val: Any) -> str:
    if val is None:
        return "—"
    return f"{float(val):.2f} ms"


def fmt_opt_pct(val: Any) -> str:
    if val is None:
        return "—"
    return f"{float(val):.2f}%"


def render_markdown(summary: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("## Relatório de Perfilamento por Task (Suite T6 — ESP32-S3)")
    lines.append("")
    lines.append(
        f"- **Modo:** `{summary['mode']}` · **Janela:** `{summary['window_duration_ms']:.2f} ms` · "
        f"**Núcleos:** `{summary['num_cores']}`"
    )
    lines.append(
        f"- **RunTimeStats:** `{summary['runtime_stats_enabled']}` · "
        f"**Heap Task Tracking:** `{summary['heap_task_tracking_enabled']}`"
    )
    lines.append(
        f"- **SRAM Livre / Mínima:** `{fmt_opt_bytes(summary['sram_free_bytes'])}` / "
        f"`{fmt_opt_bytes(summary['sram_min_free_bytes'])}` · "
        f"**PSRAM Livre / Mínima:** `{fmt_opt_bytes(summary['psram_free_bytes'])}` / "
        f"`{fmt_opt_bytes(summary['psram_min_free_bytes'])}`"
    )
    lines.append("")
    lines.append(
        "| Task FreeRTOS | Núcleo | Prio | Stack Alocada | Stack Pico (`HW` livre) | "
        "CPU (`Δ ms`) | `% 1 Núcleo` | `% Chip` | Heap SRAM | Heap PSRAM |"
    )
    lines.append("| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |")

    for r in summary["tasks"]:
        core_str = "Any" if r["core_id"] < 0 else str(r["core_id"])
        if r["stack_peak_used_bytes"] is not None:
            alert = " ⚠️" if r["stack_margin_alert"] else ""
            stack_pico = (
                f"{fmt_opt_bytes(r['stack_peak_used_bytes'])} ({r['stack_peak_pct']:.1f}%) "
                f"/ HW {fmt_opt_bytes(r['stack_high_water_bytes'])}{alert}"
            )
        else:
            stack_pico = f"HW {fmt_opt_bytes(r['stack_high_water_bytes'])}"

        h_sram = fmt_opt_bytes(r["heap_sram_bytes"])
        if r["heap_sram_delta_bytes"] is not None and r["heap_sram_delta_bytes"] != 0:
            h_sram += f" ({r['heap_sram_delta_bytes']:+d})"
        h_psram = fmt_opt_bytes(r["heap_psram_bytes"])
        if r["heap_psram_delta_bytes"] is not None and r["heap_psram_delta_bytes"] != 0:
            h_psram += f" ({r['heap_psram_delta_bytes']:+d})"

        lines.append(
            f"| `{r['name']}` | `{core_str}` | `{r['priority']}` | "
            f"{fmt_opt_bytes(r['stack_allocated_bytes'])} | {stack_pico} | "
            f"{fmt_opt_ms(r['cpu_delta_ms'])} | {fmt_opt_pct(r['cpu_pct_one_core'])} | "
            f"{fmt_opt_pct(r['cpu_pct_chip'])} | {h_sram} | {h_psram} |"
        )

    un = summary.get("heap_unassigned")
    if un:
        lines.append("")
        lines.append(
            f"- **Heap não associado a tasks vivas (pré-scheduler/deletadas):** "
            f"SRAM `{fmt_opt_bytes(un.get('sram_bytes'))}` ({un.get('sram_blocks', 0)} blocos) · "
            f"PSRAM `{fmt_opt_bytes(un.get('psram_bytes'))}` ({un.get('psram_blocks', 0)} blocos)"
        )

    alerts = [r["name"] for r in summary["tasks"] if r["stack_margin_alert"]]
    if alerts:
        lines.append("")
        lines.append(f"> ⚠️ **Alerta de Stack (< 30% de folga):** {', '.join(f'`{a}`' for a in alerts)}")

    return "\n".join(lines) + "\n"


def save_outputs(prefix: Path, summary: dict[str, Any], md_text: str) -> None:
    prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = Path(f"{prefix}.json")
    csv_path = Path(f"{prefix}.csv")
    md_path = Path(f"{prefix}.md")

    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(md_text, encoding="utf-8")

    fieldnames = [
        "name",
        "task_number",
        "core_id",
        "priority",
        "state",
        "cpu_delta_us",
        "cpu_delta_ms",
        "cpu_pct_one_core",
        "cpu_pct_chip",
        "stack_allocated_bytes",
        "stack_high_water_bytes",
        "stack_peak_used_bytes",
        "stack_peak_pct",
        "stack_free_pct",
        "stack_margin_alert",
        "heap_sram_bytes",
        "heap_sram_delta_bytes",
        "heap_psram_bytes",
        "heap_psram_delta_bytes",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary["tasks"])

    print(f"[OK] Arquivos salvos:\n  - {md_path}\n  - {csv_path}\n  - {json_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Suite T6 — Perfilamento de CPU e Memoria por Task no ESP32-S3")
    parser.add_argument("--host", help="IP/host do ESP32-S3 (ex.: 192.168.4.1)")
    parser.add_argument("--mode", choices=["snapshot", "window"], default="window", help="Modo de coleta")
    parser.add_argument("--duration", type=float, default=10.0, help="Duracao da janela em segundos (sem --cmd)")
    parser.add_argument("--cmd", help="Comando de benchmark a executar entre T0 e T1")
    parser.add_argument("--timeout", type=float, default=10.0, help="Timeout HTTP em segundos")
    parser.add_argument("--from-json", nargs="+", metavar="JSON", help="1 ou 2 snapshots JSON offline (T0 [T1])")
    parser.add_argument("--out-prefix", help="Prefixo de saida para salvar .md, .csv e .json")
    args = parser.parse_args()

    snap_start: dict[str, Any] | None = None
    snap_end: dict[str, Any]

    if args.from_json:
        if len(args.from_json) == 1:
            snap_end = json.loads(Path(args.from_json[0]).read_text(encoding="utf-8"))
        elif len(args.from_json) == 2:
            snap_start = json.loads(Path(args.from_json[0]).read_text(encoding="utf-8"))
            snap_end = json.loads(Path(args.from_json[1]).read_text(encoding="utf-8"))
        else:
            parser.error("--from-json aceita 1 (snapshot) ou 2 (T0 T1) arquivos.")
    else:
        if not args.host:
            parser.error("Informe --host ou --from-json.")
        if args.mode == "snapshot":
            snap_end = fetch_tasks_snapshot(args.host, timeout=args.timeout)
        else:
            print(f"[T6] Capturando snapshot inicial T0 em http://{args.host}/api/tasks ...")
            snap_start = fetch_tasks_snapshot(args.host, timeout=args.timeout)
            if args.cmd:
                print(f"[T6] Executando carga: {args.cmd}")
                rc = subprocess.run(shlex.split(args.cmd)).returncode
                if rc != 0:
                    print(f"[AVISO] Comando de carga retornou codigo {rc}; capturando T1 mesmo assim.", file=sys.stderr)
            else:
                print(f"[T6] Aguardando janela de {args.duration:.1f}s ...")
                time.sleep(max(0.1, args.duration))
            print(f"[T6] Capturando snapshot final T1 em http://{args.host}/api/tasks ...")
            snap_end = fetch_tasks_snapshot(args.host, timeout=args.timeout)

    summary = compute_task_metrics(snap_end, snap_start)
    md_text = render_markdown(summary)
    print(md_text)

    if args.out_prefix:
        save_outputs(Path(args.out_prefix), summary, md_text)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
