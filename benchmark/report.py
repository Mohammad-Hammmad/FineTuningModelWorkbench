"""Aggregate run results into summary metrics and CSV outputs."""

import csv
import statistics
from pathlib import Path

from benchmark.orchestrator import RunResult


def _phase(samples, phase):
    return [s["ram_mb"] for s in samples if s["phase"] == phase]


def summarize(results: list[RunResult]) -> list[dict]:
    by_runtime: dict[str, list[RunResult]] = {}
    for r in results:
        by_runtime.setdefault(r.runtime, []).append(r)

    summary = []
    for runtime, runs in by_runtime.items():
        ok = [r for r in runs if r.status == "ok" and r.samples]
        if not ok:
            summary.append({"runtime": runtime, "n_ok_runs": 0,
                            "load_peak": None, "gen_peak": None,
                            "steady_ram": None, "peak_ram": None})
            continue
        load_peaks, gen_peaks, steadies, peaks = [], [], [], []
        for r in ok:
            load = _phase(r.samples, "load")
            gen = _phase(r.samples, "generate")
            allr = [s["ram_mb"] for s in r.samples]
            if load:
                load_peaks.append(max(load))
            if gen:
                gen_peaks.append(max(gen))
                steadies.append(statistics.median(gen))
            peaks.append(max(allr))
        summary.append({
            "runtime": runtime,
            "n_ok_runs": len(ok),
            "load_peak": statistics.median(load_peaks) if load_peaks else None,
            "gen_peak": statistics.median(gen_peaks) if gen_peaks else None,
            "steady_ram": statistics.median(steadies) if steadies else None,
            "peak_ram": statistics.median(peaks) if peaks else None,
        })
    return summary


def write_timeline_csv(results: list[RunResult], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["runtime", "run_idx", "t_ms", "ram_mb", "phase"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in results:
            for row in r.rows():
                w.writerow({k: row[k] for k in fields})


def write_summary_csv(summary: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["runtime", "n_ok_runs", "load_peak", "gen_peak",
              "steady_ram", "peak_ram"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in summary:
            w.writerow(row)
