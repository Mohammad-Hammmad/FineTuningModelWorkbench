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


def make_chart(results: list[RunResult], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    seen = set()
    for r in results:
        if r.runtime in seen or not r.samples:
            continue
        seen.add(r.runtime)                       # one representative run/runtime
        xs = [s["t_ms"] for s in r.samples]
        ys = [s["ram_mb"] for s in r.samples]
        ax.plot(xs, ys, label=r.runtime)
    ax.set_xlabel("time (ms)")
    ax.set_ylabel("RAM (MB)")
    ax.set_title("Gemma 4 E4B — RAM over time (CPU, text gen)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def print_table(summary: list[dict]) -> str:
    lines = [
        f"{'runtime':<12} {'load_peak':>10} {'gen_peak':>10} "
        f"{'steady_ram':>11} {'peak_ram':>10}"
    ]
    for row in summary:
        lines.append(
            f"{row['runtime']:<12} {row['load_peak']!s:>10} "
            f"{row['gen_peak']!s:>10} {row['steady_ram']!s:>11} "
            f"{row['peak_ram']!s:>10}"
        )
    rated = [r for r in summary if r.get("steady_ram") is not None]
    if len(rated) >= 2:
        leaner = min(rated, key=lambda r: r["steady_ram"])
        other = max(rated, key=lambda r: r["steady_ram"])
        delta = other["steady_ram"] - leaner["steady_ram"]
        lines.append(
            f"Verdict: {leaner['runtime']} uses {delta:.0f} MB less steady "
            f"RAM -> better fit for a constrained phone RAM budget."
        )
    else:
        lines.append("Verdict: insufficient successful runs to compare.")
    text = "\n".join(lines)
    print(text)
    return text
