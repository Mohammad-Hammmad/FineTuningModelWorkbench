import csv
from pathlib import Path
from benchmark.orchestrator import RunResult
from benchmark.report import summarize, write_timeline_csv, write_summary_csv


def _result(runtime, run_idx, gen_rams):
    samples = [{"t_ms": 0.0, "ram_mb": 800.0, "phase": "load"},
               {"t_ms": 5.0, "ram_mb": 1500.0, "phase": "load"}]
    for j, r in enumerate(gen_rams):
        samples.append({"t_ms": 10.0 + j, "ram_mb": r, "phase": "generate"})
    return RunResult(runtime=runtime, run_idx=run_idx, status="ok",
                     phase_detected=True, samples=samples)


def test_summarize_computes_median_metrics():
    results = [
        _result("llama.cpp", 0, [3000, 3200, 3100]),
        _result("llama.cpp", 1, [3100, 3300, 3200]),
        _result("llama.cpp", 2, [2900, 3000, 3050]),
    ]
    summary = summarize(results)
    row = next(r for r in summary if r["runtime"] == "llama.cpp")
    assert row["load_peak"] == 1500.0          # max load across median run
    assert row["gen_peak"] == 3200.0           # median of per-run gen maxima (3200,3300,3050)->3200
    assert 2900.0 <= row["steady_ram"] <= 3300.0
    assert row["peak_ram"] >= row["gen_peak"]
    assert row["n_ok_runs"] == 3


def test_summarize_excludes_failed_runs():
    ok = _result("litert-lm", 0, [2000, 2100])
    bad = RunResult(runtime="litert-lm", run_idx=1, status="failed",
                    phase_detected=False, samples=[], error="boom")
    summary = summarize([ok, bad])
    row = next(r for r in summary if r["runtime"] == "litert-lm")
    assert row["n_ok_runs"] == 1


def test_write_timeline_and_summary_csv(tmp_path: Path):
    results = [_result("llama.cpp", 0, [3000, 3100])]
    tl = tmp_path / "timeline.csv"
    su = tmp_path / "summary.csv"
    write_timeline_csv(results, tl)
    write_summary_csv(summarize(results), su)
    with open(tl) as f:
        rows = list(csv.DictReader(f))
    assert {"runtime", "run_idx", "t_ms", "ram_mb", "phase"} <= set(rows[0])
    with open(su) as f:
        srows = list(csv.DictReader(f))
    assert srows[0]["runtime"] == "llama.cpp"


def test_summarize_all_failed_runtime():
    bad = RunResult(runtime="mlx", run_idx=0, status="failed",
                     phase_detected=False, samples=[], error="oom")
    row = next(r for r in summarize([bad]) if r["runtime"] == "mlx")
    assert row["n_ok_runs"] == 0
    assert row["load_peak"] is None
    assert row["peak_ram"] is None
