import sys
from pathlib import Path
from benchmark.orchestrator import run_benchmark, RunResult
from benchmark.report import summarize, write_timeline_csv, write_summary_csv
from benchmark.runners import Runner
from benchmark.paths import Paths
from benchmark.workload import Workload


class DummyRunner(Runner):
    """Runs a tiny python one-liner that logs to stderr then prints to stdout."""
    name = "dummy"

    def build_command(self, paths, workload):
        return [sys.executable, "-c",
                "import sys,time;"
                "print('loading', file=sys.stderr);"
                "time.sleep(0.05);"
                "print('generated text')"]


def test_full_pipeline_with_dummy_runtime(tmp_path: Path):
    paths = Paths(root=tmp_path)
    results = run_benchmark(DummyRunner(), paths, Workload(n_runs=2))
    assert len(results) == 2
    assert all(isinstance(r, RunResult) for r in results)
    assert all(r.status == "ok" for r in results)

    write_timeline_csv(results, paths.results / "ram_timeline.csv")
    summary = summarize(results)
    assert all(len(r.samples) > 0 for r in results)
    assert summary[0]["n_ok_runs"] == 2
    write_summary_csv(summary, paths.results / "summary.csv")
    assert (paths.results / "ram_timeline.csv").exists()
    assert (paths.results / "summary.csv").exists()
