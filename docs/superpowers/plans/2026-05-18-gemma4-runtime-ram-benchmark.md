# Gemma 4 E4B Runtime RAM Benchmark Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a local, reproducible rig that measures and compares system RAM used by Gemma 4 E4B running under llama.cpp vs LiteRT-LM (CPU-only, text generation), and reports a mobile-feasibility verdict.

**Architecture:** A Python package (`benchmark/`) launches each runtime as a subprocess on one fixed prompt; a background thread samples process-tree RAM every 100 ms via `psutil`. The load→generate boundary is detected by **first byte on stdout** (both runtimes log to stderr, emit generated text on stdout). Results are aggregated (median of 3 runs) into CSVs + a chart, driven from `run_benchmark.ipynb`.

**Tech Stack:** Python 3.12 (`.venv`), `psutil`, `pandas`, `matplotlib`, `pytest`; `hf` CLI for model download; prebuilt `llama-cli.exe` (CPU) and `litert-lm` CLI (via `uv`).

**Spec refinement vs design doc:** §5 of the spec proposed per-runtime regex phase markers. This plan instead uses stdout/stderr separation for the boundary (more robust). If the boundary is never observed, the run is still recorded as `ok` with `phase_detected=False` and whole-run peak/steady computed (more robust than failing the run); `failed` is reserved for non-zero exit / crash.

---

## File Structure

| File | Responsibility |
|---|---|
| `benchmark/__init__.py` | Package marker |
| `benchmark/workload.py` | The single fixed prompt + generation/run settings (constants + `Workload` dataclass) |
| `benchmark/sampler.py` | `RamSampler`: background-thread RAM sampling with a pluggable reader; `make_psutil_reader` |
| `benchmark/runners.py` | `Runner` interface + `LlamaCppRunner`, `LiteRtLmRunner`: build command line, declare paths |
| `benchmark/orchestrator.py` | `run_once` / `run_benchmark`: spawn, attach sampler, flip phase on first stdout, collect `RunResult` |
| `benchmark/report.py` | `summarize`, `write_timeline_csv`, `write_summary_csv`, `make_chart`, `print_table` |
| `benchmark/paths.py` | `Paths` dataclass: resolved locations of binaries/models/results |
| `scripts/setup_runtimes.py` | One-time: download models + llama.cpp binary, install `litert-lm`, verify |
| `tests/test_workload.py` | Workload invariants |
| `tests/test_sampler.py` | Sampler capture/phase/threading |
| `tests/test_runners.py` | Command construction |
| `tests/test_orchestrator.py` | Run lifecycle with fake process + fake sampler |
| `tests/test_report.py` | Aggregation math + file outputs |
| `run_benchmark.ipynb` | User-facing: setup cell → run cell → report cell |

---

## Task 0: Project Bootstrap

**Files:**
- Create: `.gitignore` (append), `benchmark/__init__.py`, `tests/__init__.py`, `pytest.ini`

- [ ] **Step 1: Initialize git (skip if you do not want version history)**

```powershell
git init
```

- [ ] **Step 2: Install tooling into the existing venv**

Run:
```powershell
& "C:\Users\muham\Nourax CodeBase\FineTuningModelWorkbench\.venv\Scripts\python.exe" -m pip install psutil matplotlib pytest --quiet
```
Expected: exits 0 (pandas already installed).

- [ ] **Step 3: Create package + test markers**

`benchmark/__init__.py`:
```python
"""Gemma 4 E4B runtime RAM benchmark package."""
```

`tests/__init__.py`:
```python
```

`pytest.ini`:
```ini
[pytest]
testpaths = tests
addopts = -q
```

- [ ] **Step 4: Append to `.gitignore`**

```
results/
models/
.pytest_cache/
```

- [ ] **Step 5: Verify pytest collects nothing yet**

Run:
```powershell
& "C:\Users\muham\Nourax CodeBase\FineTuningModelWorkbench\.venv\Scripts\python.exe" -m pytest
```
Expected: "no tests ran" (exit 5) — confirms pytest is installed and configured.

- [ ] **Step 6: Commit**

```powershell
git add .gitignore benchmark/__init__.py tests/__init__.py pytest.ini
git commit -m "chore: bootstrap benchmark package and test tooling"
```

---

## Task 1: Workload Definition

**Files:**
- Create: `benchmark/workload.py`
- Test: `tests/test_workload.py`

- [ ] **Step 1: Write the failing test**

`tests/test_workload.py`:
```python
from benchmark.workload import Workload, DEFAULT_WORKLOAD


def test_default_workload_is_fixed_and_deterministic():
    w = DEFAULT_WORKLOAD
    assert isinstance(w, Workload)
    assert w.max_new_tokens == 256
    assert w.n_threads == 4
    assert w.n_runs == 3
    assert w.temperature == 0.0
    # Prompt must be a non-trivial fixed string (byte-identical every run)
    assert isinstance(w.prompt, str)
    assert len(w.prompt) > 300
    assert Workload().prompt == w.prompt  # construction is deterministic


def test_workload_is_frozen():
    import dataclasses
    import pytest
    w = Workload()
    with pytest.raises(dataclasses.FrozenInstanceError):
        w.max_new_tokens = 1  # type: ignore[misc]
```

- [ ] **Step 2: Run test to verify it fails**

Run:
```powershell
& ".venv\Scripts\python.exe" -m pytest tests/test_workload.py -v
```
Expected: FAIL — `ModuleNotFoundError: No module named 'benchmark.workload'`.

- [ ] **Step 3: Write minimal implementation**

`benchmark/workload.py`:
```python
from dataclasses import dataclass

PROMPT = (
    "You are a concise technical assistant. Explain, in clear plain English "
    "and in about eight sentences, what RAM (system memory) is, why a large "
    "language model running on a phone is limited by it, and what a developer "
    "can do to reduce a model's memory footprint. Cover quantization, model "
    "size, and the difference between memory used while loading the model and "
    "memory used while generating text. Do not use bullet points; write a "
    "single flowing paragraph suitable for a beginner who has never studied "
    "computer architecture."
)


@dataclass(frozen=True)
class Workload:
    prompt: str = PROMPT
    max_new_tokens: int = 256
    n_threads: int = 4
    n_runs: int = 3
    temperature: float = 0.0


DEFAULT_WORKLOAD = Workload()
```

- [ ] **Step 4: Run test to verify it passes**

Run:
```powershell
& ".venv\Scripts\python.exe" -m pytest tests/test_workload.py -v
```
Expected: PASS (2 passed).

- [ ] **Step 5: Commit**

```powershell
git add benchmark/workload.py tests/test_workload.py
git commit -m "feat: fixed deterministic benchmark workload"
```

---

## Task 2: RAM Sampler

**Files:**
- Create: `benchmark/sampler.py`
- Test: `tests/test_sampler.py`

- [ ] **Step 1: Write the failing test**

`tests/test_sampler.py`:
```python
import time
from benchmark.sampler import RamSampler


def test_capture_once_records_phase_and_ram():
    readings = iter([100.0, 200.0])
    s = RamSampler(read_ram=lambda: next(readings), interval=0.01)
    s.capture_once()
    s.set_phase("generate")
    s.capture_once()
    samples = s.samples
    assert len(samples) == 2
    assert samples[0]["ram_mb"] == 100.0
    assert samples[0]["phase"] == "load"      # default phase
    assert samples[1]["ram_mb"] == 200.0
    assert samples[1]["phase"] == "generate"
    assert samples[1]["t_ms"] >= samples[0]["t_ms"]


def test_start_stop_collects_multiple_samples():
    counter = {"n": 0}

    def reader():
        counter["n"] += 1
        return float(counter["n"])

    s = RamSampler(read_ram=reader, interval=0.005)
    s.start()
    time.sleep(0.1)
    s.stop()
    assert len(s.samples) >= 3          # thread actually sampled repeatedly
    assert s.samples[-1]["ram_mb"] > s.samples[0]["ram_mb"]


def test_stop_is_idempotent():
    s = RamSampler(read_ram=lambda: 1.0, interval=0.01)
    s.start()
    s.stop()
    s.stop()  # must not raise
```

- [ ] **Step 2: Run test to verify it fails**

Run:
```powershell
& ".venv\Scripts\python.exe" -m pytest tests/test_sampler.py -v
```
Expected: FAIL — `ModuleNotFoundError: No module named 'benchmark.sampler'`.

- [ ] **Step 3: Write minimal implementation**

`benchmark/sampler.py`:
```python
import threading
import time
from typing import Callable


def make_psutil_reader(pid: int) -> Callable[[], float]:
    """Return a callable giving RSS (MB) of the process tree rooted at pid."""
    import psutil

    proc = psutil.Process(pid)

    def read() -> float:
        total = 0
        try:
            targets = [proc] + proc.children(recursive=True)
        except psutil.NoSuchProcess:
            return 0.0
        for p in targets:
            try:
                total += p.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return total / (1024 * 1024)

    return read


class RamSampler:
    def __init__(self, read_ram: Callable[[], float], interval: float = 0.1,
                 clock: Callable[[], float] = time.monotonic):
        self._read = read_ram
        self._interval = interval
        self._clock = clock
        self._phase = "load"
        self._samples: list[dict] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._t0 = self._clock()

    def set_phase(self, phase: str) -> None:
        self._phase = phase

    def capture_once(self) -> None:
        self._samples.append({
            "t_ms": (self._clock() - self._t0) * 1000.0,
            "ram_mb": self._read(),
            "phase": self._phase,
        })

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.capture_once()
            self._stop.wait(self._interval)

    def start(self) -> None:
        self._t0 = self._clock()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None

    @property
    def samples(self) -> list[dict]:
        return list(self._samples)
```

- [ ] **Step 4: Run test to verify it passes**

Run:
```powershell
& ".venv\Scripts\python.exe" -m pytest tests/test_sampler.py -v
```
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```powershell
git add benchmark/sampler.py tests/test_sampler.py
git commit -m "feat: threaded RAM sampler with pluggable reader"
```

---

## Task 3: Paths + Runners

**Files:**
- Create: `benchmark/paths.py`, `benchmark/runners.py`
- Test: `tests/test_runners.py`

- [ ] **Step 1: Write the failing test**

`tests/test_runners.py`:
```python
from pathlib import Path
from benchmark.paths import Paths
from benchmark.runners import LlamaCppRunner, LiteRtLmRunner
from benchmark.workload import Workload


def _paths(tmp_path: Path) -> Paths:
    return Paths(root=tmp_path)


def test_llamacpp_command_uses_cpu_and_fixed_workload(tmp_path):
    r = LlamaCppRunner()
    w = Workload(prompt="hello", max_new_tokens=256, n_threads=4)
    cmd = r.build_command(_paths(tmp_path), w)
    assert cmd[0].endswith("llama-cli.exe")
    assert "--n-predict" in cmd and "256" in cmd
    assert "--threads" in cmd and "4" in cmd
    assert "-ngl" in cmd and "0" in cmd            # 0 GPU layers => CPU-only
    assert "--prompt" in cmd and "hello" in cmd
    assert r.name == "llama.cpp"


def test_litertlm_command_uses_cpu_backend(tmp_path):
    r = LiteRtLmRunner()
    w = Workload(prompt="hi", max_new_tokens=256)
    cmd = r.build_command(_paths(tmp_path), w)
    assert "litert-lm" in cmd[0]
    assert "--backend=cpu" in cmd
    assert any("--max_decode_steps=256" == c for c in cmd)
    assert "hi" in " ".join(cmd)
    assert r.name == "litert-lm"
```

- [ ] **Step 2: Run test to verify it fails**

Run:
```powershell
& ".venv\Scripts\python.exe" -m pytest tests/test_runners.py -v
```
Expected: FAIL — `ModuleNotFoundError: No module named 'benchmark.paths'`.

- [ ] **Step 3: Write minimal implementation**

`benchmark/paths.py`:
```python
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Paths:
    root: Path

    @property
    def models(self) -> Path:
        return self.root / "models"

    @property
    def results(self) -> Path:
        return self.root / "results"

    @property
    def llamacpp_bin(self) -> Path:
        return self.models / "llamacpp" / "bin" / "llama-cli.exe"

    @property
    def gguf_model(self) -> Path:
        return self.models / "llamacpp" / "gemma-4-E4B-it-Q4_K_M.gguf"

    @property
    def litertlm_model(self) -> Path:
        return self.models / "litertlm" / "gemma-4-E4B-it.litertlm"
```

`benchmark/runners.py`:
```python
from abc import ABC, abstractmethod
from benchmark.paths import Paths
from benchmark.workload import Workload


class Runner(ABC):
    name: str

    @abstractmethod
    def build_command(self, paths: Paths, workload: Workload) -> list[str]:
        ...


class LlamaCppRunner(Runner):
    name = "llama.cpp"

    def build_command(self, paths: Paths, workload: Workload) -> list[str]:
        return [
            str(paths.llamacpp_bin),
            "-m", str(paths.gguf_model),
            "--prompt", workload.prompt,
            "--n-predict", str(workload.max_new_tokens),
            "--threads", str(workload.n_threads),
            "-ngl", "0",                       # force CPU (0 GPU layers)
            "--temp", str(workload.temperature),
            "--no-display-prompt",             # generated text only on stdout
            "--simple-io",
        ]


class LiteRtLmRunner(Runner):
    name = "litert-lm"

    def build_command(self, paths: Paths, workload: Workload) -> list[str]:
        return [
            "litert-lm",
            "run",
            str(paths.litertlm_model),
            "--backend=cpu",
            f"--max_decode_steps={workload.max_new_tokens}",
            f"--num_threads={workload.n_threads}",
            "--prompt", workload.prompt,
        ]
```

- [ ] **Step 4: Run test to verify it passes**

Run:
```powershell
& ".venv\Scripts\python.exe" -m pytest tests/test_runners.py -v
```
Expected: PASS (2 passed).

- [ ] **Step 5: Commit**

```powershell
git add benchmark/paths.py benchmark/runners.py tests/test_runners.py
git commit -m "feat: runtime command builders (CPU-only, fixed workload)"
```

---

## Task 4: Orchestrator — Single Run

**Files:**
- Create: `benchmark/orchestrator.py`
- Test: `tests/test_orchestrator.py`

- [ ] **Step 1: Write the failing test**

`tests/test_orchestrator.py`:
```python
from pathlib import Path
from benchmark.orchestrator import run_once, RunResult
from benchmark.paths import Paths
from benchmark.runners import LlamaCppRunner
from benchmark.workload import Workload


class FakeProc:
    """Minimal stand-in for subprocess.Popen."""
    def __init__(self, stdout_lines, returncode=0):
        self.pid = 4321
        self._stdout = iter(stdout_lines)
        self.stdout = self._stdout
        self.stderr = iter(["loading model...\n", "done init\n"])
        self.returncode = returncode
        self._waited = False

    def wait(self, timeout=None):
        self._waited = True
        return self.returncode

    def poll(self):
        return self.returncode if self._waited else None

    def kill(self):
        self._waited = True


class FakeSampler:
    def __init__(self):
        self.phase = "load"
        self.started = False
        self.stopped = False
        self._samples = [
            {"t_ms": 0.0, "ram_mb": 1000.0, "phase": "load"},
        ]
    def start(self): self.started = True
    def stop(self): self.stopped = True
    def set_phase(self, p):
        self.phase = p
        self._samples.append({"t_ms": 10.0, "ram_mb": 4000.0, "phase": p})
    @property
    def samples(self): return list(self._samples)


def test_run_once_flips_phase_on_first_stdout_and_succeeds(tmp_path):
    fake = FakeProc(stdout_lines=["The answer is...\n", "more text\n"])
    sampler = FakeSampler()

    result = run_once(
        LlamaCppRunner(), Paths(root=tmp_path), Workload(prompt="x"),
        run_idx=0,
        popen=lambda *a, **k: fake,
        make_sampler=lambda pid: sampler,
    )

    assert isinstance(result, RunResult)
    assert result.status == "ok"
    assert result.phase_detected is True
    assert sampler.started and sampler.stopped
    assert sampler.phase == "generate"
    assert any(s["phase"] == "generate" for s in result.samples)


def test_run_once_marks_failed_on_nonzero_exit(tmp_path):
    fake = FakeProc(stdout_lines=[], returncode=1)
    result = run_once(
        LlamaCppRunner(), Paths(root=tmp_path), Workload(prompt="x"),
        run_idx=0,
        popen=lambda *a, **k: fake,
        make_sampler=lambda pid: FakeSampler(),
    )
    assert result.status == "failed"
    assert result.phase_detected is False
```

- [ ] **Step 2: Run test to verify it fails**

Run:
```powershell
& ".venv\Scripts\python.exe" -m pytest tests/test_orchestrator.py -v
```
Expected: FAIL — `ModuleNotFoundError: No module named 'benchmark.orchestrator'`.

- [ ] **Step 3: Write minimal implementation**

`benchmark/orchestrator.py`:
```python
import subprocess
import threading
from dataclasses import dataclass, field

from benchmark.paths import Paths
from benchmark.runners import Runner
from benchmark.sampler import RamSampler, make_psutil_reader
from benchmark.workload import Workload


@dataclass
class RunResult:
    runtime: str
    run_idx: int
    status: str                  # "ok" | "failed"
    phase_detected: bool
    samples: list[dict] = field(default_factory=list)
    error: str | None = None

    def rows(self) -> list[dict]:
        return [
            {"runtime": self.runtime, "run_idx": self.run_idx, **s}
            for s in self.samples
        ]


def _default_make_sampler(pid: int) -> RamSampler:
    return RamSampler(read_ram=make_psutil_reader(pid), interval=0.1)


def run_once(runner: Runner, paths: Paths, workload: Workload, run_idx: int,
             *, popen=subprocess.Popen, make_sampler=_default_make_sampler) -> RunResult:
    cmd = runner.build_command(paths, workload)
    proc = popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                 bufsize=1)
    sampler = make_sampler(proc.pid)
    sampler.start()

    phase_detected = False
    stderr_tail: list[str] = []

    def drain_stderr():
        try:
            for line in proc.stderr:        # logs only; not generated text
                stderr_tail.append(line)
                if len(stderr_tail) > 50:
                    stderr_tail.pop(0)
        except Exception:
            pass

    err_thread = threading.Thread(target=drain_stderr, daemon=True)
    err_thread.start()

    try:
        for line in proc.stdout:            # first stdout line == generation start
            if not phase_detected and line.strip():
                sampler.set_phase("generate")
                phase_detected = True
    finally:
        returncode = proc.wait()
        sampler.stop()
        err_thread.join(timeout=2)

    status = "ok" if returncode == 0 else "failed"
    error = None if status == "ok" else "".join(stderr_tail)[-2000:]
    return RunResult(
        runtime=runner.name, run_idx=run_idx, status=status,
        phase_detected=phase_detected if status == "ok" else False,
        samples=sampler.samples, error=error,
    )
```

- [ ] **Step 4: Run test to verify it passes**

Run:
```powershell
& ".venv\Scripts\python.exe" -m pytest tests/test_orchestrator.py -v
```
Expected: PASS (2 passed).

- [ ] **Step 5: Commit**

```powershell
git add benchmark/orchestrator.py tests/test_orchestrator.py
git commit -m "feat: single-run orchestrator with stdout phase detection"
```

---

## Task 5: Orchestrator — Multi-Run Driver

**Files:**
- Modify: `benchmark/orchestrator.py` (add `run_benchmark`)
- Test: `tests/test_orchestrator.py` (add cases)

- [ ] **Step 1: Add the failing test**

Append to `tests/test_orchestrator.py`:
```python
def test_run_benchmark_does_n_runs_per_runtime(tmp_path):
    from benchmark.orchestrator import run_benchmark

    calls = {"n": 0}

    def fake_run_once(runner, paths, workload, run_idx, **kw):
        calls["n"] += 1
        return RunResult(runtime=runner.name, run_idx=run_idx,
                         status="ok", phase_detected=True,
                         samples=[{"t_ms": 0.0, "ram_mb": 1.0, "phase": "load"}])

    results = run_benchmark(
        LlamaCppRunner(), Paths(root=tmp_path), Workload(n_runs=3),
        run_once_fn=fake_run_once,
    )
    assert calls["n"] == 3
    assert [r.run_idx for r in results] == [0, 1, 2]
    assert all(r.runtime == "llama.cpp" for r in results)
```

- [ ] **Step 2: Run test to verify it fails**

Run:
```powershell
& ".venv\Scripts\python.exe" -m pytest tests/test_orchestrator.py::test_run_benchmark_does_n_runs_per_runtime -v
```
Expected: FAIL — `ImportError: cannot import name 'run_benchmark'`.

- [ ] **Step 3: Add minimal implementation**

Append to `benchmark/orchestrator.py`:
```python
def run_benchmark(runner: Runner, paths: Paths, workload: Workload,
                  *, run_once_fn=run_once) -> list[RunResult]:
    results: list[RunResult] = []
    for i in range(workload.n_runs):
        results.append(run_once_fn(runner, paths, workload, i))
    return results
```

- [ ] **Step 4: Run test to verify it passes**

Run:
```powershell
& ".venv\Scripts\python.exe" -m pytest tests/test_orchestrator.py -v
```
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```powershell
git add benchmark/orchestrator.py tests/test_orchestrator.py
git commit -m "feat: multi-run benchmark driver"
```

---

## Task 6: Report — Aggregation + CSVs

**Files:**
- Create: `benchmark/report.py`
- Test: `tests/test_report.py`

- [ ] **Step 1: Write the failing test**

`tests/test_report.py`:
```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run:
```powershell
& ".venv\Scripts\python.exe" -m pytest tests/test_report.py -v
```
Expected: FAIL — `ModuleNotFoundError: No module named 'benchmark.report'`.

- [ ] **Step 3: Write minimal implementation**

`benchmark/report.py`:
```python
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
```

- [ ] **Step 4: Run test to verify it passes**

Run:
```powershell
& ".venv\Scripts\python.exe" -m pytest tests/test_report.py -v
```
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```powershell
git add benchmark/report.py tests/test_report.py
git commit -m "feat: result aggregation and CSV output"
```

---

## Task 7: Report — Chart + Table

**Files:**
- Modify: `benchmark/report.py` (add `make_chart`, `print_table`)
- Test: `tests/test_report.py` (add a case)

- [ ] **Step 1: Add the failing test**

Append to `tests/test_report.py`:
```python
def test_make_chart_writes_png(tmp_path: Path):
    from benchmark.report import make_chart
    results = [_result("llama.cpp", 0, [3000, 3100]),
               _result("litert-lm", 0, [2000, 2100])]
    out = tmp_path / "chart.png"
    make_chart(results, out)
    assert out.exists() and out.stat().st_size > 0


def test_print_table_returns_verdict_string():
    from benchmark.report import print_table
    summary = [
        {"runtime": "llama.cpp", "n_ok_runs": 3, "load_peak": 1500.0,
         "gen_peak": 3200.0, "steady_ram": 3100.0, "peak_ram": 3300.0},
        {"runtime": "litert-lm", "n_ok_runs": 3, "load_peak": 1200.0,
         "gen_peak": 2200.0, "steady_ram": 2050.0, "peak_ram": 2300.0},
    ]
    text = print_table(summary)
    assert "litert-lm" in text
    assert "steady_ram" in text
    assert "Verdict" in text
```

- [ ] **Step 2: Run test to verify it fails**

Run:
```powershell
& ".venv\Scripts\python.exe" -m pytest tests/test_report.py -k "chart or verdict" -v
```
Expected: FAIL — `ImportError: cannot import name 'make_chart'`.

- [ ] **Step 3: Add minimal implementation**

Append to `benchmark/report.py`:
```python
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
```

- [ ] **Step 4: Run test to verify it passes**

Run:
```powershell
& ".venv\Scripts\python.exe" -m pytest tests/test_report.py -v
```
Expected: PASS (5 passed).

- [ ] **Step 5: Commit**

```powershell
git add benchmark/report.py tests/test_report.py
git commit -m "feat: RAM chart and comparison table with verdict"
```

---

## Task 8: Runtime & Model Setup Script

**Files:**
- Create: `scripts/setup_runtimes.py`

This script performs network/IO setup and is **not** unit-tested; it is idempotent and verifies artifacts. The exact llama.cpp release asset name changes over time — Step 1 documents how to find the current one.

- [ ] **Step 1: Determine the current llama.cpp Windows CPU asset**

Open <https://github.com/ggml-org/llama.cpp/releases/latest> and copy the asset URL matching `llama-b*-bin-win-cpu-x64.zip`. You will paste it into the script's `LLAMACPP_ZIP_URL` constant in Step 2.

- [ ] **Step 2: Write the setup script**

`scripts/setup_runtimes.py`:
```python
"""One-time, idempotent setup: models + llama.cpp binary + litert-lm CLI."""
import io
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"

# Paste the current asset URL found in Task 8 Step 1:
LLAMACPP_ZIP_URL = "PASTE_LLAMACPP_WIN_CPU_X64_ZIP_URL_HERE"

GGUF_REPO = "unsloth/gemma-4-E4B-it-GGUF"
GGUF_FILE = "gemma-4-E4B-it-Q4_K_M.gguf"
LITERTLM_REPO = "litert-community/gemma-4-E4B-it-litert-lm"


def run(cmd: list[str]) -> None:
    print("›", " ".join(cmd))
    subprocess.run(cmd, check=True)


def download_gguf() -> None:
    dest = MODELS / "llamacpp"
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / GGUF_FILE).exists():
        print(f"✓ {GGUF_FILE} already present")
        return
    run([sys.executable, "-m", "huggingface_hub.commands.huggingface_cli",
         "download", GGUF_REPO, GGUF_FILE, "--local-dir", str(dest)])


def download_litertlm() -> None:
    dest = MODELS / "litertlm"
    dest.mkdir(parents=True, exist_ok=True)
    existing = list(dest.glob("*.litertlm"))
    if existing:
        print(f"✓ litertlm model already present: {existing[0].name}")
        return
    run([sys.executable, "-m", "huggingface_hub.commands.huggingface_cli",
         "download", LITERTLM_REPO, "--local-dir", str(dest),
         "--include", "*.litertlm"])


def download_llamacpp_binary() -> None:
    bin_dir = MODELS / "llamacpp" / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    if (bin_dir / "llama-cli.exe").exists():
        print("✓ llama-cli.exe already present")
        return
    if "PASTE_" in LLAMACPP_ZIP_URL:
        raise SystemExit("Set LLAMACPP_ZIP_URL (see Task 8 Step 1).")
    print("Downloading llama.cpp Windows CPU build...")
    data = urllib.request.urlopen(LLAMACPP_ZIP_URL).read()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        z.extractall(bin_dir)
    if not (bin_dir / "llama-cli.exe").exists():
        # some zips nest binaries in a subfolder; flatten
        for p in bin_dir.rglob("llama-cli.exe"):
            p.replace(bin_dir / "llama-cli.exe")


def install_litertlm_cli() -> None:
    try:
        subprocess.run(["litert-lm", "--help"], check=True,
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print("✓ litert-lm CLI already installed")
        return
    except (FileNotFoundError, subprocess.CalledProcessError):
        pass
    try:
        run(["uv", "tool", "install", "litert-lm"])
    except FileNotFoundError:
        run([sys.executable, "-m", "pip", "install", "uv"])
        run([sys.executable, "-m", "uv", "tool", "install", "litert-lm"])


def verify() -> None:
    from benchmark.paths import Paths
    p = Paths(root=ROOT)
    checks = {
        "GGUF model": p.gguf_model.exists(),
        "llama-cli.exe": p.llamacpp_bin.exists(),
        "litertlm model": any((MODELS / "litertlm").glob("*.litertlm")),
    }
    for name, ok in checks.items():
        print(f"{'✓' if ok else '✗'} {name}")
    if not all(checks.values()):
        raise SystemExit("Setup incomplete — fix the ✗ items above.")
    print("\nAll runtime artifacts present. Ready to benchmark.")


if __name__ == "__main__":
    download_gguf()
    download_litertlm()
    download_llamacpp_binary()
    install_litertlm_cli()
    verify()
```

- [ ] **Step 3: Smoke-run the script**

Run:
```powershell
& ".venv\Scripts\python.exe" scripts\setup_runtimes.py
```
Expected: downloads occur once, then a ✓ checklist ending in "Ready to benchmark." (Large download — may take many minutes. Re-running is instant due to idempotence.)

- [ ] **Step 4: Commit**

```powershell
git add scripts/setup_runtimes.py
git commit -m "feat: idempotent runtime and model setup script"
```

---

## Task 9: Notebook Assembly + Dummy End-to-End Smoke

**Files:**
- Create: `run_benchmark.ipynb`, `tests/test_smoke_e2e.py`

- [ ] **Step 1: Write a dummy-runtime end-to-end test**

`tests/test_smoke_e2e.py`:
```python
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
    write_summary_csv(summary, paths.results / "summary.csv")
    assert (paths.results / "ram_timeline.csv").exists()
    assert (paths.results / "summary.csv").exists()
```

- [ ] **Step 2: Run test to verify it fails then passes**

Run:
```powershell
& ".venv\Scripts\python.exe" -m pytest tests/test_smoke_e2e.py -v
```
Expected: PASS (1 passed). (No new code needed — this verifies the real subprocess + sampler + report path end-to-end with a harmless dummy. If it fails, fix the integration before proceeding.)

- [ ] **Step 3: Create the notebook**

Create `run_benchmark.ipynb` with these four cells (use the Jupyter extension; select the `.venv` / `fmw-venv` kernel):

Cell 1 (markdown):
```
# Gemma 4 E4B — RAM Benchmark: llama.cpp vs LiteRT-LM (CPU)
Run cells top to bottom. Cell 2 is a one-time ~6 GB download.
```

Cell 2 (code):
```python
!"{__import__('sys').executable}" scripts\setup_runtimes.py
```

Cell 3 (code):
```python
from pathlib import Path
from benchmark.paths import Paths
from benchmark.workload import DEFAULT_WORKLOAD
from benchmark.runners import LlamaCppRunner, LiteRtLmRunner
from benchmark.orchestrator import run_benchmark

paths = Paths(root=Path.cwd())
all_results = []
for runner in (LlamaCppRunner(), LiteRtLmRunner()):
    print(f"Benchmarking {runner.name} ...")
    all_results += run_benchmark(runner, paths, DEFAULT_WORKLOAD)
print("done")
```

Cell 4 (code):
```python
from benchmark.report import (summarize, write_timeline_csv,
                               write_summary_csv, make_chart, print_table)

write_timeline_csv(all_results, paths.results / "ram_timeline.csv")
summary = summarize(all_results)
write_summary_csv(summary, paths.results / "summary.csv")
make_chart(all_results, paths.results / "ram_chart.png")
_ = print_table(summary)
from IPython.display import Image
Image(str(paths.results / "ram_chart.png"))
```

- [ ] **Step 4: Commit**

```powershell
git add run_benchmark.ipynb tests/test_smoke_e2e.py
git commit -m "feat: notebook UI and dummy end-to-end smoke test"
```

---

## Task 10: Full Test Pass + Real Benchmark Run

**Files:** none (execution + verification only)

- [ ] **Step 1: Run the entire test suite**

Run:
```powershell
& ".venv\Scripts\python.exe" -m pytest -v
```
Expected: all tests PASS (workload 2, sampler 3, runners 2, orchestrator 3, report 5, smoke 1).

- [ ] **Step 2: Run setup (if not already done in Task 8)**

Run:
```powershell
& ".venv\Scripts\python.exe" scripts\setup_runtimes.py
```
Expected: ✓ checklist, "Ready to benchmark."

- [ ] **Step 3: Execute the notebook end to end**

Open `run_benchmark.ipynb`, select the `.venv` kernel, Run All. Expected: Cell 3 prints progress for both runtimes; Cell 4 prints the comparison table with a `Verdict:` line and renders `ram_chart.png`.

- [ ] **Step 4: Sanity-check the results**

Confirm in `results/summary.csv`: both runtimes have `n_ok_runs == 3`; `steady_ram` values are plausible (Q4 ≈ 5500–6000 MB range for llama.cpp); LiteRT-LM int4 typically lower. If a runtime shows `n_ok_runs == 0`, open its `error` via:
```powershell
& ".venv\Scripts\python.exe" -c "import pandas as pd; print(pd.read_csv('results/ram_timeline.csv').groupby('runtime').size())"
```
and inspect the failing command manually.

- [ ] **Step 5: Final commit**

```powershell
git add results/summary.csv results/ram_chart.png
git commit -m "chore: record baseline Gemma 4 E4B RAM benchmark results"
```

---

## Self-Review

**Spec coverage:**
- §2 decisions (CPU-only, RAM-only, Approach A, Q4/int4, text-only) → Tasks 1,3,4 (`-ngl 0`, `--backend=cpu`, fixed workload).
- §3 Hugging Face download (ungated) → Task 8 (`huggingface_cli download`, no token).
- §4 components → Tasks 1–7 map 1:1 to the file structure table.
- §5 lifecycle + phase detection → Task 4 (stdout-boundary refinement documented in header).
- §6 fixed workload (256 tokens, 4 threads, temp 0, 3 runs) → Tasks 1, 5.
- §7 outputs (timeline CSV, summary CSV, chart, verdict) → Tasks 6, 7.
- §8 Windows setup (llama.cpp prebuilt, `uv tool install litert-lm`) → Task 8.
- §9 error handling (failed run excluded, partial saved, stderr tail) → Tasks 4, 6.
- §10 testing (sampler/runners/report units + e2e smoke) → Tasks 2,3,6,7,9.
- §11 YAGNI exclusions respected (no VRAM/CPU%/speed/multimodal/GPU code).

**Placeholder scan:** Only intentional, documented placeholder is `LLAMACPP_ZIP_URL` in Task 8, with explicit Step 1 instructions to resolve it (release asset names are not stable, so this cannot be hardcoded honestly).

**Type consistency:** `RunResult` (fields `runtime, run_idx, status, phase_detected, samples, error`, method `rows()`) defined in Task 4, used unchanged in Tasks 5–9. `Paths` properties (`gguf_model`, `llamacpp_bin`, `litertlm_model`, `results`, `models`) defined Task 3, used consistently in Tasks 6–9. `Workload` fields (`prompt, max_new_tokens, n_threads, n_runs, temperature`) defined Task 1, used consistently. Sampler API (`start/stop/set_phase/samples/capture_once`) consistent across Tasks 2, 4.

No issues found.
