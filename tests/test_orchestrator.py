from pathlib import Path
from benchmark.orchestrator import run_once, RunResult
from benchmark.paths import Paths
from benchmark.runners import LlamaCppRunner
from benchmark.workload import Workload


class _FakeStream:
    def __init__(self, lines):
        self._it = iter(lines)
        self.closed = False

    def __iter__(self):
        return self._it

    def close(self):
        self.closed = True


class FakeProc:
    """Minimal stand-in for subprocess.Popen."""
    def __init__(self, stdout_lines, returncode=0):
        self.pid = 4321
        self.stdout = _FakeStream(stdout_lines)
        self.stderr = _FakeStream(["loading model...\n", "done init\n"])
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


def test_run_once_captures_stderr_on_failure(tmp_path):
    fake = FakeProc(stdout_lines=[], returncode=1)
    result = run_once(
        LlamaCppRunner(), Paths(root=tmp_path), Workload(prompt="x"),
        run_idx=0,
        popen=lambda *a, **k: fake,
        make_sampler=lambda pid: FakeSampler(),
    )
    assert result.status == "failed"
    assert result.error is not None
    assert "loading model" in result.error


def test_run_once_blank_stdout_does_not_flip_phase(tmp_path):
    fake = FakeProc(stdout_lines=["\n", "   \n"])
    result = run_once(
        LlamaCppRunner(), Paths(root=tmp_path), Workload(prompt="x"),
        run_idx=0,
        popen=lambda *a, **k: fake,
        make_sampler=lambda pid: FakeSampler(),
    )
    assert result.status == "ok"
    assert result.phase_detected is False


def test_run_once_closes_pipes(tmp_path):
    fake = FakeProc(stdout_lines=["hi\n"])
    run_once(
        LlamaCppRunner(), Paths(root=tmp_path), Workload(prompt="x"),
        run_idx=0,
        popen=lambda *a, **k: fake,
        make_sampler=lambda pid: FakeSampler(),
    )
    assert fake.stdout.closed is True
    assert fake.stderr.closed is True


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
