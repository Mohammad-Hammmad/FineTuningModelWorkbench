"""Single benchmark run: spawn runtime, sample RAM, detect load->generate boundary."""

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
