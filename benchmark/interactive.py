"""Interactive single-shot LiteRT-LM inference with hardware-utilization telemetry.

Spawn `litert-lm run` on a user prompt, sample RAM + CPU% (+ optionally VRAM +
GPU% on the GPU backend), capture the response, and return a structured result
ready for notebook display.

This module is the runtime behind `run_litertlm_cpu.ipynb` and
`run_litertlm_gpu.ipynb`. It is intentionally independent of the
comparison-benchmark pipeline (orchestrator/runners/report).
"""
from __future__ import annotations

import re
import statistics
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import psutil

try:
    import pynvml
    _HAVE_NVML = True
except Exception:                                # pragma: no cover - optional
    pynvml = None
    _HAVE_NVML = False


@dataclass
class InferenceResult:
    backend: str
    prompt: str
    response: str
    stderr_tail: str
    duration_s: float
    returncode: int
    samples: list[dict] = field(default_factory=list)
    peak_ram_mb: float = 0.0
    median_ram_mb: float = 0.0
    peak_cpu_pct: float = 0.0
    avg_cpu_pct: float = 0.0
    peak_vram_delta_mb: float | None = None
    peak_gpu_pct: float | None = None
    tokens_approx: int = 0
    tokens_per_s: float = 0.0


def _process_tree(root: psutil.Process) -> list[psutil.Process]:
    try:
        return [root] + root.children(recursive=True)
    except psutil.NoSuchProcess:
        return []


def _sample_proc_tree(procs: list[psutil.Process]) -> tuple[float, float]:
    ram_bytes = 0
    cpu_pct = 0.0
    for p in procs:
        try:
            ram_bytes += p.memory_info().rss
            cpu_pct += p.cpu_percent(interval=None)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return ram_bytes / (1024 * 1024), cpu_pct


def _nvml_open():
    pynvml.nvmlInit()
    return pynvml.nvmlDeviceGetHandleByIndex(0)


def _sample_gpu(handle, baseline_mb: float) -> tuple[float, float]:
    mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
    util = pynvml.nvmlDeviceGetUtilizationRates(handle)
    return (mem.used / (1024 * 1024)) - baseline_mb, float(util.gpu)


def run_litertlm(prompt: str, model_path: str | Path, *,
                 backend: str = "cpu",
                 temperature: float = 0.0,
                 interval_s: float = 0.1) -> InferenceResult:
    """Run litert-lm once on `prompt` and return inference + telemetry."""
    if backend not in ("cpu", "gpu"):
        raise ValueError(f"backend must be 'cpu' or 'gpu', got {backend!r}")

    cmd = [
        "litert-lm", "run", str(model_path),
        f"--backend={backend}",
        "--temperature", str(temperature),
        "--prompt", prompt,
    ]

    # GPU baseline (so VRAM column is the model's *delta*, not total device use).
    gpu_handle = None
    baseline_vram_mb = 0.0
    if backend == "gpu" and _HAVE_NVML:
        try:
            gpu_handle = _nvml_open()
            baseline_vram_mb = pynvml.nvmlDeviceGetMemoryInfo(
                gpu_handle).used / (1024 * 1024)
        except Exception:
            gpu_handle = None

    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, bufsize=1)
    root = psutil.Process(proc.pid)

    # Warm-up cpu_percent: first call per-process returns 0; prime it now so
    # the first real sample is meaningful.
    for p in _process_tree(root):
        try:
            p.cpu_percent(interval=None)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

    samples: list[dict] = []
    stderr_tail: list[str] = []
    stop = threading.Event()
    err_lock = threading.Lock()

    def sample_loop():
        while not stop.is_set():
            t_ms = (time.monotonic() - t0) * 1000.0
            try:
                ram_mb, cpu_pct = _sample_proc_tree(_process_tree(root))
            except Exception:
                ram_mb, cpu_pct = 0.0, 0.0
            row = {"t_ms": t_ms, "ram_mb": ram_mb, "cpu_pct": cpu_pct}
            if gpu_handle is not None:
                try:
                    vram_mb, gpu_pct = _sample_gpu(gpu_handle, baseline_vram_mb)
                    row["vram_delta_mb"] = vram_mb
                    row["gpu_pct"] = gpu_pct
                except Exception:
                    pass
            samples.append(row)
            stop.wait(interval_s)

    def drain_stderr():
        try:
            for line in proc.stderr:
                with err_lock:
                    stderr_tail.append(line)
                    if len(stderr_tail) > 400:
                        stderr_tail.pop(0)
        except Exception:
            pass

    sampler_thread = threading.Thread(target=sample_loop, daemon=True)
    err_thread = threading.Thread(target=drain_stderr, daemon=True)
    sampler_thread.start()
    err_thread.start()

    response_chunks: list[str] = []
    try:
        for line in proc.stdout:
            response_chunks.append(line)
    finally:
        try:
            proc.stdout.close()
        except Exception:
            pass
        returncode = proc.wait()
        stop.set()
        sampler_thread.join(timeout=2)
        err_thread.join(timeout=2)
        try:
            proc.stderr.close()
        except Exception:
            pass

    duration_s = time.monotonic() - t0
    response = "".join(response_chunks).strip()

    rams = [s["ram_mb"] for s in samples] or [0.0]
    cpus = [s["cpu_pct"] for s in samples] or [0.0]
    peak_ram = max(rams)
    median_ram = statistics.median(rams)
    peak_cpu = max(cpus)
    avg_cpu = sum(cpus) / len(cpus) if cpus else 0.0

    peak_vram: float | None = None
    peak_gpu: float | None = None
    if any("vram_delta_mb" in s for s in samples):
        vrams = [s["vram_delta_mb"] for s in samples if "vram_delta_mb" in s]
        gpus = [s["gpu_pct"] for s in samples if "gpu_pct" in s]
        peak_vram = max(vrams) if vrams else None
        peak_gpu = max(gpus) if gpus else None

    tokens_approx = len(re.findall(r"\S+", response))
    tokens_per_s = tokens_approx / duration_s if duration_s > 0 else 0.0

    with err_lock:
        stderr_text = "".join(stderr_tail)[-4000:]

    if gpu_handle is not None:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass

    return InferenceResult(
        backend=backend, prompt=prompt, response=response,
        stderr_tail=stderr_text, duration_s=duration_s,
        returncode=returncode, samples=samples,
        peak_ram_mb=peak_ram, median_ram_mb=median_ram,
        peak_cpu_pct=peak_cpu, avg_cpu_pct=avg_cpu,
        peak_vram_delta_mb=peak_vram, peak_gpu_pct=peak_gpu,
        tokens_approx=tokens_approx, tokens_per_s=tokens_per_s,
    )


def display_result(result: InferenceResult) -> None:
    """Print a human-readable summary of an InferenceResult."""
    bar = "=" * 64
    print(bar)
    print(f"LiteRT-LM  backend={result.backend}  "
          f"duration={result.duration_s:.2f}s  exit={result.returncode}")
    print(f"~{result.tokens_approx} tokens, ~{result.tokens_per_s:.2f} tok/s")
    print("-" * 64)
    print("RESPONSE:")
    print(result.response if result.response else "<no stdout output>")
    print("-" * 64)
    print(f"RAM  peak {result.peak_ram_mb:>8.0f} MB   "
          f"median {result.median_ram_mb:>8.0f} MB")
    print(f"CPU% peak {result.peak_cpu_pct:>8.1f} %    "
          f"avg    {result.avg_cpu_pct:>8.1f} %   (sum across cores)")
    if result.peak_vram_delta_mb is not None:
        print(f"VRAM peak Δ {result.peak_vram_delta_mb:>6.0f} MB   "
              f"(model footprint above baseline)")
        print(f"GPU% peak   {result.peak_gpu_pct:>6.1f} %")
    print(bar)
    if result.returncode != 0 and result.stderr_tail:
        print("STDERR tail:")
        print(result.stderr_tail)


def make_chart(result: InferenceResult):
    """Return a matplotlib Figure showing RAM + CPU% (+ VRAM + GPU% if GPU)."""
    import matplotlib.pyplot as plt

    xs = [s["t_ms"] / 1000.0 for s in result.samples]
    rams = [s["ram_mb"] for s in result.samples]
    cpus = [s["cpu_pct"] for s in result.samples]

    fig, ax = plt.subplots(figsize=(9, 4))
    ax2 = ax.twinx()
    ax.plot(xs, rams, color="tab:blue", label="RAM (MB)")
    ax2.plot(xs, cpus, color="tab:orange", label="CPU %", alpha=0.7)

    if result.peak_vram_delta_mb is not None:
        vrams = [s.get("vram_delta_mb", 0) for s in result.samples]
        gpus = [s.get("gpu_pct", 0) for s in result.samples]
        ax.plot(xs, vrams, color="tab:green", label="VRAM Δ (MB)")
        ax2.plot(xs, gpus, color="tab:red", label="GPU %", alpha=0.7)

    ax.set_xlabel("time (s)")
    ax.set_ylabel("Memory (MB)")
    ax2.set_ylabel("Utilization %  (CPU% is sum across cores)")
    title_tail = (f"GPU backend" if result.peak_vram_delta_mb is not None
                  else "CPU backend")
    ax.set_title(
        f"LiteRT-LM — {title_tail} — {result.duration_s:.1f}s, "
        f"~{result.tokens_per_s:.2f} tok/s"
    )
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="best", fontsize=8)
    fig.tight_layout()
    return fig
