"""Threaded RAM sampler with a pluggable reader."""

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
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError("RamSampler.start() called while already running")
        self._samples.clear()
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
        # list() is an atomic snapshot under CPython's GIL; sufficient for this use.
        return list(self._samples)
