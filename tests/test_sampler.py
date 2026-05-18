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
