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
    w = Workload(prompt="hi", max_new_tokens=256, temperature=0.0)
    cmd = r.build_command(_paths(tmp_path), w)
    assert cmd[0] == "litert-lm"
    assert cmd[1] == "run"
    assert "--backend=cpu" in cmd
    # real CLI flags only: --temperature exists, --max_decode_steps/--num_threads do not
    assert "--temperature" in cmd and "0.0" in cmd
    assert not any("max_decode_steps" in c or "num_threads" in c for c in cmd)
    assert "--prompt" in cmd and "hi" in " ".join(cmd)
    assert r.name == "litert-lm"
