"""Per-runtime command-line builders."""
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


# NOTE (verify before the real Task 10 run): `--backend=cpu` and `--prompt`
# are confirmed against the official LiteRT-LM CLI docs, but `--max_decode_steps`
# and `--num_threads` are NOT documented and may differ by litert-lm version.
# Before the real run, execute `litert-lm run --help` and reconcile the flag
# names in build_command below. A wrong flag yields n_ok_runs == 0 for litert-lm
# (llama.cpp is unaffected).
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
