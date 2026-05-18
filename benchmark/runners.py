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
