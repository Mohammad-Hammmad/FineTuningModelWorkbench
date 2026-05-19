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


# Flags reconciled against `litert-lm run --help` (click-based CLI, 2026-05-19):
# real options are `--backend [cpu|gpu|npu]` (default cpu), `--prompt TEXT`,
# `--temperature FLOAT`, positional MODEL_REFERENCE. There is NO CLI thread
# control (LiteRT-LM uses its internal XNNPACK 4-thread default, matching
# workload.n_threads=4) and NO generate-token cap (runs to EOS); RAM footprint
# is dominated by weights+KV so `steady_ram` stays a valid comparison. The
# earlier guessed `--max_decode_steps` / `--num_threads` do not exist and were
# removed (click would reject them and fail the run).
class LiteRtLmRunner(Runner):
    name = "litert-lm"

    def build_command(self, paths: Paths, workload: Workload) -> list[str]:
        return [
            "litert-lm",
            "run",
            str(paths.litertlm_model),
            "--backend=cpu",
            "--temperature", str(workload.temperature),
            "--prompt", workload.prompt,
        ]
