"""Fixed, deterministic benchmark workload definition."""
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
