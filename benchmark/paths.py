"""Resolved filesystem locations for binaries, models, and results."""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Paths:
    root: Path

    @property
    def models(self) -> Path:
        return self.root / "models"

    @property
    def results(self) -> Path:
        return self.root / "results"

    @property
    def llamacpp_bin(self) -> Path:
        return self.models / "llamacpp" / "bin" / "llama-cli.exe"

    @property
    def gguf_model(self) -> Path:
        return self.models / "llamacpp" / "gemma-4-E4B-it-Q4_K_M.gguf"

    @property
    def litertlm_model(self) -> Path:
        return self.models / "litertlm" / "gemma-4-E4B-it.litertlm"
