# FineTuningModelWorkbench

A local workbench for benchmarking and experimenting with small LLM runtimes on consumer hardware (Windows + NVIDIA GPU). Compares **llama.cpp** (GGUF) against **LiteRT-LM** (Google's on-device runtime) on the same prompt, sampling RAM (and CPU/VRAM/GPU on the interactive notebooks) across the load → generate phase boundary.

## What's in here

```
benchmark/                  # Orchestrator: spawns runtime, samples RAM, splits load/gen phases
  runners.py                #   LlamaCppRunner, LiteRtLmRunner (CLI wrappers)
  orchestrator.py           #   run_once() — subprocess + sampler
  sampler.py                #   psutil-based RAM sampler
  workload.py               #   Fixed deterministic prompt + run config
  report.py                 #   Aggregates results into CSV summary
  paths.py                  #   Resolves model/binary locations under models/

scripts/setup_runtimes.py   # One-shot: downloads llama.cpp binary + GGUF + .litertlm weights
tests/                      # pytest suite (unit + e2e smoke)

run_benchmark.ipynb         # Headless benchmark runner (3 runs/runtime → CSV)
run_litertlm_cpu.ipynb      # Interactive LiteRT-LM CPU inference w/ RAM+CPU telemetry
run_litertlm_gpu.ipynb      # Interactive LiteRT-LM GPU inference w/ VRAM+GPU telemetry
llm_workbench.ipynb         # Hosted-API scratchpad (Anthropic / OpenAI / HF)
svd.ipynb                   # SVD experimentation notebook
```

## Setup

```powershell
# 1. Create venv and install deps
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Reinstall torch from the CUDA index (PyPI ships CPU-only)
pip install torch --index-url https://download.pytorch.org/whl/cu124

# 3. Copy env template and fill in keys (only needed for llm_workbench.ipynb)
copy .env.example .env

# 4. Download runtimes + models (~few GB)
python scripts/setup_runtimes.py
```

`setup_runtimes.py` pulls:
- `llama.cpp` Windows CPU binary (build b9219) → `models/llamacpp/bin/`
- `gemma-4-E4B-it-Q4_K_M.gguf` from `unsloth/gemma-4-E4B-it-GGUF`
- `gemma-4-E4B-it.litertlm` from `litert-community/gemma-4-E4B-it-litert-lm`
- `litert-lm` CLI via `uv tool install`

## Running

**Headless benchmark** (writes CSV to `results/`):
```powershell
jupyter nbconvert --to notebook --execute run_benchmark.ipynb
```

**Interactive single-run telemetry**: open `run_litertlm_cpu.ipynb` or `run_litertlm_gpu.ipynb` in VS Code and run the cells.

**Tests**:
```powershell
pytest
```

## Notes

- `models/` and `results/` are gitignored; rerun `setup_runtimes.py` after a fresh clone.
- LiteRT-LM CLI flags are reconciled against `litert-lm run --help` (no `--max_decode_steps` / `--num_threads` — generation runs to EOS, threading is internal XNNPACK).
- llama.cpp runs are forced to CPU (`-ngl 0`) so the two runtimes are compared on equal footing.
- Console glyphs (✓/✗/›) are UTF-8 forced — Windows cp1252 would otherwise crash on first print.

## Requirements

- Windows 10/11, Python 3.11+
- NVIDIA GPU with CUDA 12.4 (tested on RTX 3060) for the GPU notebook
- ~6 GB free disk for model weights + binaries
