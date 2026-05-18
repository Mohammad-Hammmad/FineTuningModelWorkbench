# Gemma 4 E4B Runtime RAM Benchmark — Design Spec

- **Date:** 2026-05-18
- **Status:** Approved (design); pending implementation plan
- **Owner:** user (mhammadd2025@gmail.com)

## 1. Purpose

Build a local, reproducible test rig that measures and compares **system RAM
consumption** of the **Gemma 4 E4B** model running under two on-device runtimes:

- **llama.cpp** (GGUF format)
- **LiteRT-LM** (`.litertlm` format)

The end goal is a **mobile-phone feasibility screen**: determine whether Gemma 4
E4B fits a phone's RAM budget and which runtime is leaner. The rig runs entirely
offline on the user's Windows machine (RTX 3060, Python 3.12 `.venv`).

## 2. Key Decisions

| Decision | Choice | Rationale |
|---|---|---|
| Runtimes | LiteRT-LM vs llama.cpp | User's target comparison; the standard Gemma on-device pair |
| Model | Gemma 4 E4B Instruct (released 2026-04-02) | User's choice; exists in both formats |
| Scope | Text generation only | llama.cpp multimodal for Gemma 4 unproven; LiteRT-LM full — text is the only apples-to-apples mode |
| Execution | **CPU-only** on both | Only desktop measurement representative of a phone (phones share RAM, no large dedicated VRAM); also the cleanest controlled comparison |
| Metric scope | RAM only (peak + load/generate timeline) | User's stated priority; keep rig lean (YAGNI on VRAM/CPU%/speed) |
| Measurement approach | Python orchestrator + `psutil` sampler, subprocess per runtime (Approach A) | Simple, portable, no runtime code changes, identical workload, notebook-friendly |
| Quantization | llama.cpp Q4_K_M; LiteRT-LM int4 | Realistic mobile-class size; closest equivalent between the two formats |

## 3. Hugging Face Role

Hugging Face is **only a one-time file host**. Both repos are **public,
ungated, Apache 2.0** — no account, no license acceptance, no token, no API
code. Models run 100% locally and offline after download.

- llama.cpp model: `unsloth/gemma-4-E4B-it-GGUF` (file: `gemma-4-E4B-it-Q4_K_M.gguf`, ~5.5–6 GB RAM)
- LiteRT-LM model: `litert-community/gemma-4-E4B-it-litert-lm` (`.litertlm`, int4)

Downloaded explicitly with the `hf` CLI (already in `.venv`) into `models/` for
reproducible, offline-repeatable runs.

## 4. Architecture & Components

```
FineTuningModelWorkbench/
├── benchmark/
│   ├── runners.py        # builds the launch command for each runtime; owns phase-detection regexes
│   ├── sampler.py        # background thread: polls process-tree RAM every 100ms via psutil
│   ├── workload.py       # the single fixed prompt + generation settings (shared by both)
│   ├── orchestrator.py   # run -> attach sampler -> detect load/generate boundary -> stop -> repeat
│   └── report.py         # raw samples -> peak/timeline stats -> CSV + table + chart
├── models/
│   ├── llamacpp/         # gemma-4-E4B-it-Q4_K_M.gguf + llama-cli.exe (CPU build)
│   └── litertlm/         # gemma-4-E4B-it .litertlm (+ litert-lm CLI via uv tool)
├── results/
│   ├── ram_timeline.csv  # runtime, run_idx, phase, t_ms, ram_mb
│   ├── summary.csv       # runtime, baseline_mb, load_peak, gen_peak, steady_ram, peak_ram
│   └── ram_chart.png
└── run_benchmark.ipynb   # the only user-facing surface; cells run top-to-bottom
```

Each module has one responsibility and is independently testable. The notebook
is the only thing the user interacts with; everything else is plumbing it calls.

## 5. Run Lifecycle & RAM Phase Detection

Performed identically for each runtime:

1. **baseline** — record system RAM before launch (idle anchor).
2. **spawn** — start runtime subprocess on the fixed prompt; sampler attaches to PID + child processes.
3. **LOAD phase** — weights read from disk into RAM; samples tagged `phase="load"`.
4. **boundary** — orchestrator reads runtime stdout line-by-line; a per-runtime regex marks the first generated token → flip to `generate`.
5. **GENERATE phase** — model decodes the fixed token count; samples tagged `phase="generate"`.
6. **stop** — process exits; sampler stops and flushes samples.
7. **cooldown + repeat** — 3 runs per runtime; report median.

Per-runtime phase markers (one regex each, isolated in `runners.py`):
- llama.cpp: first generated token after model-load timing logs.
- LiteRT-LM: first decoded token line after engine/session init logs.

If the marker is never seen (crash / changed log wording) the run is recorded
`failed` with captured stdout tail — never a guessed boundary.

Metrics extracted per run, all reported **minus baseline**:
- `load_peak` — max RAM during load (≈ cost to hold the model)
- `gen_peak` — max RAM during generation
- `steady_ram` — **median during generation** (headline number for mobile RAM budget)
- `peak_ram` — max over whole run

## 6. Fixed Workload

Defined once in `workload.py`, identical for both runtimes:

- **Prompt:** one fixed ~150-token instruction prompt, stored as a constant (byte-identical every run).
- **Tokens generated:** fixed cap of **256** new tokens (`--n-predict 256` for llama.cpp; equivalent max-decode flag for LiteRT-LM).
- **Determinism:** greedy / temperature 0 on both → stable output length and compute.
- **Repetitions:** 3 runs per runtime; report median.
- **Threads:** both pinned to 4 CPU threads (realistic phone core count; LiteRT-LM default).

## 7. Outputs

- `results/ram_timeline.csv` — raw samples: `runtime, run_idx, phase, t_ms, ram_mb`
- `results/summary.csv` — one row per runtime: `runtime, baseline_mb, load_peak, gen_peak, steady_ram, peak_ram` (median of 3)
- `results/ram_chart.png` — RAM-vs-time, both runtimes overlaid, load/generate shaded
- Notebook final cell prints a plain comparison table + a verdict line:
  `<leaner runtime> uses X MB less steady RAM → fit for an N-GB phone RAM budget`

## 8. Runtime Setup (Windows, one-time, scripted)

| Runtime | Acquisition | Result |
|---|---|---|
| llama.cpp | Download prebuilt `llama-b####-bin-win-cpu-x64.zip` from llama.cpp GitHub Releases; unzip to `models/llamacpp/bin/` | `llama-cli.exe` (CPU, no CUDA) |
| LiteRT-LM | `uv tool install litert-lm` (uv added to `.venv`); CPU via `--backend=cpu` | `litert-lm` CLI |

Setup notebook cell, in order:
1. `hf download` both model files into `models/` (idempotent).
2. Download + unzip llama.cpp Windows CPU binary.
3. `uv tool install litert-lm`.
4. Print ✅ checklist verifying all four artifacts exist before any benchmarking.

LiteRT-LM v0.11.0+ runs natively on Windows with CPU backend; no Bazel/compiling.

## 9. Error Handling

- Missing model/binary → setup cell fails loudly with the exact fix, before any run.
- Runtime crash / non-zero exit → run marked `failed`, samples discarded, error shown; failed runs excluded from median.
- Phase marker never seen → run `failed` with stdout tail; one regex to update.
- Partial results saved — one broken runtime never loses the other's data.

## 10. Testing

- `sampler.py`: unit test vs a dummy subprocess allocating a known RAM amount then sleeping; assert detected peak.
- `runners.py`: unit test phase-detection regexes against captured log fixtures (no live models).
- `report.py`: feed synthetic `ram_timeline.csv`; assert peak/median/baseline math.
- End-to-end smoke run with a tiny dummy model + short token cap to verify wiring before the real Gemma 4 run.

## 11. Out of Scope (YAGNI)

- VRAM / GPU-memory, CPU%, GPU%, tokens/sec, latency metrics.
- Multimodal (vision/audio) benchmarking.
- GPU execution of either runtime.
- On-device (actual phone) measurement — this rig is the desktop feasibility screen only.
- Q8/BF16 quantizations (too large for a phone target).

## 12. Accepted Refinements & Known Caveats (post-implementation, 2026-05-19)

Recorded after the full implementation + final whole-system review. These are
deliberate, accepted deviations from §1–§11, not defects.

1. **Phase boundary by stdout, not regex (§5).** Both runtimes log to stderr
   and emit generated text to stdout, so the load→generate boundary is "first
   non-blank stdout line" — more robust than per-runtime regex markers. A
   never-seen boundary yields `phase_detected=False` with the run still `ok`
   (whole-run peak still valid); `failed` is reserved for non-zero exit/crash.
2. **No pre-spawn baseline / `baseline_mb` column (§5, §7).** Metrics are the
   runtime **process-tree RSS** (`sampler.make_psutil_reader`), which already
   isolates the model from the OS and other processes, so an explicit idle
   baseline subtraction is unnecessary. `summary.csv` carries `n_ok_runs`
   (more actionable for trust) instead of `baseline_mb`. Headline metric
   remains `steady_ram` (median generate-phase RSS).
3. **Chart is an unshaded RAM-vs-time line (§7).** Load/generate region
   shading was dropped (YAGNI); the line + legend conveys the comparison.
4. **No subprocess timeout (§9).** A wedged runtime blocks the stdout loop;
   acceptable because generation is bounded by the decode cap and Task 10 is
   user-supervised. Documented in `orchestrator.run_once`.
5. **LiteRT-LM CLI flags partially unverified (§8).** `--backend=cpu` and
   `--prompt` are confirmed against official LiteRT-LM docs; `--max_decode_steps`
   and `--num_threads` are not documented and must be reconciled via
   `litert-lm run --help` before the real Task 10 run (flagged in
   `benchmark/runners.py` and the notebook). A wrong flag only affects
   LiteRT-LM (`n_ok_runs == 0`); llama.cpp is unaffected.
6. **Setup uses the huggingface_hub Python API**, not the CLI subprocess
   (the planned `huggingface_hub.commands.huggingface_cli` path does not exist
   in huggingface_hub ≥1.0); `LLAMACPP_ZIP_URL` pinned to llama.cpp `b9219`.

Status: 22 automated tests green; final review verdict **ship with documented
caveats**. Task 10 Step 1 (suite) passed; Steps 2–4 (≈6 GB download + real
Gemma 4 E4B run) are the user-supervised final step.
