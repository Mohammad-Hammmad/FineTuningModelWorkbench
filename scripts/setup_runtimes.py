"""One-time, idempotent setup: models + llama.cpp binary + litert-lm CLI."""
import io
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

# The script prints ✓/✗/›/— status glyphs. A Windows console defaults to
# cp1252, which cannot encode them and would crash on the first print.
# Force UTF-8 (replace, never crash) for both streams.
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"

# Running as `python scripts/setup_runtimes.py` puts scripts/ (not the project
# root) on sys.path, so `import benchmark` in verify() would fail. Add ROOT.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Resolved from github.com/ggml-org/llama.cpp/releases/latest (Task 8 Step 1):
# Asset: llama-b9219-bin-win-cpu-x64.zip  (build b9219, downloaded 2026-05-19)
LLAMACPP_ZIP_URL = "https://github.com/ggml-org/llama.cpp/releases/download/b9219/llama-b9219-bin-win-cpu-x64.zip"

GGUF_REPO = "unsloth/gemma-4-E4B-it-GGUF"
GGUF_FILE = "gemma-4-E4B-it-Q4_K_M.gguf"
LITERTLM_REPO = "litert-community/gemma-4-E4B-it-litert-lm"


def run(cmd: list[str]) -> None:
    print("›", " ".join(cmd))
    subprocess.run(cmd, check=True)


def download_gguf() -> None:
    from huggingface_hub import hf_hub_download
    dest = MODELS / "llamacpp"
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / GGUF_FILE).exists():
        print(f"✓ {GGUF_FILE} already present")
        return
    hf_hub_download(repo_id=GGUF_REPO, filename=GGUF_FILE,
                    local_dir=str(dest))


def download_litertlm() -> None:
    from huggingface_hub import snapshot_download
    dest = MODELS / "litertlm"
    dest.mkdir(parents=True, exist_ok=True)
    existing = list(dest.glob("*.litertlm"))
    if existing:
        print(f"✓ litertlm model already present: {existing[0].name}")
        return
    snapshot_download(repo_id=LITERTLM_REPO, local_dir=str(dest),
                      allow_patterns=["*.litertlm"])


def download_llamacpp_binary() -> None:
    bin_dir = MODELS / "llamacpp" / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    if (bin_dir / "llama-cli.exe").exists():
        print("✓ llama-cli.exe already present")
        return
    if "PASTE_" in LLAMACPP_ZIP_URL or "<<" in LLAMACPP_ZIP_URL:
        raise SystemExit("Set LLAMACPP_ZIP_URL (see Task 8 Step 1).")
    print("Downloading llama.cpp Windows CPU build...")
    data = urllib.request.urlopen(LLAMACPP_ZIP_URL).read()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        z.extractall(bin_dir)
    # The pinned b9219 zip is flat (llama-cli.exe + all DLLs directly in bin_dir).
    # Fallback: if a future build nests binaries in a subfolder, move the ENTIRE
    # contents of the folder containing llama-cli.exe up to bin_dir so the exe's
    # DLLs (ggml.dll, llama.dll, ...) stay beside it. Moving only the exe breaks it.
    if not (bin_dir / "llama-cli.exe").exists():
        found = next(bin_dir.rglob("llama-cli.exe"), None)
        if found is None:
            raise SystemExit("llama-cli.exe not found in the downloaded zip.")
        for item in found.parent.iterdir():
            item.replace(bin_dir / item.name)


def install_litertlm_cli() -> None:
    try:
        subprocess.run(["litert-lm", "--help"], check=True,
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print("✓ litert-lm CLI already installed")
        return
    except (FileNotFoundError, subprocess.CalledProcessError):
        pass
    try:
        run(["uv", "tool", "install", "litert-lm"])
    except FileNotFoundError:
        run([sys.executable, "-m", "pip", "install", "uv"])
        uv_bin = Path(sys.executable).parent / (
            "uv.exe" if sys.platform == "win32" else "uv")
        run([str(uv_bin), "tool", "install", "litert-lm"])


def verify() -> None:
    from benchmark.paths import Paths
    p = Paths(root=ROOT)
    litertlm_files = list((MODELS / "litertlm").glob("*.litertlm"))
    checks = {
        "GGUF model": p.gguf_model.exists(),
        "llama-cli.exe": p.llamacpp_bin.exists(),
        "litertlm model": bool(litertlm_files),
    }
    for name, ok in checks.items():
        print(f"{'✓' if ok else '✗'} {name}")
    if litertlm_files:
        print(f"  litertlm file present: {litertlm_files[0].name}")
        # NOTE: benchmark/paths.py hardcodes 'gemma-4-E4B-it.litertlm'. If the
        # name above differs, Task 10 must reconcile paths.py.litertlm_model.
    if not all(checks.values()):
        raise SystemExit("Setup incomplete — fix the ✗ items above.")
    print("\nAll runtime artifacts present. Ready to benchmark.")


if __name__ == "__main__":
    download_gguf()
    download_litertlm()
    download_llamacpp_binary()
    install_litertlm_cli()
    verify()
