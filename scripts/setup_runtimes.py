"""One-time, idempotent setup: models + llama.cpp binary + litert-lm CLI."""
import io
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"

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
    dest = MODELS / "llamacpp"
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / GGUF_FILE).exists():
        print(f"✓ {GGUF_FILE} already present")
        return
    run([sys.executable, "-m", "huggingface_hub.commands.huggingface_cli",
         "download", GGUF_REPO, GGUF_FILE, "--local-dir", str(dest)])


def download_litertlm() -> None:
    dest = MODELS / "litertlm"
    dest.mkdir(parents=True, exist_ok=True)
    existing = list(dest.glob("*.litertlm"))
    if existing:
        print(f"✓ litertlm model already present: {existing[0].name}")
        return
    run([sys.executable, "-m", "huggingface_hub.commands.huggingface_cli",
         "download", LITERTLM_REPO, "--local-dir", str(dest),
         "--include", "*.litertlm"])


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
    if not (bin_dir / "llama-cli.exe").exists():
        for p in bin_dir.rglob("llama-cli.exe"):
            p.replace(bin_dir / "llama-cli.exe")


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
        run([sys.executable, "-m", "uv", "tool", "install", "litert-lm"])


def verify() -> None:
    from benchmark.paths import Paths
    p = Paths(root=ROOT)
    checks = {
        "GGUF model": p.gguf_model.exists(),
        "llama-cli.exe": p.llamacpp_bin.exists(),
        "litertlm model": any((MODELS / "litertlm").glob("*.litertlm")),
    }
    for name, ok in checks.items():
        print(f"{'✓' if ok else '✗'} {name}")
    if not all(checks.values()):
        raise SystemExit("Setup incomplete — fix the ✗ items above.")
    print("\nAll runtime artifacts present. Ready to benchmark.")


if __name__ == "__main__":
    download_gguf()
    download_litertlm()
    download_llamacpp_binary()
    install_litertlm_cli()
    verify()
