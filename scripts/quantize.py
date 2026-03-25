#!/usr/bin/env python3
"""
quantize.py
-----------
End-to-end quantization pipeline:
  1. Download a model from Hugging Face (free, no login needed for most)
  2. Convert it to GGUF format using llama.cpp's converter
  3. Quantize to one or more bit-widths (Q2_K, Q4_K_M, Q5_K_M, Q8_0)
  4. Print a size/RAM comparison table

Usage:
  python scripts/quantize.py --model microsoft/phi-3-mini-4k-instruct
  python scripts/quantize.py --model TheBloke/Mistral-7B-Instruct-v0.2-GGUF --quant Q4_K_M Q8_0
  python scripts/quantize.py --help

Requirements (install once):
  pip install huggingface_hub
  git clone https://github.com/ggerganov/llama.cpp && cd llama.cpp && make -j4
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


# --------------------------------------------------------------------------- #
#  Config                                                                      #
# --------------------------------------------------------------------------- #

QUANT_LEVELS = ["Q2_K", "Q4_K_M", "Q5_K_M", "Q8_0"]

QUANT_INFO = {
    "Q2_K":   {"bits": 2,  "ram_7b": "~2.5 GB", "quality": "Low (Raspberry Pi only)"},
    "Q4_K_M": {"bits": 4,  "ram_7b": "~4.1 GB", "quality": "Good â recommended default"},
    "Q5_K_M": {"bits": 5,  "ram_7b": "~5.0 GB", "quality": "Very good â near lossless"},
    "Q8_0":   {"bits": 8,  "ram_7b": "~7.5 GB", "quality": "Excellent â near original"},
    "F16":    {"bits": 16, "ram_7b": "~14 GB",  "quality": "Full precision (no quant)"},
}

MODELS_DIR   = Path(__file__).parent.parent / "models"
LLAMA_CPP    = Path.home() / "llama.cpp"   # default clone location


# --------------------------------------------------------------------------- #
#  Helpers                                                                     #
# --------------------------------------------------------------------------- #

def run(cmd: list[str], cwd: Path | None = None):
    """Run a shell command and stream output. Raise on failure."""
    print(f"\n$ {' '.join(str(c) for c in cmd)}\n")
    result = subprocess.run(cmd, cwd=cwd)
    if result.returncode != 0:
        print(f"\n[ERROR] Command failed with exit code {result.returncode}")
        sys.exit(result.returncode)


def check_llama_cpp(llama_path: Path) -> Path:
    """Check llama.cpp is cloned and built."""
    convert_script = llama_path / "convert_hf_to_gguf.py"
    quantize_bin   = llama_path / "llama-quantize"

    if not llama_path.exists():
        print(f"""
[ERROR] llama.cpp not found at: {llama_path}

Clone and build it first:
  git clone https://github.com/ggerganov/llama.cpp ~/llama.cpp
  cd ~/llama.cpp && make -j4

Then re-run this script.
""")
        sys.exit(1)

    if not quantize_bin.exists():
        print(f"[ERROR] llama-quantize binary not found. Did you run 'make' in llama.cpp?")
        sys.exit(1)

    if not convert_script.exists():
        print(f"[ERROR] convert_hf_to_gguf.py not found in llama.cpp.")
        sys.exit(1)

    return llama_path


def human_size(path: Path) -> str:
    if not path.exists():
        return "N/A"
    size = path.stat().st_size
    for unit in ["B", "KB", "MB", "GB"]:
        if size < 1024:
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"


def print_table(rows: list[dict]):
    headers = ["Format", "Bits", "File size", "Est. RAM (7B)", "Quality"]
    col_w   = [max(len(h), max(len(str(r.get(h, ""))) for r in rows)) + 2 for h in headers]
    sep     = "+" + "+".join("-" * w for w in col_w) + "+"
    fmt     = "|" + "|".join(f" {{:<{w-1}}}" for w in col_w) + "|"

    print(sep)
    print(fmt.format(*headers))
    print(sep)
    for row in rows:
        print(fmt.format(*[str(row.get(h, "")) for h in headers]))
    print(sep)


# --------------------------------------------------------------------------- #
#  Pipeline steps                                                              #
# --------------------------------------------------------------------------- #

def download_model(repo_id: str, local_dir: Path) -> Path:
    """Download HuggingFace model weights to local_dir."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("[ERROR] huggingface_hub not installed. Run: pip install huggingface_hub")
        sys.exit(1)

    print(f"\n[1/3] Downloading {repo_id} â {local_dir}")
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(local_dir),
        ignore_patterns=["*.bin", "*.pt", "*.msgpack"],  # skip PyTorch weights, keep safetensors
    )
    return local_dir


def convert_to_gguf(model_dir: Path, output_path: Path, llama_path: Path):
    """Convert HuggingFace model to GGUF F16."""
    print(f"\n[2/3] Converting to GGUF (F16) â {output_path}")
    run([
        sys.executable,
        str(llama_path / "convert_hf_to_gguf.py"),
        str(model_dir),
        "--outfile", str(output_path),
        "--outtype", "f16",
    ])


def quantize_gguf(f16_path: Path, quant_type: str, llama_path: Path) -> Path:
    """Quantize a F16 GGUF to the given quant_type."""
    stem   = f16_path.stem.replace("-f16", "")
    output = f16_path.parent / f"{stem}-{quant_type}.gguf"
    print(f"\n[3/3] Quantizing to {quant_type} â {output}")
    run([
        str(llama_path / "llama-quantize"),
        str(f16_path),
        str(output),
        quant_type,
    ])
    return output


# --------------------------------------------------------------------------- #
#  Entry point                                                                 #
# --------------------------------------------------------------------------- #

def main():
    parser = argparse.ArgumentParser(
        description="Download, convert, and quantize a HuggingFace model to GGUF.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Quantize Phi-3 Mini to Q4_K_M (recommended for laptops)
  python scripts/quantize.py --model microsoft/phi-3-mini-4k-instruct

  # Quantize Mistral to multiple levels
  python scripts/quantize.py --model mistralai/Mistral-7B-Instruct-v0.2 \\
                              --quant Q4_K_M Q8_0

  # Use a custom llama.cpp path
  python scripts/quantize.py --model microsoft/phi-3-mini-4k-instruct \\
                              --llama-cpp /opt/llama.cpp
        """,
    )
    parser.add_argument(
        "--model", required=True,
        help="HuggingFace model repo ID (e.g. microsoft/phi-3-mini-4k-instruct)",
    )
    parser.add_argument(
        "--quant", nargs="+", default=["Q4_K_M"],
        choices=QUANT_LEVELS,
        help="Quantization levels to produce (default: Q4_K_M)",
    )
    parser.add_argument(
        "--llama-cpp", type=Path, default=LLAMA_CPP,
        help=f"Path to llama.cpp directory (default: {LLAMA_CPP})",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=MODELS_DIR,
        help=f"Where to save GGUF files (default: {MODELS_DIR})",
    )
    parser.add_argument(
        "--skip-download", action="store_true",
        help="Skip download step (model already in output-dir)",
    )
    args = parser.parse_args()

    # ââ Resolve paths ââââââââââââââââââââââââââââââââââââââââââââââââââââ #
    llama_path = check_llama_cpp(args.llama_cpp)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    model_name = args.model.split("/")[-1]
    model_dir  = args.output_dir / model_name
    f16_path   = args.output_dir / f"{model_name}-f16.gguf"

    # ââ Download âââââââââââââââââââââââââââââââââââââââââââââââââââââââââ #
    if not args.skip_download:
        download_model(args.model, model_dir)

    # ââ Convert ââââââââââââââââââââââââââââââââââââââââââââââââââââââââââ #
    if not f16_path.exists():
        convert_to_gguf(model_dir, f16_path, llama_path)
    else:
        print(f"\n[2/3] F16 GGUF already exists, skipping conversion: {f16_path}")

    # ââ Quantize âââââââââââââââââââââââââââââââââââââââââââââââââââââââââ #
    produced = []
    for qt in args.quant:
        out = quantize_gguf(f16_path, qt, llama_path)
        produced.append((qt, out))

    # ââ Summary table ââââââââââââââââââââââââââââââââââââââââââââââââââââ #
    print("\n\n" + "=" * 60)
    print("  QUANTIZATION COMPLETE")
    print("=" * 60)
    rows = []
    for qt, path in [("F16", f16_path)] + produced:
        info = QUANT_INFO.get(qt, {})
        rows.append({
            "Format":        qt,
            "Bits":          info.get("bits", "16"),
            "File size":     human_size(path),
            "Est. RAM (7B)": info.get("ram_7b", "N/A"),
            "Quality":       info.get("quality", ""),
        })
    print_table(rows)

    print(f"\nFiles saved to: {args.output_dir}")
    print("\nTo use with Ollama:")
    for qt, path in produced:
        print(f"  ollama create my-model-{qt.lower()} -f {path}")
    print("\nTo use directly with llama.cpp:")
    for qt, path in produced:
        print(f"  ./llama.cpp/llama-cli -m {path} -n 256 -p 'Hello!'")


if __name__ == "__main__":
    main()
