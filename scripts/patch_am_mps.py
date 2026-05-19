#!/usr/bin/env python3
"""
patch_am_mps.py — Create am_model_mps.pt for Apple Silicon (MPS / Metal GPU).

On M1/M2/M3/M4 Macs, PyTorch can use the Metal GPU via the MPS backend.
This gives 5–15x faster inference vs CPU.

This script patches am_model_cpu.pt (which has hardcoded "cpu" device literals)
→ am_model_mps.pt (which uses "mps" device literals).

Usage:
    python scripts/patch_am_mps.py
    python scripts/patch_am_mps.py \
        --input  extracted_models_v3/am_model_cpu.pt \
        --output extracted_models_v3/am_model_mps.pt

    # Then run inference with MPS:
    python inference/transcribe.py --audio speech.wav --language hi --device mps
"""

import argparse
import re
import zipfile
from pathlib import Path

parser = argparse.ArgumentParser(description="Patch cpu → mps in TorchScript AM")
parser.add_argument("--input",  default="extracted_models/am_model_cpu.pt",
                    help="Source am_model_cpu.pt  (default: extracted_models/am_model_cpu.pt)")
parser.add_argument("--output", default="extracted_models/am_model_mps.pt",
                    help="Output am_model_mps.pt (default: extracted_models/am_model_mps.pt)")
args = parser.parse_args()

SRC = Path(args.input)
DST = Path(args.output)

if not SRC.exists():
    raise FileNotFoundError(
        f"{SRC} not found.\n"
        "Run scripts/patch_am_cpu.py first to create am_model_cpu.pt."
    )

print(f"Source : {SRC}  ({SRC.stat().st_size / 1e9:.2f} GB)")
print(f"Output : {DST}")
print("Scanning TorchScript zip …\n")


def patch_code(text: str) -> tuple[str, int]:
    """Replace all cpu device references with mps."""
    original = text
    text = text.replace('torch.device("cpu")', 'torch.device("mps")')
    text = text.replace("torch.device('cpu')", "torch.device('mps')")
    text = re.sub(r'(device\s*=\s*)"cpu"', r'\1"mps"', text)
    text = re.sub(r"(device\s*=\s*)'cpu'", r"\1'mps'", text)
    count = original.count('"cpu"') + original.count("'cpu'")
    return text, count


total_patches = 0
patched_files: list[tuple[str, int]] = []

with zipfile.ZipFile(SRC, "r") as zin, zipfile.ZipFile(DST, "w") as zout:
    for info in zin.infolist():
        raw = zin.read(info.filename)
        if info.filename.endswith(".py"):
            text = raw.decode("utf-8", errors="replace")
            text, n = patch_code(text)
            raw = text.encode("utf-8")
            if n > 0:
                patched_files.append((info.filename, n))
                total_patches += n
        new_info = zipfile.ZipInfo(info.filename)
        new_info.compress_type = info.compress_type
        zout.writestr(new_info, raw)

if patched_files:
    print(f"Patched {len(patched_files)} code file(s), {total_patches} cpu→mps reference(s):")
    for fname, n in patched_files:
        print(f"  {fname:<70s}  ({n} ref{'s' if n != 1 else ''})")
else:
    print("⚠️  No cpu references found in .py files.")

out_size = DST.stat().st_size
print(f"\nOutput : {DST}  ({out_size / 1e9:.2f} GB)")
print("✅  Done.")
