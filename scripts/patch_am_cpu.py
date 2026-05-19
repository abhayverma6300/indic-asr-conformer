#!/usr/bin/env python3
"""
patch_am_cpu.py — Strip hardcoded cuda:0 from am_model.pt so it runs on CPU.

The model was exported with torch.jit.trace on a CUDA machine.
Every tensor-creation call (torch.ones, torch.arange, …) inside the
conformer encoder's _create_masks function has:
    device=torch.device("cuda:0")
hard-wired into the serialized TorchScript Python code.
map_location="cpu" remaps *weights* but not these in-graph device literals.

This script:
  1. Opens am_model.pt as a zip archive
  2. Finds every .py code file
  3. Replaces all cuda:0 device references with cpu
  4. Writes the patched archive to am_model_cpu.pt

Usage:
    python scripts/patch_am_cpu.py
    python scripts/patch_am_cpu.py \
        --input  extracted_models_v3/am_model.pt \
        --output extracted_models_v3/am_model_cpu.pt
"""

import argparse
import re
import zipfile
from pathlib import Path

parser = argparse.ArgumentParser(description="Patch cuda:0 → cpu in TorchScript AM")
parser.add_argument("--input",  default="extracted_models/am_model.pt",
                    help="Source am_model.pt  (default: extracted_models/am_model.pt)")
parser.add_argument("--output", default="extracted_models/am_model_cpu.pt",
                    help="Output am_model_cpu.pt (default: extracted_models/am_model_cpu.pt)")
args = parser.parse_args()

SRC = Path(args.input)
DST = Path(args.output)

if not SRC.exists():
    raise FileNotFoundError(f"{SRC} not found. Run scripts/extract_models.sh first.")

print(f"Source : {SRC}  ({SRC.stat().st_size / 1e9:.2f} GB)")
print(f"Output : {DST}")
print("Scanning TorchScript zip …\n")


def patch_code(text: str) -> tuple[str, int]:
    """Replace all cuda:0 device references with cpu. Returns (patched_text, count)."""
    original = text
    # Explicit torch.device(...) form (most common in traced models)
    text = text.replace('torch.device("cuda:0")', 'torch.device("cpu")')
    text = text.replace("torch.device('cuda:0')", "torch.device('cpu')")
    # Bare string keyword-argument form: device="cuda:0"
    text = re.sub(r'(device\s*=\s*)"cuda:0"', r'\1"cpu"', text)
    text = re.sub(r"(device\s*=\s*)'cuda:0'", r"\1'cpu'", text)
    # Count how many replacements happened (rough)
    count = original.count('"cuda:0"') + original.count("'cuda:0'")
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

        # Preserve original compression type for every entry
        new_info = zipfile.ZipInfo(info.filename)
        new_info.compress_type = info.compress_type
        zout.writestr(new_info, raw)


if patched_files:
    print(f"Patched {len(patched_files)} code file(s), {total_patches} cuda reference(s):")
    for fname, n in patched_files:
        print(f"  {fname:<70s}  ({n} ref{'s' if n != 1 else ''})")
else:
    print("⚠️  No cuda:0 references found — check that SRC is the right file.")

out_size = DST.stat().st_size
print(f"\nOutput : {DST}  ({out_size / 1e9:.2f} GB)")
print("✅  Done.")
