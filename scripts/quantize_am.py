"""
quantize_am.py — Reduce AM model size via fp16 or dynamic int8 quantization.

Results (approximate for the 2.4 GB Conformer AM):
  fp16  →  ~1.2 GB   (half precision — fastest, minimal accuracy loss)
  int8  →  ~0.65 GB  (dynamic int8  — slower on CPU, good for RAM-constrained machines)

fp16 notes:
  • Fastest to produce; load with torch.jit.load + .half()
  • Works best on CUDA and MPS
  • On CPU, fp16 arithmetic is emulated — no speed gain on x86, slight gain on ARM

int8 notes:
  • torch.quantization.quantize_dynamic works on Linear layers only
  • Conformer has many Conv layers that stay in fp32 — real saving is ~40–50%, not 75%
  • Accuracy should be within 1–2% WER of fp32

Usage:
    # fp16 — recommended for GPU/MPS
    python scripts/quantize_am.py --input extracted_models/am_model_cpu.pt \
        --output extracted_models/am_model_fp16.pt --mode fp16

    # int8 — recommended for CPU-only machines with limited RAM
    python scripts/quantize_am.py --input extracted_models/am_model_cpu.pt \
        --output extracted_models/am_model_int8.pt --mode int8

    # Check size and dtype of any .pt file
    python scripts/quantize_am.py --inspect extracted_models/am_model_cpu.pt
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path


def inspect_model(path: str) -> None:
    """Print parameter count, dtype breakdown, and estimated memory."""
    import torch

    print(f"\n🔍  Inspecting: {path}")
    print(f"    File size : {Path(path).stat().st_size / 1e6:.0f} MB\n")

    model = torch.jit.load(path, map_location="cpu")
    model.eval()

    dtype_bytes: dict[str, int]  = {}
    dtype_params: dict[str, int] = {}

    for name, param in model.named_parameters():
        dt   = str(param.dtype)
        numel = param.numel()
        nbytes = numel * param.element_size()
        dtype_params[dt]  = dtype_params.get(dt, 0)  + numel
        dtype_bytes[dt]   = dtype_bytes.get(dt, 0)   + nbytes

    total_params = sum(dtype_params.values())
    total_bytes  = sum(dtype_bytes.values())

    print(f"  Total parameters : {total_params:,}")
    print(f"  In-memory size   : {total_bytes / 1e6:.0f} MB\n")
    print("  Dtype breakdown:")
    for dt in sorted(dtype_bytes):
        p = dtype_params[dt]
        b = dtype_bytes[dt]
        print(f"    {dt:<20}  {p:>12,} params  ({b/1e6:>7.0f} MB)")
    print()


def to_fp16(input_path: str, output_path: str) -> None:
    """
    Convert all fp32 parameters to fp16 and re-save as TorchScript.

    The saved file is a standard .pt that can be loaded with:
        model = torch.jit.load(path, map_location='cuda').half()
    Or simply:
        model = torch.jit.load(path)   # already in fp16
    """
    import torch

    in_size  = Path(input_path).stat().st_size / 1e6
    print(f"\n📦  Loading  {input_path}  ({in_size:.0f} MB) ...")
    t0    = time.time()
    model = torch.jit.load(input_path, map_location="cpu")
    model.eval()
    print(f"    Loaded in {time.time()-t0:.0f}s")

    print("⚙️   Converting to fp16 ...")
    t0 = time.time()

    # Convert all float32 parameters and buffers to float16
    model = model.half()

    print(f"    Converted in {time.time()-t0:.1f}s")
    print(f"💾  Saving to {output_path} ...")
    t0 = time.time()
    torch.jit.save(model, output_path)
    out_size = Path(output_path).stat().st_size / 1e6
    print(f"    Saved in {time.time()-t0:.0f}s")
    print(f"\n✅  Done:  {in_size:.0f} MB  →  {out_size:.0f} MB  ({100*(1-out_size/in_size):.0f}% smaller)")
    print(f"\n   Load with:")
    print(f"     model = torch.jit.load('{output_path}', map_location='cuda')  # or 'mps'")
    print(f"     model.eval()")
    print(f"     # Forward pass: pass audio_t.half() when using fp16 model on CUDA")


def to_int8(input_path: str, output_path: str) -> None:
    """
    Apply dynamic int8 quantization to Linear layers.

    Note: TorchScript models cannot be quantized directly via
    torch.quantization.quantize_dynamic because the graph is frozen.
    This function loads the model, applies dynamic quantization to the
    underlying module (if accessible), then re-traces and saves.

    If the TorchScript graph is fully frozen (no Python module access),
    we fall back to saving the fp16 version with a warning.
    """
    import torch

    in_size  = Path(input_path).stat().st_size / 1e6
    print(f"\n📦  Loading  {input_path}  ({in_size:.0f} MB) ...")
    t0    = time.time()
    model = torch.jit.load(input_path, map_location="cpu")
    model.eval()
    print(f"    Loaded in {time.time()-t0:.0f}s")

    print("⚙️   Attempting dynamic int8 quantization on Linear layers ...")
    try:
        quantized = torch.quantization.quantize_dynamic(
            model,
            {torch.nn.Linear},
            dtype=torch.qint8,
        )
        print(f"💾  Saving quantized model to {output_path} ...")
        t0 = time.time()
        torch.jit.save(torch.jit.script(quantized), output_path)
        out_size = Path(output_path).stat().st_size / 1e6
        print(f"    Saved in {time.time()-t0:.0f}s")
        print(f"\n✅  Done:  {in_size:.0f} MB  →  {out_size:.0f} MB  ({100*(1-out_size/in_size):.0f}% smaller)")
    except Exception as e:
        print(f"  ⚠️  int8 quantization failed: {e}")
        print("  TorchScript frozen graphs cannot always be directly quantized.")
        print("  Falling back to fp16 instead (still ~50% saving) ...")
        fp16_path = output_path.replace("int8", "fp16").replace(".pt", "_fp16.pt")
        to_fp16(input_path, fp16_path)

    print()
    print("  Load with:")
    print(f"    model = torch.jit.load('{output_path}', map_location='cpu')")
    print(f"    model.eval()")
    print("  Note: int8 models run on CPU only (no MPS/CUDA support for qint8).")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Indic Conformer AM — fp16 / int8 quantization",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--input",   default="extracted_models/am_model_cpu.pt",
                        help="Input .pt file  (default: am_model_cpu.pt)")
    parser.add_argument("--output",  default=None,
                        help="Output .pt path  (auto-named if omitted)")
    parser.add_argument("--mode",    default="fp16", choices=["fp16", "int8"],
                        help="Quantization mode  (default: fp16)")
    parser.add_argument("--inspect", default=None, metavar="PATH",
                        help="Inspect a .pt file and exit")
    args = parser.parse_args()

    try:
        import torch
    except ImportError:
        raise SystemExit("torch not installed.  pip install torch")

    if args.inspect:
        inspect_model(args.inspect)
        return

    if not Path(args.input).exists():
        print(f"❌  Input not found: {args.input}")
        sys.exit(1)

    # Auto-name output
    if args.output is None:
        stem = Path(args.input).stem
        suffix = ".pt"
        args.output = str(Path(args.input).parent / f"{stem}_{args.mode}{suffix}")

    if args.mode == "fp16":
        to_fp16(args.input, args.output)
    else:
        to_int8(args.input, args.output)


if __name__ == "__main__":
    main()
