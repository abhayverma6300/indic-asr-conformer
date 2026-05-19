#!/usr/bin/env python3
"""
transcribe.py — Transcribe one or more audio files with the Indic Conformer model.

Uses CPU-patched TorchScript models (no GPU/Triton required).
For GPU inference, use the Triton client instead.

Examples:
    # Transcribe a single Hindi file
    python scripts/transcribe.py audio/hindi_speech.wav

    # Specify language (default: hi)
    python scripts/transcribe.py audio/bengali.wav --language bn

    # With KenLM language model (better accuracy)
    python scripts/transcribe.py audio/hindi_speech.wav \
        --lm extracted_models/lm/indic_lm.bin

    # Transcribe a whole directory
    python scripts/transcribe.py audio/ --language hi --output results.jsonl

Supported languages:
    as  bn  brx  doi  gom  gu  hi  kn  ks  mai  ml  mr  mni
    ne  or  pa   sa   sat  sd  ta  te  ur
"""

import argparse
import json
import sys
import time
from pathlib import Path

# Default model paths (relative to project root)
DEFAULT_PREPROCESSOR = "extracted_models/preprocessor.pt"
DEFAULT_AM            = "extracted_models/am_model_cpu.pt"   # CPU-patched
DEFAULT_LM            = "extracted_models/lm/indic_lm.bin"

AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".opus"}


def collect_files(path: str) -> list[Path]:
    p = Path(path)
    if p.is_file():
        return [p]
    return sorted(f for f in p.rglob("*") if f.suffix.lower() in AUDIO_EXTS)


def main():
    parser = argparse.ArgumentParser(
        description="Indic Conformer ASR — CPU transcription",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("audio",
                        help="Audio file or directory to transcribe")
    parser.add_argument("--language", "-l", default="hi",
                        help="Language code (default: hi)")
    parser.add_argument("--preprocessor", default=DEFAULT_PREPROCESSOR,
                        help=f"preprocessor.pt path (default: {DEFAULT_PREPROCESSOR})")
    parser.add_argument("--am", default=DEFAULT_AM,
                        help=f"am_model_cpu.pt path (default: {DEFAULT_AM})")
    parser.add_argument("--lm", default=None,
                        help="KenLM .bin path for beam search (optional)")
    parser.add_argument("--output", "-o", default=None,
                        help="Write results to JSONL file")
    parser.add_argument("--no-lm", action="store_true",
                        help="Disable LM even if default LM file exists")
    args = parser.parse_args()

    # Auto-detect LM
    lm_path = None
    if not args.no_lm:
        if args.lm:
            lm_path = args.lm
        elif Path(DEFAULT_LM).exists():
            lm_path = DEFAULT_LM

    # Validate model files
    for label, path in [("preprocessor", args.preprocessor), ("AM", args.am)]:
        if not Path(path).exists():
            print(f"❌  {label} not found: {path}")
            if "cpu" in path:
                print("    → Run: python scripts/patch_am_cpu.py")
            sys.exit(1)

    files = collect_files(args.audio)
    if not files:
        print(f"❌  No audio files found at: {args.audio}")
        sys.exit(1)

    # Import inference
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from inference.cpu_infer import transcribe_torchscript, load_audio, TARGET_SR

    print(f"\n🎙️  Indic Conformer ASR  [TorchScript / CPU]")
    print(f"    Language    : {args.language}")
    print(f"    Files       : {len(files)}")
    print(f"    AM model    : {args.am}")
    print(f"    LM          : {lm_path or 'none (greedy)'}")
    print(f"    ⏱️  CPU inference — ~5–30s per second of audio\n")

    out_fh = open(args.output, "w", encoding="utf-8") if args.output else None
    total_audio_s = 0.0
    total_infer_s = 0.0

    for i, f in enumerate(files, 1):
        print(f"  [{i}/{len(files)}] {f.name}", end=" … ", flush=True)
        t0 = time.time()
        try:
            text = transcribe_torchscript(
                f, args.preprocessor, args.am, args.language, lm_path
            )
            elapsed = time.time() - t0
            audio = load_audio(f)
            dur = len(audio) / TARGET_SR
            rtf = elapsed / max(dur, 1e-6)
            total_audio_s += dur
            total_infer_s += elapsed
            result = {
                "file": str(f),
                "text": text,
                "language": args.language,
                "duration_s": round(dur, 2),
                "inference_s": round(elapsed, 2),
                "rtf": round(rtf, 3),
            }
            print(f"✅")
            print(f"    {text}")
            print(f"    RTF={rtf:.2f}x  ({dur:.1f}s audio in {elapsed:.1f}s)")
        except Exception as e:
            elapsed = time.time() - t0
            result = {"file": str(f), "text": None, "error": str(e),
                      "inference_s": round(elapsed, 2)}
            print(f"❌  {e}")

        if out_fh:
            out_fh.write(json.dumps(result, ensure_ascii=False) + "\n")
            out_fh.flush()

    if out_fh:
        out_fh.close()

    if len(files) > 1 and total_audio_s > 0:
        overall_rtf = total_infer_s / total_audio_s
        print(f"\n📊  Summary: {len(files)} files  |  "
              f"{total_audio_s:.1f}s audio  |  "
              f"{total_infer_s:.1f}s inference  |  "
              f"RTF={overall_rtf:.2f}x")

    if out_fh:
        print(f"💾  Results saved to: {args.output}")


if __name__ == "__main__":
    main()
