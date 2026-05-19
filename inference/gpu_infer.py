"""
gpu_infer.py — CUDA GPU inference for the Indic Conformer ASR model.

Requires:
  - NVIDIA GPU with CUDA
  - am_model.pt  (original TorchScript model — CUDA device literals baked in)
  - preprocessor.pt
  - optionally: indic_lm.bin (KenLM binary)

The original am_model.pt was traced on CUDA and runs fastest on GPU.
Do NOT use am_model_cpu.pt here — its device literals have been patched to CPU.

If you only have am_model_cpu.pt, re-extract am_model.pt from the Docker image:
    docker run --rm -v $(pwd)/extracted_models:/out paperships/my_images:v2 \
        cp /opt/tritonserver/model_repository/asr_am/1/model.pt /out/am_model.pt

Usage:
    python inference/gpu_infer.py --audio speech.wav --language hi \
        --preprocessor extracted_models/preprocessor.pt \
        --am extracted_models/am_model.pt \
        --lm extracted_models/lm/indic_lm.bin
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    import soundfile as sf
except ImportError:
    raise SystemExit("pip install soundfile")

TARGET_SR = 16000
AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}

from inference.cpu_infer import (
    VOCAB_START, VOCABS,
    load_audio,
    _build_ctc_decoder,
    _logits_for_language,
    _greedy_decode,
)


# ── Model loading ─────────────────────────────────────────────────────────────

_cache: dict = {}


def load_models(preprocessor_pt: str, am_pt: str):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError(
            "No CUDA GPU detected. Use cpu_infer.py for CPU/MPS inference."
        )
    device = "cuda"
    if "pre" not in _cache:
        print("  Loading preprocessor on CPU (mel extraction is CPU-only) ...")
        _cache["pre"] = torch.jit.load(preprocessor_pt, map_location="cpu")
        _cache["pre"].eval()
        print("  Preprocessor loaded.")
    if "am" not in _cache:
        print("  Loading AM model on CUDA ...")
        t0 = time.time()
        _cache["am"] = torch.jit.load(am_pt, map_location=device)
        _cache["am"].eval()
        print("  AM loaded in {:.0f}s  [{}]".format(time.time() - t0, device.upper()))
    return _cache["pre"], _cache["am"]


# ── Inference ─────────────────────────────────────────────────────────────────

def transcribe_gpu(
    audio_path,
    preprocessor_pt: str,
    am_pt: str,
    language: str = "hi",
    lm_path: str | None = None,
    decode_mode: str = "both",
):
    """
    Transcribe one audio file on CUDA GPU.

    decode_mode:
      "greedy"   — fast argmax, no LM
      "beam_lm"  — pyctcdecode + KenLM beam search
      "both"     — returns (greedy_text, lm_text)
    """
    import torch

    pre, am = load_models(preprocessor_pt, am_pt)

    audio = load_audio(audio_path)
    audio_t = torch.from_numpy(audio).unsqueeze(0)          # [1, T] on CPU
    length_t = torch.tensor([audio.shape[0]], dtype=torch.int32)

    with torch.no_grad():
        # Preprocessor runs on CPU (mel extraction)
        feats, feat_len = pre(audio_t, length_t)             # [1, 80, T']
        # AM runs on GPU
        feats_gpu = feats.cuda()
        logprobs = am(feats_gpu, feat_len.int().cuda())      # [1, T', 5633]
        logprobs = logprobs.cpu()

    if isinstance(logprobs, (list, tuple)):
        logprobs = logprobs[0]

    logits_l = _logits_for_language(logprobs, language)
    greedy_text = _greedy_decode(logits_l, language)

    if decode_mode == "greedy":
        return greedy_text

    decoder, _ = _build_ctc_decoder(language, lm_path)
    if decoder is not None:
        lm_text = decoder.decode(logits_l[0].numpy(), beam_width=128, beam_prune_logp=-15.0)
    else:
        lm_text = greedy_text

    if decode_mode == "both":
        return greedy_text, lm_text
    return lm_text


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Indic Conformer — CUDA GPU inference")
    parser.add_argument("--audio",        required=True, help="Audio file or directory")
    parser.add_argument("--language",     default="hi", choices=list(VOCAB_START.keys()))
    parser.add_argument("--preprocessor", default="extracted_models/preprocessor.pt")
    parser.add_argument("--am",           default="extracted_models/am_model.pt",
                        help="Path to am_model.pt (CUDA version, NOT am_model_cpu.pt)")
    parser.add_argument("--lm",           default="extracted_models/lm/indic_lm.bin")
    parser.add_argument("--output",       default=None)
    args = parser.parse_args()

    import torch
    if not torch.cuda.is_available():
        print("No CUDA GPU found. Run cpu_infer.py instead (supports CPU + Apple MPS).")
        sys.exit(1)

    gpu_name = torch.cuda.get_device_name(0)
    print("\n  Indic Conformer GPU inference  [{}]".format(gpu_name))
    print("  Language: {}".format(args.language))

    audio_path = Path(args.audio)
    files = ([audio_path] if audio_path.is_file()
             else sorted(p for p in audio_path.rglob("*") if p.suffix.lower() in AUDIO_EXTS))
    if not files:
        print("No audio files found"); sys.exit(1)

    out_fh = open(args.output, "w") if args.output else None

    for i, f in enumerate(files, 1):
        print("  [{}/{}] {} ...".format(i, len(files), f.name), end=" ", flush=True)
        t0 = time.time()
        try:
            greedy, lm = transcribe_gpu(
                f, args.preprocessor, args.am, args.language, args.lm, decode_mode="both"
            )
            elapsed = time.time() - t0
            dur = len(load_audio(f)) / TARGET_SR
            rtf = elapsed / max(dur, 1e-6)
            print("RTF={:.3f}".format(rtf))
            print("    greedy: {}".format(greedy[:100]))
            print("    lm:     {}".format(lm[:100]))
            result = {"file": str(f), "greedy": greedy, "lm": lm,
                      "duration_s": round(dur, 2), "rtf": round(rtf, 3)}
        except Exception as e:
            print("ERROR: {}".format(e))
            result = {"file": str(f), "error": str(e)}

        if out_fh:
            out_fh.write(json.dumps(result, ensure_ascii=False) + "\n")

    if out_fh:
        out_fh.close()
        print("Saved: {}".format(args.output))


if __name__ == "__main__":
    main()
