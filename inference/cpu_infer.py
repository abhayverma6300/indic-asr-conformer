"""
cpu_infer.py — TorchScript-based ASR inference for CPU, Apple MPS, and NVIDIA CUDA.

Despite the name this module handles all three PyTorch device backends.
The file is named 'cpu_infer' for historical reasons (it was the first non-Docker
inference path added to the project).

Two modes (auto-detected):

  Mode A — NeMo direct  (--nemo <path>)
    Loads the .nemo checkpoint with nemo_toolkit.
    Handles everything internally: preprocessor + Conformer AM + CTC decoder.
    No TensorRT or GPU needed, but NeMo is a large dependency.

  Mode B — TorchScript + pyctcdecode  (--preprocessor / --am)
    Loads extracted TorchScript models (preprocessor.pt + am_model.pt).
    Runs a Python CTC decoder (pyctcdecode + KenLM).
    Lightweight: only torch + pyctcdecode + kenlm.
    Supports cpu, mps, and cuda devices.

Device notes:
  cpu   — Use am_model_cpu.pt (patched by scripts/patch_am_cpu.py).
           Set OMP_NUM_THREADS or MKL_NUM_THREADS to tune thread count.
  mps   — Use am_model_mps.pt (patched by scripts/patch_am_mps.py).
           Falls back to am_model_cpu.pt if MPS is unavailable or op fails.
  cuda  — Use am_model_cuda.pt (fp16-exported) or am_model_cpu.pt.
           Runs forward pass in fp16 for ~2× throughput; logits cast to fp32
           before CTC decoding on CPU.

Usage:
    # Mode A — NeMo (any device, auto-detected)
    python inference/cpu_infer.py --audio speech.wav --language hi \\
        --nemo extracted_models/600m_trained_60epochs.nemo

    # Mode B — TorchScript on CPU
    python inference/cpu_infer.py --audio speech.wav --language hi \\
        --preprocessor extracted_models/preprocessor.pt \\
        --am extracted_models/am_model_cpu.pt \\
        --lm extracted_models/lm/indic_lm.bin

    # Mode B — TorchScript on CUDA
    python inference/cpu_infer.py --audio speech.wav --language hi \\
        --preprocessor extracted_models/preprocessor.pt \\
        --am extracted_models/am_model_cuda.pt \\
        --device cuda

    # Mode B — TorchScript on Apple MPS
    python inference/cpu_infer.py --audio speech.wav --language hi \\
        --preprocessor extracted_models/preprocessor.pt \\
        --am extracted_models/am_model_mps.pt \\
        --device mps

    # Batch directory
    python inference/cpu_infer.py --audio audio/ --language hi \\
        --nemo extracted_models/600m_trained_60epochs.nemo \\
        --output results.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

try:
    import soundfile as sf
except ImportError:
    raise SystemExit("soundfile not installed.  pip install soundfile")

# ─── constants ────────────────────────────────────────────────────────────────

TARGET_SR  = 16_000
AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".opus"}

# Vocabulary start indices within the 5633-token multilingual vocab.
# Each language occupies a 256-token slice: [start : start+256].
# Source: asr_decoder/3/model.py  →  vocab_start_index_map
VOCAB_START: dict[str, int] = {
    "as":  0,    "bn":  256,  "brx": 512,  "doi": 768,
    "gom": 1024, "gu":  1280, "hi":  1536, "kn":  1792,
    "ks":  2048, "mai": 2304, "ml":  2560, "mr":  2816,
    "mni": 3072, "ne":  3328, "or":  3584, "pa":  3840,
    "sa":  4096, "sat": 4352, "sd":  4608, "ta":  4864,
    "te":  5120, "ur":  5376,
}

# Per-language BPE vocabularies (256 tokens each).
# Full list lives in the Docker image at asr_decoder/3/model.py.
# Add more languages as needed — the pattern is: words that appear in
# decoded speech, encoded as SentencePiece BPE tokens with ▁ for word-start.
VOCABS: dict[str, list[str]] = {
    "hi": [
        '<unk>', '▁क', '▁स', '▁ह', '▁म', '▁प', 'ार', 'ने', 'ें', '▁ब',
        '▁के', '्र', '▁है', '▁ज', 'या', '▁द', '▁र', '▁व', '▁में', '▁ल',
        '▁अ', 'ों', '▁की', '▁न', '▁को', '▁ग', 'ान', '▁आ', 'र्', 'ता',
        '▁कि', '▁से', '▁इ', '▁भ', '▁उ', '▁का', '▁कर', '▁त', 'ना', '्य',
        '▁ने', '▁पर', 'िक', 'ला', '▁श', '▁औ', '▁च', '▁और', '▁प्र', '▁इस',
        'ही', 'स्', '▁ए', 'ाल', 'क्', 'हा', '▁हो', 'ड़', '▁हैं', '▁जा',
        '▁य', 'ित', '▁थ', 'वा', '▁भी', 'िया', 'ाम', 'िल', 'िए', 'ते',
        '▁ख', 'के', 'िय', '▁बा', 'ंग', '▁फ', '▁वि', 'हीं', 'त्र', '▁स्',
        'ेश', 'न्', 'कर', 'ती', '▁सा', 'री', 'ले', 'से', '▁रा', '▁एक',
        '▁लिए', 'रा', '▁नहीं', 'ारी', '▁सं', 'नी', 'गा', 'िस', '्या', 'ति',
        '▁ले', 'सी', '▁सम', '▁ट', 'ोग', 'ुर', '▁अप', '▁दे', 'िन', '▁रह',
        '▁ही', '▁हु', 'का', '▁ड', '▁किया', 'क्ष', 'ंद', '▁मु', 'वार', 'त्',
        'ाय', 'ुल', '▁नि', '▁कार', 'ली', '▁गया', 'ां', 'ियों', '▁पह', 'की',
        '्ट', '▁कहा', 'न्ह', 'िला', '▁घ', '▁था', '▁तो', '▁करने', '▁साथ',
        'कार', 'ास', 'मा', '▁सि', '▁उन्ह', '▁यह', '▁कु', '▁रहे', '्म', 'ंच',
        '▁उन', '▁बाद', 'रो', '▁पू', '▁लोग', 'ाह', '▁अध', 'ंड', 'गी', '▁सु',
        'भा', '▁दो', '▁छ', '▁राज', 'रे', '▁आप', 'कि', '▁उस', '▁दिया', 'ढ़',
        'भी', '▁अन', 'िर', '▁', 'ा', 'क', 'र', 'े', 'न', '्', 'ी', 'स',
        'ि', 'ं', 'ह', 'म', 'त', 'ल', 'ो', 'प', 'य', 'व', 'द', 'ज', 'ब',
        'ग', 'ै', 'ु', 'ट', 'श', 'ए', 'च', 'अ', 'ड', 'भ', 'ू', 'आ', 'इ',
        'थ', 'ख', 'ध', 'उ', 'फ', '़', 'ई', 'ष', 'औ', 'ण', 'ौ', 'छ', 'घ',
        'ॉ', 'ठ', 'ओ', 'ढ', 'ृ', 'झ', 'ऐ', 'ऑ', 'ँ', 'ञ', 'ऊ', 'ः', 'ऋ',
        'ॅ', 'ऩ', 'ऱ', 'ङ', 'ऎ', 'ळ', 'ॐ', '॰', 'ऍ', 'ऽ', 'ॢ', 'ॆ', 'ॊ',
        'ॠ', '॒', 'ॄ', '॔', 'ऄ', 'ऒ', 'ॽ', '॑', '॓', 'ऴ',
    ],
    # Add other language vocab lists here.
    # Pattern: extract the vocab slice from asr_decoder/3/model.py inside the
    # Docker image with:
    #   docker run --rm paperships/my_images:asr_multilingual_v3 \
    #       python -c "import model; print(model.VOCAB['bn'])"
}


# ─── audio helpers ────────────────────────────────────────────────────────────

def load_audio(path) -> np.ndarray:
    """
    Load an audio file → float32 mono ndarray at TARGET_SR (16 kHz).

    Codec chain:
      1. soundfile  — WAV, FLAC, OGG-FLAC (native libsndfile, fast)
      2. torchaudio — MP3, M4A, OPUS (requires ffmpeg on PATH)

    Resample chain:
      1. resampy    — high-quality sinc resampling (pip install resampy)
      2. torchaudio.functional.resample  — Kaiser resampling (no extra install)
    """
    path = str(path)
    audio: np.ndarray | None = None
    sr: int | None = None

    # 1. soundfile
    try:
        audio, sr = sf.read(path, dtype="float32", always_2d=False)
    except Exception:
        pass

    # 2. torchaudio (ffmpeg backend)
    if audio is None:
        try:
            import torch
            import torchaudio
            waveform, sr = torchaudio.load(path)        # [C, T]
            audio = waveform.mean(dim=0).numpy()        # mono float32
        except Exception as e:
            raise RuntimeError(
                f"Cannot read '{path}'.\n"
                "  • For WAV/FLAC: pip install soundfile\n"
                "  • For MP3/M4A:  brew install ffmpeg  (macOS)\n"
                f"  torchaudio error: {e}"
            )

    # Stereo → mono
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    # Resample
    if sr != TARGET_SR:
        try:
            import resampy
            audio = resampy.resample(audio, sr, TARGET_SR)
        except ImportError:
            try:
                import torch
                import torchaudio
                t = torch.from_numpy(audio).unsqueeze(0)
                audio = torchaudio.functional.resample(
                    t, sr, TARGET_SR
                ).squeeze(0).numpy()
            except Exception:
                print(
                    f"  ⚠️  SR={sr}≠{TARGET_SR} and resampling unavailable.\n"
                    "      pip install resampy  for correct results."
                )

    return audio.astype(np.float32)


# ─── device selection ─────────────────────────────────────────────────────────

def best_device() -> str:
    """
    Return the fastest available PyTorch device without loading models.
    Priority: cuda > mps > cpu.
    """
    try:
        import torch
    except ImportError:
        return "cpu"

    if torch.cuda.is_available():
        return "cuda"
    try:
        if torch.backends.mps.is_available() and torch.backends.mps.is_built():
            return "mps"
    except AttributeError:
        pass
    return "cpu"


# Keep old name for backwards compat with scripts that import it
_best_device = best_device


# ─── Mode A: NeMo direct ──────────────────────────────────────────────────────

_nemo_model = None   # module-level cache (single process)


def load_nemo(nemo_path: str, device: str = "cpu"):
    """
    Load a .nemo checkpoint and cache it in the module.
    Tries multiple NeMo model classes in priority order.

    Args:
        nemo_path: Path to the .nemo file.
        device:    PyTorch device string ("cpu", "cuda", "mps").

    Returns:
        The loaded NeMo model in eval mode.
    """
    global _nemo_model
    if _nemo_model is not None:
        return _nemo_model

    print(f"📦  Loading NeMo model: {nemo_path}  (device={device})")
    print("    First load on CPU may take 30–60 s …")

    try:
        import nemo.collections.asr as nemo_asr
        import torch
    except ImportError:
        raise SystemExit(
            "NeMo not installed.\n"
            "  pip install nemo_toolkit[asr]"
        )

    # NeMo's restore_from map_location doesn't accept 'mps'; load to CPU first.
    map_loc = "cpu" if device == "mps" else device

    classes = [
        nemo_asr.models.EncDecCTCModelBPE,
        nemo_asr.models.EncDecCTCModel,
        nemo_asr.models.EncDecRNNTBPEModel,
        nemo_asr.models.EncDecRNNTModel,
    ]
    t0 = time.time()
    for cls in classes:
        try:
            model = cls.restore_from(nemo_path, map_location=map_loc)
            model.eval()
            print(f"    ✅  {cls.__name__}  ({time.time()-t0:.0f}s)")

            # Move to target device
            if device == "cuda" and torch.cuda.is_available():
                model = model.cuda()
            elif device == "mps":
                try:
                    model = model.to("mps")
                except Exception as e:
                    print(f"    ⚠️  MPS move failed ({e}), staying on CPU")

            _nemo_model = model
            return model
        except Exception:
            continue

    raise RuntimeError(
        "Could not load .nemo file with any known model class.\n"
        "  Run: python scripts/inspect_nemo.py <path.nemo>  to inspect the type."
    )


def transcribe_nemo(audio_path, nemo_path: str, language: str = "hi",
                    device: str | None = None) -> str:
    """
    Transcribe one audio file using NeMo.

    Args:
        audio_path: Path to the audio file.
        nemo_path:  Path to the .nemo checkpoint.
        language:   Language ISO code (passed via LANG_ID if the model supports it).
        device:     Device to run on ("cpu", "cuda", "mps"); auto-detected if None.

    Returns:
        Transcript string.
    """
    import torch
    if device is None:
        device = best_device()

    model = load_nemo(nemo_path, device)
    with torch.no_grad():
        results = model.transcribe([str(audio_path)])

    if isinstance(results, (list, tuple)):
        text = results[0]
        if hasattr(text, "text"):
            text = text.text
        return str(text)
    return str(results)


# ─── Mode B: TorchScript + pyctcdecode ───────────────────────────────────────

_ts_preprocessor = None  # module-level cache
_ts_am           = None
_ts_am_device    = None  # actual device the AM ended up on after fallback
_ctc_decoder_cache: dict = {}  # (language, lm_path) → BeamSearchDecoderCTC


def load_torchscript(
    preprocessor_pt: str,
    am_pt: str,
    device: str | None = None,
):
    """
    Load TorchScript models (preprocessor + AM) and cache them.

    Args:
        preprocessor_pt: Path to preprocessor.pt
        am_pt:           Path to am_model_*.pt
        device:          "cpu" | "mps" | "cuda" | None (auto-detect)

    Returns:
        (preprocessor, am) — both in eval mode on *device*.

    Device behaviour:
        cpu  — both models on CPU
        mps  — preprocessor on CPU (safer), AM on MPS with CPU fallback
        cuda — both models on CUDA; caller may convert AM to fp16 for speed
    """
    global _ts_preprocessor, _ts_am, _ts_am_device
    import torch

    if device is None:
        device = best_device()

    if _ts_preprocessor is None:
        print(f"📦  Loading preprocessor from {preprocessor_pt} …")
        t0 = time.time()
        # Preprocessor always on CPU — it does STFT/mel which is device-agnostic
        # but some ops may not be supported on MPS/CUDA in older torch versions.
        _ts_preprocessor = torch.jit.load(preprocessor_pt, map_location="cpu")
        _ts_preprocessor.eval()
        print(f"    ✅  preprocessor  ({time.time()-t0:.1f}s)")

    if _ts_am is None:
        actual_device = device
        print(f"📦  Loading AM from {am_pt}  (device={device}) …")
        t0 = time.time()
        try:
            _ts_am = torch.jit.load(am_pt, map_location=device)
            _ts_am.eval()

            # ── MPS probe ───────────────────────────────────────────────────
            # patch_am_mps.py only text-patches device strings; it does NOT
            # move the baked-in TorchScript CONSTANTS (weight tensors) to MPS.
            # torch.jit.load with map_location="mps" also fails to move those
            # frozen constants in some PyTorch versions. We detect this early
            # with a tiny dummy forward so we don't get silent 0% WER later.
            if device == "mps":
                try:
                    dummy   = torch.zeros(1, 1, 80, device="mps")
                    dummy_l = torch.tensor([1], dtype=torch.int32, device="mps")
                    with torch.no_grad():
                        _ts_am(dummy, dummy_l)
                except Exception as probe_err:
                    print(f"    ⚠️  MPS forward probe failed: {probe_err}")
                    print(f"    ⚠️  TorchScript CONSTANTS are on CPU; falling back to CPU …")
                    _ts_am = torch.jit.load(am_pt, map_location="cpu")
                    _ts_am.eval()
                    actual_device = "cpu"

            print(f"    ✅  AM  ({time.time()-t0:.0f}s)  [{actual_device.upper()}]")

        except Exception as e:
            if device != "cpu":
                print(f"    ⚠️  Load on {device} failed ({e}), falling back to CPU …")
                _ts_am = torch.jit.load(am_pt, map_location="cpu")
                _ts_am.eval()
                actual_device = "cpu"
                print(f"    ✅  AM  ({time.time()-t0:.0f}s)  [CPU  (fallback)]")
            else:
                raise

        _ts_am_device = actual_device

    return _ts_preprocessor, _ts_am


def _build_ctc_decoder(language: str, lm_path: str | None):
    """
    Build (or return cached) pyctcdecode CTC decoder for *language*.

    The decoder is cached in _ctc_decoder_cache keyed by (language, lm_path)
    so it is built only once per process even when called in a tight eval loop.

    Returns:
        (decoder, vocab_start) or (None, vocab_start) if vocab unavailable.
    """
    global _ctc_decoder_cache
    cache_key = (language, lm_path)
    if cache_key in _ctc_decoder_cache:
        return _ctc_decoder_cache[cache_key]

    try:
        from pyctcdecode import build_ctcdecoder
    except ImportError:
        raise SystemExit("pip install pyctcdecode kenlm")

    vocab_start = VOCAB_START.get(language, 1536)
    full_vocab  = VOCABS.get(language)

    if full_vocab is None:
        print(f"  ⚠️  No vocab for '{language}' in VOCABS dict.  Using greedy decode.")
        return None, vocab_start

    # Remove <s> — pyctcdecode doesn't expect it in the label list
    full_vocab = [v for v in full_vocab if v != "<s>"]

    # Load unigrams from a companion word-list file if it exists.
    # The unigrams list MUST be actual Hindi words (e.g. "करना", "मैं", "आज"),
    # NOT BPE subword pieces.  Passing BPE pieces as unigrams causes pyctcdecode
    # to hit the DEFAULT_UNK_LOGP_OFFSET = -10.0 penalty on every assembled
    # word, making WER much worse.  So we only pass unigrams when we have a
    # real word list, and fall back to None otherwise (pyctcdecode will auto-
    # detect from an .arpa file, or use no unigram filter for .bin).
    unigrams = None
    if lm_path:
        unigrams_path = Path(lm_path).with_name("unigrams.txt")
        if unigrams_path.exists():
            with open(unigrams_path, encoding="utf-8") as f:
                unigrams = [line.strip() for line in f if line.strip()]
            print(f"    📖  Loaded {len(unigrams):,} unigrams from {unigrams_path.name}")

    # pyctcdecode 0.5.x uses kenlm_model_path (not kenlm_model)
    if lm_path and Path(lm_path).exists():
        decoder = build_ctcdecoder(
            full_vocab,
            kenlm_model_path=lm_path,   # pyctcdecode ≥ 0.4 parameter name
            alpha=0.3,   # tuned on kathbath+fleurs+mucs (tune_lm_params_hindi.py)
            beta=1.0,
            unigrams=unigrams,
        )
        lm_label = Path(lm_path).name
        uni_label = f"  {len(unigrams):,} unigrams" if unigrams else "  no unigrams"
        print(f"    ✅  CTC decoder  [KenLM: {lm_label}  α=0.5  β=1.5{uni_label}]")
    else:
        decoder = build_ctcdecoder(full_vocab)
        print("    ✅  CTC decoder  [beam search, no LM]")

    result = (decoder, vocab_start)
    _ctc_decoder_cache[cache_key] = result
    return result


def _logits_for_language(logprobs, language: str):
    """
    Slice the full [1, T′, 5633] log-prob tensor to the 257-token
    per-language view: [vocab_start : vocab_start+256] + [blank].

    Args:
        logprobs: torch.Tensor of shape [1, T′, 5633]
        language: language ISO code

    Returns:
        torch.Tensor of shape [1, T′, 257]
    """
    import torch
    vs = VOCAB_START.get(language, 1536)
    return torch.cat([logprobs[:, :, vs:vs + 256], logprobs[:, :, -1:]], dim=-1)


def _greedy_decode(logits_l, language: str) -> str:
    """
    Fast CTC greedy argmax decode (no beam search, no LM).

    Args:
        logits_l: torch.Tensor of shape [1, T′, 257]  (language-sliced)
        language: language ISO code (used to look up VOCABS)

    Returns:
        Decoded transcript string.
    """
    vocab = VOCABS.get(language, [])
    blank = logits_l.shape[-1] - 1     # last token is the CTC blank
    best  = logits_l[0].argmax(-1).tolist()

    chars: list[str] = []
    prev = -1
    for idx in best:
        if idx != blank and idx != prev and idx < len(vocab):
            c = vocab[idx]
            if c not in ("<unk>", "<s>"):
                chars.append(c)
        prev = idx

    return "".join(chars).replace("▁", " ").strip()


def _run_am(
    audio_path,
    preprocessor_pt: str,
    am_pt: str,
    device: str | None = None,
) -> "torch.Tensor":  # type: ignore[name-defined]
    """
    Run preprocessor + AM forward pass.

    Returns:
        logprobs: torch.Tensor of shape [1, T′, 5633] on CPU fp32.
    """
    import torch
    if device is None:
        device = best_device()

    preprocessor, am = load_torchscript(preprocessor_pt, am_pt, device=device)
    # Use the device the AM actually landed on (may differ from requested if MPS
    # fell back to CPU due to TorchScript CONSTANTS device mismatch).
    am_device = _ts_am_device or device

    audio    = load_audio(audio_path)
    audio_t  = torch.from_numpy(audio).unsqueeze(0)           # [1, T]
    length_t = torch.tensor([audio.shape[0]], dtype=torch.int32)

    # Preprocessor runs on CPU
    with torch.no_grad():
        features, feat_len = preprocessor(audio_t, length_t)  # features on CPU

    # Move features to AM's actual device
    features = features.to(am_device)
    feat_len = feat_len.to(am_device)

    # Optional fp16 on CUDA
    if am_device == "cuda":
        try:
            am_fp16 = am.half()
            with torch.no_grad():
                logprobs = am_fp16(features.half(), feat_len.int())
        except Exception:
            with torch.no_grad():
                logprobs = am(features, feat_len.int())
    else:
        with torch.no_grad():
            logprobs = am(features, feat_len.int())

    if isinstance(logprobs, (list, tuple)):
        logprobs = logprobs[0]

    return logprobs.float().cpu()   # always return fp32 on CPU


def transcribe_torchscript(
    audio_path,
    preprocessor_pt: str,
    am_pt: str,
    language: str = "hi",
    lm_path: str | None = None,
    decode_mode: str = "beam_lm",
    device: str | None = None,
):
    """
    Transcribe one audio file using TorchScript models.

    Args:
        audio_path:     Path to audio file.
        preprocessor_pt: Path to preprocessor.pt
        am_pt:           Path to am_model_*.pt
        language:        Language ISO code.
        lm_path:         Path to KenLM .bin file (optional).
        decode_mode:     "greedy"   — fast argmax, no LM
                         "beam_lm"  — pyctcdecode beam search + KenLM
                         "both"     — returns (greedy_text, lm_text) tuple
        device:          "cpu" | "mps" | "cuda" | None (auto-detect)

    Returns:
        str (decode_mode="greedy"|"beam_lm") or (str, str) (decode_mode="both").
    """
    if device is None:
        device = best_device()

    logprobs = _run_am(audio_path, preprocessor_pt, am_pt, device=device)
    logits_l = _logits_for_language(logprobs, language)

    greedy_text = _greedy_decode(logits_l, language)

    if decode_mode == "greedy":
        return greedy_text

    # Beam + LM decode
    decoder, _ = _build_ctc_decoder(language, lm_path)

    if decoder is not None:
        lm_text = decoder.decode(
            logits_l[0].numpy(), beam_width=128, beam_prune_logp=-15.0
        )
    else:
        lm_text = greedy_text   # fall back to greedy if decoder unavailable

    if decode_mode == "both":
        return greedy_text, lm_text
    return lm_text   # decode_mode == "beam_lm"


# ─── CLI ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Indic Conformer ASR — TorchScript / NeMo inference\n"
            "(CPU, Apple MPS, NVIDIA CUDA)  — no Triton server needed"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--audio",    required=True,
                        help="Audio file or directory")
    parser.add_argument("--language", default="hi",
                        choices=list(VOCAB_START.keys()),
                        help="Language ISO code (default: hi)")
    parser.add_argument("--output",   default=None,
                        help="Write results to JSONL file")
    parser.add_argument("--device",   default=None,
                        choices=["cpu", "mps", "cuda"],
                        help="PyTorch device (default: auto-detected)")

    # Mode A — NeMo
    nm = parser.add_argument_group("Mode A — NeMo  (--nemo)")
    nm.add_argument("--nemo", default=None,
                    help="Path to .nemo checkpoint")

    # Mode B — TorchScript
    ts = parser.add_argument_group("Mode B — TorchScript  (--preprocessor + --am)")
    ts.add_argument("--preprocessor", default=None,
                    help="Path to preprocessor.pt")
    ts.add_argument("--am",           default=None,
                    help="Path to am_model_*.pt")
    ts.add_argument("--lm",           default=None,
                    help="Path to KenLM .bin file (optional)")
    ts.add_argument("--decode-mode",  default="beam_lm",
                    choices=["greedy", "beam_lm", "both"],
                    help="CTC decoding mode (default: beam_lm)")

    args = parser.parse_args()

    # Determine mode
    if args.nemo:
        mode = "nemo"
    elif args.preprocessor and args.am:
        mode = "torchscript"
    else:
        parser.error(
            "Specify either  --nemo <path>  (Mode A)\n"
            "or  --preprocessor <pt> --am <pt>  (Mode B)"
        )

    device = args.device or best_device()

    audio_path = Path(args.audio)
    files = (
        [audio_path] if audio_path.is_file()
        else sorted(p for p in audio_path.rglob("*")
                    if p.suffix.lower() in AUDIO_EXTS)
    )
    if not files:
        print(f"❌  No audio files found at: {args.audio}")
        sys.exit(1)

    print(f"\n🎙️  Indic Conformer — {mode.upper()} mode  [device={device}]")
    print(f"    Language : {args.language}  |  Files : {len(files)}")
    if device == "cpu":
        print("    ⚠️  CPU inference — expect 5–30× real-time")
    print()

    out_fh = open(args.output, "w", encoding="utf-8") if args.output else None

    total_audio_s = 0.0
    total_infer_s = 0.0

    for i, f in enumerate(files, 1):
        print(f"  [{i}/{len(files)}] {f.name} …", end=" ", flush=True)
        t0 = time.time()
        try:
            if mode == "nemo":
                text = transcribe_nemo(f, args.nemo, args.language, device)
            else:
                result_text = transcribe_torchscript(
                    f, args.preprocessor, args.am,
                    args.language, args.lm,
                    decode_mode=args.decode_mode,
                    device=device,
                )
                if args.decode_mode == "both":
                    greedy, lm = result_text
                    text = lm   # use LM result as primary
                    print(f"\n    greedy: {greedy}")
                    print(f"    lm    : {lm}")
                else:
                    text = result_text

            elapsed   = time.time() - t0
            audio_dur = len(load_audio(f)) / TARGET_SR
            rtf       = elapsed / max(audio_dur, 1e-6)
            total_audio_s += audio_dur
            total_infer_s += elapsed

            result = {
                "file": str(f), "text": text, "language": args.language,
                "backend": f"{mode}/{device}",
                "duration_s":   round(audio_dur, 2),
                "inference_s":  round(elapsed, 3),
                "rtf":          round(rtf, 3),
            }
            print(f"✅")
            print(f"    {text}")
            print(f"    RTF={rtf:.2f}×  ({audio_dur:.1f}s audio in {elapsed:.1f}s)")

        except Exception as e:
            elapsed = time.time() - t0
            result = {
                "file": str(f), "text": None, "error": str(e),
                "backend": f"{mode}/{device}", "inference_s": round(elapsed, 3),
            }
            print(f"❌  {e}")

        if out_fh:
            out_fh.write(json.dumps(result, ensure_ascii=False) + "\n")
            out_fh.flush()
        elif result.get("text") is not None and args.decode_mode != "both":
            pass   # already printed above

    if out_fh:
        out_fh.close()

    if len(files) > 1 and total_audio_s > 0:
        rtf = total_infer_s / total_audio_s
        print(
            f"\n📊  {len(files)} files  |  {total_audio_s:.1f}s audio  "
            f"|  {total_infer_s:.1f}s inference  |  RTF={rtf:.2f}×"
        )

    if args.output:
        print(f"💾  Saved: {args.output}")


if __name__ == "__main__":
    main()
