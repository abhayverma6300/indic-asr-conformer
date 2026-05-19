"""
eval_cpu.py — Run all benchmarks using CPU inference (no GPU/Triton needed).

Uses cpu_infer.py under the hood. Automatically picks NeMo or TorchScript mode.

Usage:
    # NeMo mode (recommended — handles everything internally)
    python evaluation/eval_cpu.py \
        --nemo extracted_models/600m_trained_60epochs.nemo \
        --dataset fleurs --language hi

    # TorchScript mode (lighter deps)
    python evaluation/eval_cpu.py \
        --preprocessor extracted_models/preprocessor.pt \
        --am extracted_models/am_model.pt \
        --lm extracted_models/lm/indic_lm.bin \
        --dataset fleurs --language hi

    # Quick smoke test (50 samples)
    python evaluation/eval_cpu.py \
        --nemo extracted_models/600m_trained_60epochs.nemo \
        --dataset fleurs --language hi --max-samples 50
"""

import argparse
import json
import sys
import time
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from evaluation.compute_metrics import compute_wer, compute_cer, EvalResult, print_results_table

try:
    import soundfile as sf
except ImportError:
    raise SystemExit("pip install soundfile")

TARGET_SR = 16000


# ── Lazy-load model (once per process) ───────────────────────────────────────

_model_cache = {}

def get_nemo_model(nemo_path: str):
    if "nemo" not in _model_cache:
        import torch
        import nemo.collections.asr as nemo_asr

        print(f"\n📦  Loading NeMo model (CPU) ...")
        for cls in [nemo_asr.models.EncDecCTCModelBPE,
                    nemo_asr.models.EncDecCTCModel,
                    nemo_asr.models.EncDecRNNTBPEModel]:
            try:
                m = cls.restore_from(nemo_path, map_location="cpu")
                m.eval()
                _model_cache["nemo"] = m
                print(f"    ✅  {cls.__name__}")
                break
            except Exception:
                continue
        if "nemo" not in _model_cache:
            raise RuntimeError("Could not load .nemo with any known NeMo class")
    return _model_cache["nemo"]


def get_ts_models(preprocessor_pt: str, am_pt: str):
    import torch
    if "ts_pre" not in _model_cache:
        _model_cache["ts_pre"] = torch.jit.load(preprocessor_pt, map_location="cpu")
        _model_cache["ts_pre"].eval()
    if "ts_am" not in _model_cache:
        _model_cache["ts_am"] = torch.jit.load(am_pt, map_location="cpu")
        _model_cache["ts_am"].eval()
    return _model_cache["ts_pre"], _model_cache["ts_am"]


# ── Per-sample inference ──────────────────────────────────────────────────────

from inference.cpu_infer import (
    VOCAB_START, VOCABS,
    transcribe_nemo, transcribe_torchscript,
    load_audio,
)


def infer_sample(audio: np.ndarray, sr: int, language: str, args):
    """
    Write sample to temp WAV and run inference.
    Returns (greedy_text, lm_text) tuple when mode=="both", else a single string.
    """
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        sf.write(f.name, audio.astype(np.float32), sr)
        tmp_path = f.name
    try:
        if args.nemo:
            t = transcribe_nemo(tmp_path, args.nemo, language)
            return (t, t) if args.decode_mode == "both" else t
        else:
            return transcribe_torchscript(
                tmp_path, args.preprocessor, args.am, language, args.lm,
                decode_mode=args.decode_mode,
            )
    finally:
        Path(tmp_path).unlink(missing_ok=True)


# ── Dataset loaders ───────────────────────────────────────────────────────────

FLEURS_MAP = {
    "hi": "hi_in", "bn": "bn_in", "ta": "ta_in", "te": "te_in",
    "mr": "mr_in", "gu": "gu_in", "kn": "kn_in", "ml": "ml_in",
    "pa": "pa_in", "or": "or_in", "as": "as_in", "ur": "ur_pk", "ne": "ne_np",
}


def _decode_hf_audio(audio_field: dict) -> tuple[np.ndarray, int]:
    """
    Decode audio from a HuggingFace dataset row without requiring torchcodec.
    Works with both datasets<3.0 (returns array) and datasets>=3.0 (returns bytes/path).
    """
    import io
    if audio_field is None:
        return np.zeros(0, dtype=np.float32), TARGET_SR

    # Already decoded (datasets < 3.0 or non-streaming decoded column)
    if "array" in audio_field and audio_field["array"] is not None:
        arr = audio_field["array"]
        return np.array(arr, dtype=np.float32), audio_field.get("sampling_rate", TARGET_SR)

    # Raw bytes (datasets >= 3.0 with Audio(decode=False) or streaming)
    raw_bytes = audio_field.get("bytes")
    if raw_bytes:
        try:
            audio, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
            return audio, sr
        except Exception:
            pass
        try:
            import torchaudio
            import torch
            waveform, sr = torchaudio.load(io.BytesIO(raw_bytes))
            return waveform.mean(0).numpy().astype(np.float32), sr
        except Exception:
            pass

    # Fallback: path on disk
    path = audio_field.get("path")
    if path and Path(path).exists():
        audio, sr = sf.read(path, dtype="float32", always_2d=False)
        return audio, sr

    return np.zeros(0, dtype=np.float32), TARGET_SR


def _iter_hf_dataset(ds_name: str, config: str, split: str, token=None):
    """
    Load a HuggingFace dataset in streaming mode with Audio(decode=False).
    Streams row-by-row — no full dataset cached to disk.
    Respects HF_ENDPOINT env var for mirror/proxy support.
    """
    import os
    from datasets import load_dataset, Audio
    # Allow mirror override: HF_ENDPOINT=https://hf-mirror.com
    endpoint = os.environ.get("HF_ENDPOINT", "").strip()
    kwargs = dict(split=split, streaming=True)
    if token:
        kwargs["token"] = token
    if endpoint:
        kwargs["storage_options"] = {"client_kwargs": {"base_url": endpoint}}
    ds = load_dataset(ds_name, config, **kwargs)
    # Disable torchcodec decoding — return raw bytes instead
    if hasattr(ds, "cast_column"):
        try:
            ds = ds.cast_column("audio", Audio(decode=False))
        except Exception:
            pass
    return ds


def load_fleurs(language: str):
    """Lazy generator — yields one sample at a time, never accumulates audio in RAM."""
    name = FLEURS_MAP.get(language)
    if not name:
        raise ValueError(f"No FLEURS subset for {language}")
    print(f"    🌐  Connecting to HuggingFace for FLEURS ({name}) ...", flush=True)
    ds = _iter_hf_dataset("google/fleurs", name, "test")
    print(f"    ✅  Connected. Streaming samples ...", flush=True)
    for i, s in enumerate(ds):
        audio, sr = _decode_hf_audio(s["audio"])
        yield {
            "id": s.get("id", i),
            "audio": audio, "sr": sr,
            "reference": s.get("transcription", s.get("raw_transcription", "")),
        }


def load_commonvoice(language: str, version: str = "17.0"):
    """Lazy generator — yields one sample at a time."""
    import os
    token = os.environ.get("HF_TOKEN") or True
    ds_name = f"mozilla-foundation/common_voice_{version.replace('.', '_')}"
    ds = _iter_hf_dataset(ds_name, language, "test", token=token)
    for i, s in enumerate(ds):
        audio, sr = _decode_hf_audio(s["audio"])
        yield {
            "id": s.get("path", i),
            "audio": audio, "sr": sr,
            "reference": s.get("sentence", ""),
        }


def load_indicsuperb(language: str):
    """Lazy generator — yields one sample at a time."""
    task = f"asr_{language}"
    try:
        ds = _iter_hf_dataset("ai4bharat/IndicSUPERB", task, "test")
    except Exception as e:
        raise RuntimeError(
            f"ai4bharat/IndicSUPERB not accessible: {e}\n"
            "This dataset may have been removed or made private on HuggingFace."
        )
    for i, s in enumerate(ds):
        audio, sr = _decode_hf_audio(s["audio"])
        ref = s.get("transcript") or s.get("transcription") or s.get("text", "")
        yield {"id": s.get("id", i), "audio": audio, "sr": sr, "reference": ref}


DATASET_LOADERS = {
    "fleurs":       load_fleurs,
    "commonvoice":  load_commonvoice,
    "indicsuperb":  load_indicsuperb,
}


# ── Main eval loop ────────────────────────────────────────────────────────────

def evaluate(dataset: str, language: str, args) -> EvalResult | None:
    import itertools

    loader = DATASET_LOADERS.get(dataset)
    if not loader:
        print(f"❌  Unknown dataset: {dataset}"); return None

    print(f"\n📥  Streaming {dataset} / {language} (one sample at a time) ...")
    try:
        sample_iter = loader(language)
    except Exception as e:
        print(f"❌  {e}"); return None

    if args.max_samples:
        sample_iter = itertools.islice(sample_iter, args.max_samples)

    max_lbl = f"/{args.max_samples}" if args.max_samples else ""
    print(f"🎙️  Running on CPU{' (capped at ' + str(args.max_samples) + ' samples)' if args.max_samples else ''} ...")

    two_level = getattr(args, "decode_mode", "beam_lm") == "both"
    refs, greedy_hyps, lm_hyps, details, errors = [], [], [], [], 0

    for i, s in enumerate(sample_iter):
        if i == 0:
            print(f"    ⏳  First sample: loading model + fetching audio (may take ~60s) ...", flush=True)
        t0 = time.time()
        audio = s["audio"]
        sr    = s["sr"]
        greedy_hyp = lm_hyp = ""
        try:
            if sr != TARGET_SR and len(audio) > 0:
                try:
                    import resampy
                    audio = resampy.resample(audio, sr, TARGET_SR)
                except ImportError:
                    import torchaudio, torch
                    t = torch.from_numpy(audio).unsqueeze(0)
                    audio = torchaudio.functional.resample(t, sr, TARGET_SR).squeeze(0).numpy()
            result = infer_sample(audio, TARGET_SR, language, args)
            if two_level:
                greedy_hyp, lm_hyp = result
            else:
                greedy_hyp = lm_hyp = result
        except Exception as e:
            errors += 1

        elapsed = time.time() - t0
        dur = len(audio) / TARGET_SR

        refs.append(s["reference"])
        greedy_hyps.append(greedy_hyp)
        lm_hyps.append(lm_hyp)
        details.append({
            "id": s.get("id", i),
            "reference": s["reference"],
            "greedy": greedy_hyp,
            "lm": lm_hyp,
            "duration_s": round(dur, 2),
            "rtf": round(elapsed / max(dur, 1e-6), 3),
        })
        if (i + 1) % 10 == 0 or i == 0:
            print(f"    [{i+1}{max_lbl}]  ref:    {s['reference'][:50]}")
            if two_level:
                print(f"                    greedy: {greedy_hyp[:50]}")
                print(f"                    lm:     {lm_hyp[:50]}")
            else:
                print(f"                    hyp:    {lm_hyp[:50]}")

    # Greedy metrics
    greedy_wer = compute_wer(refs, greedy_hyps, language)
    greedy_cer = compute_cer(refs, greedy_hyps, language)
    # LM metrics
    lm_wer = compute_wer(refs, lm_hyps, language)
    lm_cer = compute_cer(refs, lm_hyps, language)
    rtf = sum(d["rtf"] for d in details) / max(len(details), 1)

    if two_level:
        print(f"  Greedy   WER={greedy_wer:.2f}%  CER={greedy_cer:.2f}%")
        print(f"  +KenLM   WER={lm_wer:.2f}%  CER={lm_cer:.2f}%  RTF={rtf:.3f}")
    r = EvalResult(dataset, language, len(details), lm_wer, lm_cer, rtf, errors, details)
    r.greedy_wer = greedy_wer
    r.greedy_cer = greedy_cer
    print(r)
    return r


def main():
    parser = argparse.ArgumentParser(description="CPU benchmark evaluation")
    parser.add_argument("--dataset",      required=True,
                        choices=list(DATASET_LOADERS.keys()))
    parser.add_argument("--language",     default="hi")
    parser.add_argument("--max-samples",  type=int, default=None)
    parser.add_argument("--output",       default="results/cpu_results.json")
    parser.add_argument("--decode-mode",  default="both",
                        choices=["greedy", "beam_lm", "both"],
                        help="greedy=argmax only, beam_lm=KenLM beam, both=report both (default)")
    # Mode A
    parser.add_argument("--nemo",         default=None)
    # Mode B
    parser.add_argument("--preprocessor", default=None)
    parser.add_argument("--am",           default=None)
    parser.add_argument("--lm",           default=None)
    args = parser.parse_args()

    if not args.nemo and not (args.preprocessor and args.am):
        parser.error("Provide --nemo or (--preprocessor + --am)")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    r = evaluate(args.dataset, args.language, args)
    if not r:
        sys.exit(1)

    print_results_table([r])
    Path(args.output).write_text(json.dumps({
        "dataset": r.dataset, "language": r.language,
        "num_samples": r.num_samples,
        "greedy_wer": round(getattr(r, "greedy_wer", r.wer), 4),
        "greedy_cer": round(getattr(r, "greedy_cer", r.cer), 4),
        "lm_wer":     round(r.wer, 4),
        "lm_cer":     round(r.cer, 4),
        "rtf": round(r.rtf, 4), "errors": r.errors,
        "details": r.details,
    }, indent=2, ensure_ascii=False))
    print(f"💾  {args.output}")


if __name__ == "__main__":
    main()
