"""
transcribe.py — Unified Indic Conformer ASR transcription CLI.

Supports five inference backends (auto-detected or forced via --backend):

  cuda    NVIDIA CUDA GPU   — TorchScript AM on GPU     (~0.05–0.2×  RTF)
  mps     Apple Silicon     — TorchScript AM on MPS     (~0.3–1×     RTF)
  nemo    NVIDIA NeMo       — .nemo checkpoint (any device)
  triton  Triton server     — remote HTTP or gRPC
  cpu     CPU only          — TorchScript on CPU        (~5–30×      RTF)

Auto-detection priority: cuda > mps > nemo > cpu  (triton requires --backend triton)

Usage:
    # Auto-detect best available backend
    python inference/transcribe.py --audio speech.wav --language hi

    # Force a specific backend
    python inference/transcribe.py --audio speech.wav --language hi --backend cuda
    python inference/transcribe.py --audio speech.wav --language hi --backend mps
    python inference/transcribe.py --audio speech.wav --language hi --backend cpu

    # NeMo model (GPU/CPU/MPS)
    python inference/transcribe.py --audio speech.wav --language hi \\
        --backend nemo --nemo extracted_models/600m_trained_60epochs.nemo

    # NVIDIA Triton Inference Server (HTTP)
    python inference/transcribe.py --audio speech.wav --language hi \\
        --backend triton --triton-url localhost:8000

    # NVIDIA Triton Inference Server (gRPC)
    python inference/transcribe.py --audio speech.wav --language hi \\
        --backend triton --triton-url localhost:8001 --triton-protocol grpc

    # Batch directory → JSONL output
    python inference/transcribe.py --audio audio/ --language ta --output out.jsonl

    # With language-model beam search (Triton)
    python inference/transcribe.py --audio speech.wav --backend triton \\
        --alpha 0.5 --beta -1.0 --hotwords "नमस्ते,धन्यवाद"

    # Show backend availability
    python inference/transcribe.py --list-backends

Supported languages:
    as  bn  brx  doi  gom  gu  hi  kn  ks  mai  ml  mr  mni
    ne  or  pa   sa   sat  sd  ta  te  ur
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Optional

# ─── constants ────────────────────────────────────────────────────────────────

TARGET_SR = 16_000

AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".opus"}

SUPPORTED_LANGUAGES = [
    "as", "bn", "brx", "doi", "gom", "gu", "hi", "kn", "ks",
    "mai", "ml", "mr", "mni", "ne", "or", "pa", "sa", "sat",
    "sd", "ta", "te", "ur",
]

# Default artifact paths (relative to project root, resolved at runtime)
DEFAULT_PREPROCESSOR = "extracted_models/preprocessor.pt"
DEFAULT_AM_CPU       = "extracted_models/am_model_cpu.pt"
DEFAULT_AM_CUDA      = "extracted_models/am_model_cuda.pt"   # fp16-exported if present
DEFAULT_AM_MPS       = "extracted_models/am_model_mps.pt"    # MPS-patched if present
DEFAULT_LM           = "extracted_models/lm/indic_lm.bin"
DEFAULT_NEMO         = "extracted_models/600m_trained_60epochs.nemo"
DEFAULT_TRITON_URL   = "localhost:8000"
DEFAULT_TRITON_MODEL = "asr_am_ensemble"


# ─── backend probing ──────────────────────────────────────────────────────────

def probe_backends() -> dict[str, str]:
    """
    Lightweight check of what's available on this machine.
    Returns {backend_name: status_string}.  Does NOT load any models.
    """
    status: dict[str, str] = {}

    # ── CUDA ──────────────────────────────────────────────────────────────
    try:
        import torch
        if torch.cuda.is_available():
            n = torch.cuda.device_count()
            names = ", ".join(
                torch.cuda.get_device_name(i) for i in range(min(n, 4))
            )
            status["cuda"] = f"available  ({n}× {names})"
        else:
            status["cuda"] = "unavailable  (torch.cuda.is_available() → False)"
    except ImportError:
        status["cuda"] = "unavailable  (torch not installed)"

    # ── MPS (Apple Silicon) ───────────────────────────────────────────────
    try:
        import torch
        if hasattr(torch.backends, "mps") and \
                torch.backends.mps.is_available() and \
                torch.backends.mps.is_built():
            import platform
            chip = platform.processor() or "Apple Silicon"
            status["mps"] = f"available  ({chip})"
        else:
            status["mps"] = "unavailable  (not Apple Silicon or torch built without MPS)"
    except (ImportError, AttributeError):
        status["mps"] = "unavailable  (torch ≥2.0 required for MPS)"

    # ── NeMo ──────────────────────────────────────────────────────────────
    try:
        import nemo.collections.asr  # noqa: F401
        import nemo
        status["nemo"] = f"available  (nemo v{nemo.__version__})"
    except ImportError:
        status["nemo"] = "unavailable  (pip install nemo_toolkit[asr])"

    # ── Triton ────────────────────────────────────────────────────────────
    http_ok = grpc_ok = False
    try:
        import tritonclient.http  # noqa: F401
        http_ok = True
    except ImportError:
        pass
    try:
        import tritonclient.grpc  # noqa: F401
        grpc_ok = True
    except ImportError:
        pass

    if http_ok and grpc_ok:
        status["triton"] = 'available  (HTTP + gRPC)  — pip install "tritonclient[http,grpc]"'
    elif http_ok:
        status["triton"] = 'available  (HTTP only)    — pip install "tritonclient[grpc]" for gRPC'
    elif grpc_ok:
        status["triton"] = 'available  (gRPC only)    — pip install "tritonclient[http]" for HTTP'
    else:
        status["triton"] = 'unavailable  (pip install "tritonclient[http,grpc]")'

    # ── CPU ───────────────────────────────────────────────────────────────
    try:
        import torch  # noqa: F401
        import multiprocessing
        status["cpu"] = f"available  ({multiprocessing.cpu_count()} logical cores)"
    except ImportError:
        status["cpu"] = "unavailable  (torch not installed)"

    return status


def auto_backend() -> str:
    """
    Pick the best available backend without prompting the user.
    Priority: cuda > mps > nemo > cpu.
    (triton is never auto-selected — it requires a running server URL.)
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

    try:
        import nemo.collections.asr  # noqa: F401
        return "nemo"
    except ImportError:
        pass

    return "cpu"


# ─── audio helpers ────────────────────────────────────────────────────────────

def load_audio(path: str | Path) -> "np.ndarray":  # type: ignore[name-defined]
    """
    Load an audio file → float32 mono NumPy array at 16 kHz.

    Decoder chain:
      1. soundfile  — WAV, FLAC, OGG-FLAC (fast, no ffmpeg needed)
      2. torchaudio — MP3, M4A, OPUS (requires ffmpeg on PATH)
    Resampling chain:
      1. resampy    — high-quality sinc resampling
      2. torchaudio.functional.resample  — fast Kaiser resampling
    """
    import numpy as np

    audio: np.ndarray | None = None
    sr: int | None = None

    # Try soundfile first (fast, handles WAV/FLAC/OGG-FLAC natively)
    try:
        import soundfile as sf
        audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    except Exception:
        pass

    # Fallback: torchaudio with ffmpeg backend (handles MP3/M4A/OPUS)
    if audio is None:
        try:
            import torch
            import torchaudio
            waveform, sr = torchaudio.load(str(path))   # [C, T], int sr
            audio = waveform.mean(dim=0).numpy()         # → mono float32
        except Exception as err:
            raise RuntimeError(
                f"Cannot decode audio file '{path}'.\n"
                "  • For WAV/FLAC: pip install soundfile\n"
                "  • For MP3/M4A:  brew install ffmpeg  (macOS)\n"
                f"  Details: {err}"
            )

    # Stereo → mono
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    # Resample if needed
    if sr != TARGET_SR:
        try:
            import resampy
            audio = resampy.resample(audio, sr, TARGET_SR)
        except ImportError:
            try:
                import torch
                import torchaudio
                t = torch.from_numpy(audio).unsqueeze(0)          # [1, T]
                audio = torchaudio.functional.resample(
                    t, sr, TARGET_SR
                ).squeeze(0).numpy()                               # [T']
            except Exception as err:
                raise RuntimeError(
                    f"Audio SR={sr} Hz ≠ {TARGET_SR} Hz and resampling failed.\n"
                    f"  pip install resampy\n"
                    f"  Details: {err}"
                )

    return audio.astype(np.float32)


def collect_audio_files(path: str | Path) -> list[Path]:
    """Return sorted list of audio files under *path* (file or directory)."""
    p = Path(path)
    if p.is_file():
        return [p] if p.suffix.lower() in AUDIO_EXTS else []
    return sorted(f for f in p.rglob("*") if f.suffix.lower() in AUDIO_EXTS)


# ─── AM path resolution ───────────────────────────────────────────────────────

def resolve_am_path(backend: str, explicit_am: str | None) -> str:
    """
    Find the best AM model file for *backend*.

    Priority for cuda : am_model_cuda.pt → am_model_cpu.pt
    Priority for mps  : am_model_mps.pt  → am_model_cpu.pt
    Priority for cpu  : am_model_cpu.pt
    """
    if explicit_am:
        return explicit_am

    candidates: list[str] = []
    if backend == "cuda":
        candidates = [DEFAULT_AM_CUDA, DEFAULT_AM_CPU]
    elif backend == "mps":
        candidates = [DEFAULT_AM_MPS, DEFAULT_AM_CPU]
    else:
        candidates = [DEFAULT_AM_CPU]

    for c in candidates:
        if Path(c).exists():
            return c

    # Return first candidate even if missing — will fail gracefully later
    return candidates[0]


# ─── backend: TorchScript (cpu / mps / cuda) ──────────────────────────────────

def run_torchscript(
    files: list[Path],
    preprocessor_pt: str,
    am_pt: str,
    language: str,
    lm_path: str | None,
    device: str,
    output_fh=None,
) -> list[dict]:
    """
    Transcribe *files* using TorchScript models on *device* (cpu | mps | cuda).

    CUDA-specific:
      • Uses fp16 (half precision) for the AM forward pass for ~2× speedup.
      • Logits are cast back to fp32 before CTC decoding.
      • Use `python scripts/patch_am_cuda.py` to export a fp16-friendly model.

    MPS-specific:
      • Loads am_model_mps.pt if present (MPS-patched via patch_am_mps.py).
      • Falls back to am_model_cpu.pt on any MPS kernel error.

    CPU-specific:
      • Uses am_model_cpu.pt (patched by patch_am_cpu.py to remove CUDA ops).
      • Single-threaded by default; set OMP_NUM_THREADS / MKL_NUM_THREADS for tuning.
    """
    import torch

    # Import from cpu_infer (handles all three torch backends)
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from inference.cpu_infer import (
        load_torchscript,
        _build_ctc_decoder,
        _logits_for_language,
        _greedy_decode,
        VOCAB_START,
    )

    use_fp16 = (device == "cuda" and torch.cuda.is_available())

    print(f"    Preprocessor : {preprocessor_pt}")
    print(f"    AM model     : {am_pt}")
    print(f"    LM           : {lm_path or 'none (greedy CTC)'}")
    if use_fp16:
        print(f"    Precision    : fp16  (CUDA)")

    preprocessor, am = load_torchscript(preprocessor_pt, am_pt, device=device)

    if use_fp16:
        try:
            am = am.half()
        except Exception as e:
            print(f"  ⚠️  fp16 conversion failed ({e}); falling back to fp32")
            use_fp16 = False

    decoder, _ = _build_ctc_decoder(language, lm_path)
    results: list[dict] = []

    for i, f in enumerate(files, 1):
        print(f"  [{i}/{len(files)}] {f.name} ...", end=" ", flush=True)
        t0 = time.time()
        try:
            audio = load_audio(f)
            dur = len(audio) / TARGET_SR

            audio_t  = torch.from_numpy(audio).unsqueeze(0).to(device)
            length_t = torch.tensor([audio.shape[0]], dtype=torch.int32).to(device)

            if use_fp16:
                audio_t = audio_t.half()

            with torch.no_grad():
                features, feat_len = preprocessor(audio_t.float(), length_t)
                logprobs = am(features, feat_len.int())
                if isinstance(logprobs, (list, tuple)):
                    logprobs = logprobs[0]

            # Slice language-specific logits and move to CPU for decoding
            logprobs_cpu = logprobs.float().cpu()
            vs = VOCAB_START.get(language, 1536)
            logits_l = torch.cat(
                [logprobs_cpu[:, :, vs:vs + 256], logprobs_cpu[:, :, -1:]], dim=-1
            )

            if decoder is not None:
                text = decoder.decode(
                    logits_l[0].numpy(), beam_width=128, beam_prune_logp=-15.0
                )
            else:
                text = _greedy_decode(logits_l, language)

            elapsed = time.time() - t0
            result = {
                "file": str(f), "text": text, "language": language,
                "backend": device,
                "duration_s": round(dur, 2),
                "inference_s": round(elapsed, 3),
                "rtf": round(elapsed / max(dur, 1e-6), 3),
            }
            print(f"✅  {text[:80]}  [RTF={result['rtf']}]")

        except Exception as e:
            elapsed = time.time() - t0
            result = {
                "file": str(f), "text": None, "error": str(e),
                "backend": device, "inference_s": round(elapsed, 3),
            }
            print(f"❌  {e}")

        results.append(result)
        if output_fh:
            output_fh.write(json.dumps(result, ensure_ascii=False) + "\n")
            output_fh.flush()

    return results


# ─── backend: NeMo ────────────────────────────────────────────────────────────

def run_nemo(
    files: list[Path],
    nemo_path: str,
    language: str,
    device: str,
    batch_size: int,
    output_fh=None,
) -> list[dict]:
    """
    Transcribe *files* using a NVIDIA NeMo .nemo checkpoint.

    NeMo handles the full pipeline internally:
      Audio → log-mel features → Conformer encoder → CTC decoder → text

    Device support:
      cuda — moves the model to GPU after loading; fastest option
      mps  — experimental; some NeMo ops fall back to CPU automatically
      cpu  — slowest; no GPU required

    Batch processing:
      Set --batch-size > 1 to amortise model overhead across files.
      Larger batches require proportionally more RAM/VRAM.
    """
    import torch

    try:
        import nemo.collections.asr as nemo_asr
    except ImportError:
        raise SystemExit(
            "NeMo is not installed.  Install with:\n"
            "  pip install nemo_toolkit[asr]"
        )

    print(f"    NeMo model   : {nemo_path}")
    print(f"    Device       : {device}")
    print(f"    Batch size   : {batch_size}")

    # NeMo's restore_from uses map_location; MPS not officially supported
    # so we load to CPU then move, which avoids map_location errors.
    map_loc = "cpu" if device == "mps" else device
    t_load = time.time()
    model = None

    for cls in [
        nemo_asr.models.EncDecCTCModelBPE,
        nemo_asr.models.EncDecCTCModel,
        nemo_asr.models.EncDecRNNTBPEModel,
        nemo_asr.models.EncDecRNNTModel,
    ]:
        try:
            model = cls.restore_from(nemo_path, map_location=map_loc)
            print(f"    Model class  : {cls.__name__}  (loaded in {time.time()-t_load:.0f}s)")
            break
        except Exception:
            continue

    if model is None:
        raise RuntimeError(
            "Could not load .nemo checkpoint with any known model class.\n"
            "Run: python scripts/inspect_nemo.py <path.nemo> to inspect model type."
        )

    model.eval()

    # Move to target device after loading
    if device == "cuda" and torch.cuda.is_available():
        model = model.cuda()
        print(f"    GPU          : {torch.cuda.get_device_name(0)}")
    elif device == "mps":
        try:
            model = model.to("mps")
        except Exception as e:
            print(f"  ⚠️  MPS move failed ({e}), staying on CPU")

    results: list[dict] = []

    for batch_start in range(0, len(files), batch_size):
        batch = files[batch_start : batch_start + batch_size]
        batch_paths = [str(f) for f in batch]
        label = f"[{batch_start+1}–{batch_start+len(batch)}/{len(files)}]"
        names = " ".join(f.name for f in batch)
        print(f"  {label} {names} ...", end=" ", flush=True)

        t0 = time.time()
        try:
            with torch.no_grad():
                transcriptions = model.transcribe(batch_paths)

            elapsed = time.time() - t0

            for f, raw in zip(batch, transcriptions):
                text = raw.text if hasattr(raw, "text") else str(raw)
                try:
                    audio_len = len(load_audio(f)) / TARGET_SR
                except Exception:
                    audio_len = 0.0
                per_file_s = elapsed / len(batch)
                result = {
                    "file": str(f), "text": text, "language": language,
                    "backend": "nemo",
                    "duration_s": round(audio_len, 2),
                    "inference_s": round(per_file_s, 3),
                    "rtf": round(per_file_s / max(audio_len, 1e-6), 3),
                }
                results.append(result)
                if output_fh:
                    output_fh.write(json.dumps(result, ensure_ascii=False) + "\n")
                    output_fh.flush()

            print(f"✅  [{elapsed:.1f}s for {len(batch)} file(s)]")

        except Exception as e:
            elapsed = time.time() - t0
            for f in batch:
                result = {
                    "file": str(f), "text": None, "error": str(e),
                    "backend": "nemo", "inference_s": round(elapsed / len(batch), 3),
                }
                results.append(result)
                if output_fh:
                    output_fh.write(json.dumps(result, ensure_ascii=False) + "\n")
                    output_fh.flush()
            print(f"❌  {e}")

    return results


# ─── backend: Triton ──────────────────────────────────────────────────────────

def run_triton(
    files: list[Path],
    triton_url: str,
    model_name: str,
    language: str,
    protocol: str,
    alpha: float | None,
    beta: float | None,
    hotwords: list[str] | None,
    output_fh=None,
) -> list[dict]:
    """
    Transcribe *files* via NVIDIA Triton Inference Server.

    Supports both HTTP (default, port 8000) and gRPC (port 8001) transports.
    The server must be running and have the 'asr_am_ensemble' model loaded.

    Start the server:
        bash scripts/start_server.sh

    Tensor protocol (from config.pbtxt):
        AUDIO_SIGNAL  FP32  [1, T]   raw 16 kHz waveform
        NUM_SAMPLES   INT32 [1, 1]   length of waveform
        LANG_ID       BYTES [1, 1]   language code ("hi", "bn", ...)
        TRANSCRIPTS   BYTES [-1]     ← output transcript
    """
    # Import shared helpers from triton_client.py
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from inference.triton_client import (
        load_audio as triton_load_audio,
        transcribe_array,
        transcribe_array_grpc,
    )

    print(f"    Triton URL   : {triton_url}  [{protocol.upper()}]")
    print(f"    Model        : {model_name}")
    if alpha is not None:
        print(f"    Alpha (LM)   : {alpha}")
    if beta is not None:
        print(f"    Beta (words) : {beta}")
    if hotwords:
        print(f"    Hotwords     : {', '.join(hotwords)}")

    # Build client
    if protocol == "grpc":
        try:
            import tritonclient.grpc as grpcclient
            client = grpcclient.InferenceServerClient(url=triton_url)
        except ImportError:
            raise SystemExit('gRPC client missing.  pip install "tritonclient[grpc]"')
        use_grpc = True
    else:
        try:
            import tritonclient.http as httpclient
            client = httpclient.InferenceServerClient(url=triton_url)
        except ImportError:
            raise SystemExit('HTTP client missing.  pip install "tritonclient[http]"')
        use_grpc = False

    if not client.is_server_ready():
        raise RuntimeError(
            f"Triton server is not ready at {triton_url}.\n"
            "  • Start it:  bash scripts/start_server.sh\n"
            "  • Check logs: docker logs <container>"
        )

    model_ready = client.is_model_ready(model_name)
    if not model_ready:
        raise RuntimeError(
            f"Model '{model_name}' is not loaded on the Triton server.\n"
            "  Run: python inference/triton_client.py --audio x.wav --discover"
        )

    print(f"  ✅  Server ready  |  model '{model_name}' loaded")

    results: list[dict] = []

    for i, f in enumerate(files, 1):
        print(f"  [{i}/{len(files)}] {f.name} ...", end=" ", flush=True)
        t0 = time.time()
        try:
            audio = triton_load_audio(f)
            dur = len(audio) / TARGET_SR

            if use_grpc:
                text = transcribe_array_grpc(
                    client, audio, language, model_name,
                    hotwords=hotwords, alpha=alpha, beta=beta,
                )
            else:
                text = transcribe_array(
                    client, audio, language, model_name,
                    hotwords=hotwords, alpha=alpha, beta=beta,
                )

            elapsed = time.time() - t0
            result = {
                "file": str(f), "text": text, "language": language,
                "backend": f"triton/{protocol}",
                "duration_s": round(dur, 2),
                "inference_s": round(elapsed, 3),
                "rtf": round(elapsed / max(dur, 1e-6), 3),
            }
            print(f"✅  {text[:80]}  [RTF={result['rtf']}]")

        except Exception as e:
            elapsed = time.time() - t0
            result = {
                "file": str(f), "text": None, "error": str(e),
                "backend": f"triton/{protocol}",
                "inference_s": round(elapsed, 3),
            }
            print(f"❌  {e}")

        results.append(result)
        if output_fh:
            output_fh.write(json.dumps(result, ensure_ascii=False) + "\n")
            output_fh.flush()

    return results


# ─── CLI ──────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="transcribe.py",
        description="Indic Conformer ASR — unified multi-backend transcription CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # ── core ──────────────────────────────────────────────────────────────
    core = parser.add_argument_group("Core options")
    core.add_argument("--audio", "-a", default=None,
                      help="Audio file or directory to transcribe")
    core.add_argument("--language", "-l", default="hi",
                      choices=SUPPORTED_LANGUAGES,
                      metavar="LANG",
                      help="Language ISO code (default: hi).  Choices: " +
                           ", ".join(SUPPORTED_LANGUAGES))
    core.add_argument("--output", "-o", default=None,
                      help="Write results to this JSONL file (default: stdout)")
    core.add_argument("--backend", "-b", default=None,
                      choices=["cpu", "mps", "cuda", "nemo", "triton"],
                      help="Inference backend (auto-detected if omitted)")
    core.add_argument("--list-backends", action="store_true",
                      help="Print backend availability and exit")

    # ── TorchScript (cpu / mps / cuda) ────────────────────────────────────
    ts = parser.add_argument_group(
        "TorchScript options  [used by --backend cpu | mps | cuda]"
    )
    ts.add_argument("--preprocessor", default=DEFAULT_PREPROCESSOR,
                    metavar="PATH",
                    help=f"preprocessor.pt path  (default: {DEFAULT_PREPROCESSOR})")
    ts.add_argument("--am", default=None,
                    metavar="PATH",
                    help="AM model .pt path (auto-selected by backend if omitted:\n"
                         "  cpu  → am_model_cpu.pt\n"
                         "  cuda → am_model_cuda.pt  → am_model_cpu.pt\n"
                         "  mps  → am_model_mps.pt   → am_model_cpu.pt)")
    ts.add_argument("--lm", default=None,
                    metavar="PATH",
                    help="KenLM .bin path for beam-search decoding (optional)")
    ts.add_argument("--no-lm", action="store_true",
                    help="Disable LM even if the default LM file exists")

    # ── NeMo ──────────────────────────────────────────────────────────────
    nm = parser.add_argument_group("NeMo options  [used by --backend nemo]")
    nm.add_argument("--nemo", default=DEFAULT_NEMO,
                    metavar="PATH",
                    help=f".nemo checkpoint path  (default: {DEFAULT_NEMO})")
    nm.add_argument("--nemo-device", default=None,
                    choices=["cpu", "mps", "cuda"],
                    metavar="DEVICE",
                    help="Device for NeMo model (default: auto-detected)")
    nm.add_argument("--batch-size", type=int, default=1,
                    metavar="N",
                    help="Files per NeMo transcribe() call  (default: 1)")

    # ── Triton ────────────────────────────────────────────────────────────
    tr = parser.add_argument_group(
        "Triton options  [used by --backend triton]"
    )
    tr.add_argument("--triton-url", default=DEFAULT_TRITON_URL,
                    metavar="HOST:PORT",
                    help=f"Triton server URL  (default: {DEFAULT_TRITON_URL})\n"
                         "  HTTP default port : 8000\n"
                         "  gRPC default port : 8001")
    tr.add_argument("--triton-model", default=DEFAULT_TRITON_MODEL,
                    metavar="NAME",
                    help=f"Triton model/ensemble name  (default: {DEFAULT_TRITON_MODEL})")
    tr.add_argument("--triton-protocol", default="http",
                    choices=["http", "grpc"],
                    metavar="PROTO",
                    help="Transport protocol: http (default) or grpc")
    tr.add_argument("--alpha", type=float, default=None,
                    metavar="FLOAT",
                    help="LM weight for beam-search decoder  (default: 0.1)")
    tr.add_argument("--beta", type=float, default=None,
                    metavar="FLOAT",
                    help="Word insertion penalty  (default: -1.0, negative = penalise)")
    tr.add_argument("--hotwords", default=None,
                    metavar="WORDS",
                    help="Comma-separated hotwords to boost  e.g. 'नमस्ते,धन्यवाद'")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    # ── --list-backends ───────────────────────────────────────────────────
    if args.list_backends:
        print("\n🔍  Indic Conformer ASR — backend availability\n")
        for name, status in probe_backends().items():
            icon = "✅" if status.startswith("available") else "❌"
            print(f"  {icon}  {name:<8}  {status}")
        print()
        return

    # ── require --audio ───────────────────────────────────────────────────
    if not args.audio:
        parser.error("--audio is required (or use --list-backends)")

    # ── resolve backend ───────────────────────────────────────────────────
    backend = args.backend or auto_backend()
    print(f"\n🎙️  Indic Conformer ASR  [backend={backend}  lang={args.language}]")

    # ── collect files ─────────────────────────────────────────────────────
    files = collect_audio_files(args.audio)
    if not files:
        print(f"❌  No supported audio files found at: {args.audio}")
        print(f"    Supported formats: {', '.join(sorted(AUDIO_EXTS))}")
        sys.exit(1)
    print(f"    Files        : {len(files)}")

    # ── LM path ───────────────────────────────────────────────────────────
    lm_path: str | None = None
    if not args.no_lm and backend in ("cpu", "mps", "cuda"):
        if args.lm:
            lm_path = args.lm
        elif Path(DEFAULT_LM).exists():
            lm_path = DEFAULT_LM

    # ── output file handle ────────────────────────────────────────────────
    out_fh = open(args.output, "w", encoding="utf-8") if args.output else None

    try:
        # ── TorchScript path ──────────────────────────────────────────────
        if backend in ("cpu", "mps", "cuda"):
            import torch

            # Validate device availability
            if backend == "cuda":
                if not torch.cuda.is_available():
                    print("❌  CUDA not available on this machine.")
                    print("    Try: --backend mps  or  --backend cpu")
                    sys.exit(1)
                print(f"    GPU          : {torch.cuda.get_device_name(0)}")
                print(f"    CUDA version : {torch.version.cuda}")

            if backend == "mps":
                if not (hasattr(torch.backends, "mps") and
                        torch.backends.mps.is_available() and
                        torch.backends.mps.is_built()):
                    print("❌  MPS not available.  Try: --backend cpu")
                    sys.exit(1)

            # Validate model files
            preprocessor_pt = args.preprocessor
            am_pt = resolve_am_path(backend, args.am)

            for label, path in [("preprocessor", preprocessor_pt), ("AM model", am_pt)]:
                if not Path(path).exists():
                    print(f"❌  {label} not found: {path}")
                    if "cpu" in Path(path).name:
                        print("    → Run: python scripts/patch_am_cpu.py")
                    elif "cuda" in Path(path).name:
                        print("    → Run: python scripts/patch_am_cuda.py")
                    elif "mps" in Path(path).name:
                        print("    → Run: python scripts/patch_am_mps.py")
                    sys.exit(1)

            results = run_torchscript(
                files, preprocessor_pt, am_pt, args.language,
                lm_path, device=backend, output_fh=out_fh,
            )

        # ── NeMo path ─────────────────────────────────────────────────────
        elif backend == "nemo":
            if not Path(args.nemo).exists():
                print(f"❌  NeMo model not found: {args.nemo}")
                print("    Specify --nemo <path> or download the checkpoint.")
                sys.exit(1)

            nemo_device = args.nemo_device or auto_backend()
            if nemo_device == "nemo":
                nemo_device = "cpu"

            results = run_nemo(
                files, args.nemo, args.language,
                nemo_device, args.batch_size, output_fh=out_fh,
            )

        # ── Triton path ───────────────────────────────────────────────────
        elif backend == "triton":
            hotwords = (
                [w.strip() for w in args.hotwords.split(",")]
                if args.hotwords else None
            )
            results = run_triton(
                files, args.triton_url, args.triton_model, args.language,
                args.triton_protocol, args.alpha, args.beta,
                hotwords, output_fh=out_fh,
            )

        else:
            print(f"❌  Unknown backend: {backend}")
            sys.exit(1)

    finally:
        if out_fh:
            out_fh.close()

    # ── summary ───────────────────────────────────────────────────────────
    ok   = [r for r in results if r.get("text") is not None]
    fail = [r for r in results if r.get("text") is None]
    total_dur = sum(r.get("duration_s", 0.0) for r in ok)
    total_inf = sum(r.get("inference_s", 0.0) for r in ok)
    overall_rtf = total_inf / max(total_dur, 1e-6)

    print(
        f"\n📊  {len(ok)} ok  {len(fail)} error(s)  "
        f"|  audio {total_dur:.1f}s  "
        f"|  inference {total_inf:.1f}s  "
        f"|  RTF {overall_rtf:.2f}×"
    )

    if args.output:
        print(f"💾  Results saved to: {args.output}")
    elif not out_fh:
        # If no output file, print all results to stdout as JSONL
        for r in results:
            print(json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    main()
