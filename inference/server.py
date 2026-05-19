"""
server.py — FastAPI REST server for the Indic Conformer ASR model.

Supports five inference backends selectable at startup via ASR_BACKEND env var
or the --backend flag.  No Docker container is required.

Backends:
  cpu     TorchScript AM on CPU                (always available)
  mps     TorchScript AM on Apple Silicon MPS  (macOS only)
  cuda    TorchScript AM on NVIDIA CUDA GPU    (requires CUDA)
  nemo    NVIDIA NeMo .nemo checkpoint          (any device)
  triton  NVIDIA Triton Inference Server        (requires running server)

Endpoints:
  GET  /health               — liveness + backend info
  GET  /backends             — list available backends on this machine
  POST /transcribe           — transcribe a single uploaded audio file
  POST /transcribe/batch     — transcribe multiple files in one request
  POST /transcribe/url       — transcribe audio from a URL (if reachable)

Environment variables:
  ASR_BACKEND        cpu | mps | cuda | nemo | triton  (default: auto-detect)
  ASR_LANGUAGE       default language code              (default: hi)
  ASR_PORT           HTTP port                          (default: 8000)
  ASR_HOST           bind address                       (default: 0.0.0.0)
  ASR_WORKERS        uvicorn worker count               (default: 1)

  # TorchScript (cpu / mps / cuda) backend
  ASR_PREPROCESSOR   path to preprocessor.pt
  ASR_AM             path to am_model_*.pt
  ASR_LM             path to KenLM .bin file (optional)

  # NeMo backend
  ASR_NEMO           path to .nemo checkpoint
  ASR_NEMO_DEVICE    cpu | mps | cuda  (default: auto)
  ASR_FP16           1 to use fp16 on CUDA  (default: 0)
  ASR_BATCH_SIZE     NeMo batch size        (default: 1)

  # Triton backend
  ASR_TRITON_URL     Triton server URL      (default: localhost:8000)
  ASR_TRITON_MODEL   Triton model name      (default: asr_am_ensemble)
  ASR_TRITON_PROTO   http | grpc            (default: http)

Usage:
    # CPU (default)
    pip install fastapi uvicorn python-multipart soundfile
    python inference/server.py

    # CUDA GPU
    ASR_BACKEND=cuda ASR_AM=extracted_models/am_model_cuda.pt \\
        python inference/server.py

    # Apple MPS
    ASR_BACKEND=mps python inference/server.py

    # NeMo
    ASR_BACKEND=nemo ASR_NEMO=extracted_models/model.nemo \\
        python inference/server.py

    # Triton (requires a running Triton server)
    ASR_BACKEND=triton ASR_TRITON_URL=localhost:8000 \\
        python inference/server.py

    # Test
    curl -X POST http://localhost:8000/transcribe \\
         -F "file=@speech.wav" -F "language=hi"
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

try:
    from fastapi import FastAPI, File, Form, UploadFile, HTTPException, BackgroundTasks
    from fastapi.responses import JSONResponse
    import uvicorn
except ImportError:
    raise SystemExit(
        "FastAPI / uvicorn not installed.\n"
        "  pip install fastapi uvicorn python-multipart"
    )

# ─── configuration (from env) ────────────────────────────────────────────────

BACKEND    = os.getenv("ASR_BACKEND", "").lower() or None   # resolved at startup
LANGUAGE   = os.getenv("ASR_LANGUAGE", "hi")
PORT       = int(os.getenv("ASR_PORT", "8000"))
HOST       = os.getenv("ASR_HOST", "0.0.0.0")
WORKERS    = int(os.getenv("ASR_WORKERS", "1"))

# TorchScript paths
PREPROCESSOR = os.getenv("ASR_PREPROCESSOR", "extracted_models/preprocessor.pt")
AM_PATH      = os.getenv("ASR_AM",           "extracted_models/am_model_cpu.pt")
LM_PATH      = os.getenv("ASR_LM",           "extracted_models/lm/indic_lm.bin") or None

# NeMo
NEMO_PATH    = os.getenv("ASR_NEMO",        "extracted_models/600m_trained_60epochs.nemo")
NEMO_DEVICE  = os.getenv("ASR_NEMO_DEVICE", "")  or None
USE_FP16     = os.getenv("ASR_FP16", "0") == "1"
BATCH_SIZE   = int(os.getenv("ASR_BATCH_SIZE", "1"))

# Triton
TRITON_URL   = os.getenv("ASR_TRITON_URL",   "localhost:8000")
TRITON_MODEL = os.getenv("ASR_TRITON_MODEL", "asr_am_ensemble")
TRITON_PROTO = os.getenv("ASR_TRITON_PROTO", "http").lower()

AUDIO_EXTS   = {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".opus"}

MODEL_VERSION = "1.0.0"

# ─── FastAPI app ──────────────────────────────────────────────────────────────

app = FastAPI(
    title="Indic Conformer ASR API",
    description=(
        "Multilingual ASR for all 22 scheduled Indian languages.\n\n"
        "Backends: cpu · mps · cuda · nemo · triton"
    ),
    version=MODEL_VERSION,
)

# Module-level state populated at startup
_backend:  str   = "cpu"
_ready:    bool  = False
_load_err: str   = ""

# Per-backend cached objects
_ts_preprocessor = None
_ts_am           = None
_nemo_model      = None
_triton_client   = None
_triton_infer_fn = None
_decoder_cache: dict = {}


# ─── startup ──────────────────────────────────────────────────────────────────

@app.on_event("startup")
async def startup() -> None:
    global _backend, _ready, _load_err
    global _ts_preprocessor, _ts_am, _nemo_model
    global _triton_client, _triton_infer_fn

    sys.path.insert(0, str(Path(__file__).parent.parent))

    # Auto-detect backend if not set
    if BACKEND:
        _backend = BACKEND
    else:
        from inference.transcribe import auto_backend
        _backend = auto_backend()

    print(f"🔧  ASR server starting  [backend={_backend}]")

    try:
        if _backend in ("cpu", "mps", "cuda"):
            import torch
            from inference.cpu_infer import load_torchscript, _build_ctc_decoder

            # Resolve AM path
            am = AM_PATH
            if _backend == "cuda":
                cuda_am = AM_PATH.replace("cpu", "cuda")
                if Path(cuda_am).exists():
                    am = cuda_am
            elif _backend == "mps":
                mps_am = AM_PATH.replace("cpu", "mps")
                if Path(mps_am).exists():
                    am = mps_am

            _ts_preprocessor, _ts_am = load_torchscript(PREPROCESSOR, am, device=_backend)

            if _backend == "cuda" and USE_FP16 and torch.cuda.is_available():
                try:
                    _ts_am = _ts_am.half()
                    print("    fp16 enabled on CUDA")
                except Exception:
                    pass

        elif _backend == "nemo":
            from inference.nemo_infer import load_nemo_model
            device = NEMO_DEVICE or _auto_device()
            _nemo_model = load_nemo_model(NEMO_PATH, device, fp16=USE_FP16)

        elif _backend == "triton":
            if TRITON_PROTO == "grpc":
                import tritonclient.grpc as grpcclient
                from inference.triton_client import transcribe_array_grpc
                _triton_client   = grpcclient.InferenceServerClient(url=TRITON_URL)
                _triton_infer_fn = transcribe_array_grpc
            else:
                import tritonclient.http as httpclient
                from inference.triton_client import transcribe_array
                _triton_client   = httpclient.InferenceServerClient(url=TRITON_URL)
                _triton_infer_fn = transcribe_array

            if not _triton_client.is_server_ready():
                raise RuntimeError(
                    f"Triton server not ready at {TRITON_URL}.\n"
                    "  Run: bash scripts/start_server.sh"
                )
            print(f"    Connected to Triton at {TRITON_URL} [{TRITON_PROTO.upper()}]")

        else:
            raise ValueError(f"Unknown backend: {_backend!r}")

        _ready = True
        print(f"✅  ASR server ready  [backend={_backend}  lang={LANGUAGE}  port={PORT}]")

    except Exception as e:
        _load_err = str(e)
        print(f"❌  Startup failed: {e}")
        # Don't raise — allow the health endpoint to report the error


def _auto_device() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


# ─── audio helpers ────────────────────────────────────────────────────────────

def _load_audio_bytes(data: bytes, suffix: str) -> "np.ndarray":  # type: ignore[name-defined]
    """Write *data* to a temp file and load it as a float32 16 kHz mono array."""
    import numpy as np
    import soundfile as sf

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
        tf.write(data)
        tf.flush()
        tmp_path = tf.name

    try:
        try:
            audio, sr = sf.read(tmp_path, dtype="float32", always_2d=False)
        except Exception:
            import torch, torchaudio
            waveform, sr = torchaudio.load(tmp_path)
            audio = waveform.mean(dim=0).numpy()

        if audio.ndim > 1:
            audio = audio.mean(axis=1)

        TARGET_SR = 16_000
        if sr != TARGET_SR:
            try:
                import resampy
                audio = resampy.resample(audio, sr, TARGET_SR)
            except ImportError:
                import torch, torchaudio
                t = torch.from_numpy(audio).unsqueeze(0)
                audio = torchaudio.functional.resample(t, sr, TARGET_SR).squeeze(0).numpy()

        return audio.astype(np.float32)
    finally:
        Path(tmp_path).unlink(missing_ok=True)


# ─── per-backend inference ────────────────────────────────────────────────────

def _infer(audio, language: str) -> str:
    """
    Dispatch to the correct backend and return the transcript string.
    Called from request handlers — must be thread-safe for cpu/mps/cuda.
    """
    import numpy as np
    from inference.cpu_infer import (
        VOCAB_START, _logits_for_language, _greedy_decode, _build_ctc_decoder,
    )

    if _backend in ("cpu", "mps", "cuda"):
        import torch

        audio_t  = torch.from_numpy(audio).unsqueeze(0).to(_backend)
        length_t = torch.tensor([audio.shape[0]], dtype=torch.int32).to(_backend)

        if _backend == "cuda" and USE_FP16:
            audio_t = audio_t.half()

        with torch.no_grad():
            features, feat_len = _ts_preprocessor(audio_t.float(), length_t)
            logprobs = _ts_am(features, feat_len.int())
            if isinstance(logprobs, (list, tuple)):
                logprobs = logprobs[0]

        logprobs_cpu = logprobs.float().cpu()
        logits_l = _logits_for_language(logprobs_cpu, language)

        # Use cached decoder
        if language not in _decoder_cache:
            lm = LM_PATH if LM_PATH and Path(LM_PATH).exists() else None
            decoder, _ = _build_ctc_decoder(language, lm)
            _decoder_cache[language] = decoder

        decoder = _decoder_cache[language]
        if decoder is not None:
            return decoder.decode(logits_l[0].numpy(), beam_width=128, beam_prune_logp=-15.0)
        else:
            return _greedy_decode(logits_l, language)

    elif _backend == "nemo":
        import torch

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tmp = tf.name
        try:
            import soundfile as sf
            sf.write(tmp, audio, 16_000)
            with torch.no_grad():
                results = _nemo_model.transcribe([tmp])
            text = results[0]
            return text.text if hasattr(text, "text") else str(text)
        finally:
            Path(tmp).unlink(missing_ok=True)

    elif _backend == "triton":
        return _triton_infer_fn(
            _triton_client, audio, language, TRITON_MODEL,
        )

    else:
        raise RuntimeError(f"Unknown backend: {_backend!r}")


# ─── endpoints ────────────────────────────────────────────────────────────────

@app.get("/health", summary="Server liveness and backend info")
def health():
    """
    Returns server status, active backend, and basic stats.
    HTTP 200 when ready, HTTP 503 when the model failed to load.
    """
    info = {
        "status":   "ok" if _ready else "error",
        "backend":  _backend,
        "language": LANGUAGE,
        "version":  MODEL_VERSION,
    }
    if not _ready:
        info["error"] = _load_err
        return JSONResponse(content=info, status_code=503)

    # Add backend-specific info
    if _backend in ("cpu", "mps", "cuda"):
        try:
            import torch
            if _backend == "cuda":
                info["gpu"] = torch.cuda.get_device_name(0)
            elif _backend == "mps":
                info["device"] = "Apple Silicon MPS"
        except Exception:
            pass
    elif _backend == "triton":
        info["triton_url"]   = TRITON_URL
        info["triton_proto"] = TRITON_PROTO

    return info


@app.get("/backends", summary="List all backends available on this machine")
def list_backends():
    """
    Probe which ASR backends are available without loading models.
    Useful for deciding which --backend to use.
    """
    from inference.transcribe import probe_backends
    return probe_backends()


@app.post("/transcribe", summary="Transcribe a single audio file")
async def transcribe(
    file: UploadFile = File(..., description="Audio file (WAV, FLAC, MP3, OGG, M4A)"),
    language: str = Form(
        LANGUAGE,
        description="Language ISO code  (hi, bn, ta, te, mr, gu, kn, ml, pa, or, …)",
    ),
):
    """
    Transcribe an uploaded audio file and return the transcript.

    Request (multipart/form-data):
      - **file**:     audio file  (WAV / FLAC / MP3 / OGG / M4A / OPUS)
      - **language**: language code (default: server's ASR_LANGUAGE)

    Response:
    ```json
    {
      "text":        "नमस्ते दुनिया",
      "language":    "hi",
      "backend":     "cuda",
      "duration_s":  3.14,
      "inference_s": 0.21,
      "rtf":         0.07,
      "filename":    "speech.wav"
    }
    ```
    """
    if not _ready:
        raise HTTPException(503, detail=f"Server not ready: {_load_err}")

    suffix = Path(file.filename or "audio.wav").suffix.lower() or ".wav"
    if suffix not in AUDIO_EXTS:
        raise HTTPException(400, detail=f"Unsupported format: {suffix}")

    data = await file.read()
    if not data:
        raise HTTPException(400, detail="Empty file uploaded")

    t0 = time.time()
    try:
        audio = _load_audio_bytes(data, suffix)
    except Exception as e:
        raise HTTPException(422, detail=f"Audio decoding failed: {e}")

    try:
        text = _infer(audio, language)
    except Exception as e:
        raise HTTPException(500, detail=f"Inference failed: {e}")

    elapsed  = time.time() - t0
    duration = len(audio) / 16_000

    return JSONResponse(content={
        "text":        text,
        "language":    language,
        "backend":     _backend,
        "duration_s":  round(duration, 2),
        "inference_s": round(elapsed, 3),
        "rtf":         round(elapsed / max(duration, 1e-6), 3),
        "filename":    file.filename,
    })


@app.post("/transcribe/batch", summary="Transcribe multiple audio files in one request")
async def transcribe_batch(
    files: list[UploadFile] = File(..., description="Audio files"),
    language: str = Form(LANGUAGE, description="Language ISO code"),
):
    """
    Transcribe multiple audio files in a single HTTP request.

    Each file is processed sequentially.  For parallel throughput, send
    concurrent /transcribe requests instead (each on a separate uvicorn worker).

    Response:
    ```json
    {"results": [{"text": "...", "filename": "...", ...}, ...]}
    ```
    """
    if not _ready:
        raise HTTPException(503, detail=f"Server not ready: {_load_err}")

    results = []
    for f in files:
        suffix = Path(f.filename or "audio.wav").suffix.lower() or ".wav"
        data   = await f.read()
        t0     = time.time()

        try:
            audio = _load_audio_bytes(data, suffix)
            text  = _infer(audio, language)
            elapsed  = time.time() - t0
            duration = len(audio) / 16_000
            results.append({
                "text":        text,
                "language":    language,
                "backend":     _backend,
                "filename":    f.filename,
                "duration_s":  round(duration, 2),
                "inference_s": round(elapsed, 3),
                "rtf":         round(elapsed / max(duration, 1e-6), 3),
            })
        except Exception as e:
            results.append({"filename": f.filename, "text": None, "error": str(e)})

    return JSONResponse(content={"results": results})


@app.post("/transcribe/url", summary="Transcribe audio from a URL")
async def transcribe_url(
    url: str = Form(..., description="Public URL of an audio file"),
    language: str = Form(LANGUAGE),
):
    """
    Download an audio file from *url* and transcribe it.
    Useful for quick tests without uploading a file.
    The URL must be publicly reachable from the server.
    """
    if not _ready:
        raise HTTPException(503, detail=f"Server not ready: {_load_err}")

    try:
        import urllib.request
        with urllib.request.urlopen(url, timeout=30) as resp:
            data = resp.read()
    except Exception as e:
        raise HTTPException(400, detail=f"Could not fetch URL: {e}")

    suffix = Path(url.split("?")[0]).suffix.lower() or ".wav"
    t0 = time.time()
    try:
        audio = _load_audio_bytes(data, suffix)
        text  = _infer(audio, language)
    except Exception as e:
        raise HTTPException(500, detail=str(e))

    elapsed  = time.time() - t0
    duration = len(audio) / 16_000
    return JSONResponse(content={
        "text":        text,
        "language":    language,
        "backend":     _backend,
        "source_url":  url,
        "duration_s":  round(duration, 2),
        "inference_s": round(elapsed, 3),
        "rtf":         round(elapsed / max(duration, 1e-6), 3),
    })


# ─── CLI ──────────────────────────────────────────────────────────────────────

def _build_arg_parser():
    import argparse
    p = argparse.ArgumentParser(
        description="Indic Conformer ASR — FastAPI REST server",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--backend", default=None,
                   choices=["cpu", "mps", "cuda", "nemo", "triton"],
                   help="Inference backend (overrides ASR_BACKEND env var)")
    p.add_argument("--host",    default=HOST,    help=f"Bind address  (default: {HOST})")
    p.add_argument("--port",    type=int, default=PORT, help=f"HTTP port  (default: {PORT})")
    p.add_argument("--workers", type=int, default=WORKERS,
                   help=f"Uvicorn workers  (default: {WORKERS})")
    p.add_argument("--reload",  action="store_true",
                   help="Enable hot-reload (development only; single worker)")
    return p


if __name__ == "__main__":
    import argparse
    args = _build_arg_parser().parse_args()

    # Apply CLI overrides to module-level config
    if args.backend:
        os.environ["ASR_BACKEND"] = args.backend
        BACKEND = args.backend  # type: ignore[assignment]

    uvicorn.run(
        "inference.server:app",
        host=args.host,
        port=args.port,
        workers=1 if args.reload else args.workers,
        reload=args.reload,
        log_level="info",
    )
