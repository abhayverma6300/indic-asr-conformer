# Inference Modes

This model supports five inference modes. Choose based on your hardware and latency requirements.

---

## Quick Reference

| Mode | Hardware | Speed | Setup |
|------|----------|-------|-------|
| [CPU TorchScript](#1-cpu-torchscript) | Any CPU | ~0.27× RTF | Ready out of box |
| [Apple MPS](#2-apple-silicon-mps) | M1/M2/M3/M4 Mac | ~5–10× faster than CPU | Run one patch script |
| [CUDA GPU](#3-cuda-gpu) | NVIDIA GPU | ~20–50× faster than CPU | Re-extract `am_model.pt` from Docker |
| [NeMo](#4-nemo-direct) | CPU or GPU | Same as above | Install `nemo_toolkit` |
| [NVIDIA Triton](#5-nvidia-triton-server) | NVIDIA GPU (server) | Production throughput | Docker image ready |

---

## 1. CPU TorchScript

No GPU required. Works on any machine. Tested on Apple M4, x86 Linux.

**Models needed:**
- `extracted_models/preprocessor.pt`
- `extracted_models/am_model_cpu.pt` ← patched from CUDA to CPU

**Setup:**
```bash
# First time only — patch CUDA device literals to CPU
python scripts/patch_am_cpu.py
```

**Run:**
```bash
python inference/cpu_infer.py \
  --audio speech.wav \
  --language hi \
  --preprocessor extracted_models/preprocessor.pt \
  --am extracted_models/am_model_cpu.pt \
  --lm extracted_models/lm/indic_lm.bin
```

**Performance:** ~0.27× RTF on Apple M4 CPU (3.7× faster than real-time).

---

## 2. Apple Silicon MPS

Uses the Metal GPU on M1/M2/M3/M4 Macs via PyTorch's MPS backend.
Provides 5–10× speedup over CPU mode.

**Models needed:**
- `extracted_models/preprocessor.pt`
- `extracted_models/am_model_mps.pt` ← patched from CPU to MPS

**Setup:**
```bash
# Requires am_model_cpu.pt to exist first (see CPU mode above)
python scripts/patch_am_mps.py
```

**Run:**
```bash
# cpu_infer.py auto-detects MPS and uses am_model_mps.pt if present
python inference/cpu_infer.py \
  --audio speech.wav \
  --language hi \
  --preprocessor extracted_models/preprocessor.pt \
  --am extracted_models/am_model_cpu.pt \   # auto-upgrades to _mps.pt
  --lm extracted_models/lm/indic_lm.bin
```

**Verify MPS is active:**
```bash
python -c "import torch; print('MPS:', torch.backends.mps.is_available())"
# Should print: MPS: True
```

---

## 3. CUDA GPU

Direct TorchScript inference on an NVIDIA GPU. Fastest single-file inference.

**Models needed:**
- `extracted_models/preprocessor.pt`
- `extracted_models/am_model.pt` ← **original CUDA model** (not the CPU-patched version)

**Re-extract from Docker (if you deleted am_model.pt):**
```bash
docker run --rm \
  -v $(pwd)/extracted_models:/out \
  paperships/my_images:v2 \
  cp /opt/tritonserver/model_repository/asr_am/1/model.pt /out/am_model.pt
```

**Run:**
```bash
python inference/gpu_infer.py \
  --audio speech.wav \
  --language hi \
  --preprocessor extracted_models/preprocessor.pt \
  --am extracted_models/am_model.pt \
  --lm extracted_models/lm/indic_lm.bin
```

**Requirements:**
```
torch>=2.0 (CUDA build)
NVIDIA driver >= 525
CUDA >= 11.8
```

---

## 4. NeMo Direct

Load and transcribe using NVIDIA NeMo toolkit. Handles preprocessing internally.
Supports both CPU and GPU. Useful when you want the full NeMo ecosystem.

**Model needed:**
- `extracted_models/600m_trained_60epochs.nemo`

**Re-extract from Docker:**
```bash
docker run --rm \
  -v $(pwd)/extracted_models:/out \
  paperships/my_images:v2 \
  bash -c "find / -name '*.nemo' 2>/dev/null | head -1 | xargs -I{} cp {} /out/"
```

**Install NeMo:**
```bash
pip install nemo_toolkit[asr]
# or for a specific version:
pip install "nemo_toolkit[asr]==1.23.0"
```

**Run:**
```bash
python inference/cpu_infer.py \
  --audio speech.wav \
  --language hi \
  --nemo extracted_models/600m_trained_60epochs.nemo
```

**With GPU:**
```python
import nemo.collections.asr as nemo_asr
import torch

model = nemo_asr.models.EncDecHybridRNNTCTCBPEModel.restore_from(
    "extracted_models/600m_trained_60epochs.nemo",
    map_location="cuda"   # or "cpu", "mps"
)
model.eval()
transcriptions = model.transcribe(["speech.wav"])
print(transcriptions[0])
```

---

## 5. NVIDIA Triton Server

Production-grade serving with dynamic batching, concurrent model instances,
and gRPC/HTTP endpoints. Used for high-throughput deployments.

**Docker image:** `paperships/my_images:v2`

**Start the server:**
```bash
docker compose up
# or manually:
docker run --gpus all --rm \
  -p 8000:8000 -p 8001:8001 -p 8002:8002 \
  paperships/my_images:v2
```

**Pipeline (4 stages):**
```
Audio → asr_preprocessor (mel, PyTorch) 
      → asr_am (Conformer encoder+CTC, TensorRT) 
      → asr_decoder (pyctcdecode+KenLM, Python) 
      → asr_am_ensemble
```

**Run transcription via Triton client:**
```bash
python inference/triton_client.py \
  --audio speech.wav \
  --language hi \
  --url localhost:8001
```

**Python API:**
```python
from inference.triton_client import IndicASRClient

client = IndicASRClient(url="localhost:8001")
text = client.transcribe("speech.wav", language="hi")
print(text)
```

**Requirements:**
- NVIDIA GPU
- Docker with NVIDIA Container Toolkit (`nvidia-docker2`)
- `pip install tritonclient[grpc]`

**Check server health:**
```bash
curl http://localhost:8000/v2/health/ready
```

---

## Language Codes

| Code | Language | Code | Language |
|------|----------|------|----------|
| `hi` | Hindi | `bn` | Bengali |
| `ta` | Tamil | `te` | Telugu |
| `mr` | Marathi | `gu` | Gujarati |
| `kn` | Kannada | `ml` | Malayalam |
| `pa` | Punjabi | `or` | Odia |
| `ur` | Urdu | `as` | Assamese |
| `ne` | Nepali | `sa` | Sanskrit |
| `mai` | Maithili | `doi` | Dogri |
| `gom` | Konkani | `ks` | Kashmiri |
| `brx` | Bodo | `mni` | Manipuri |
| `sat` | Santali | `sd` | Sindhi |

---

## Decode Modes

All inference scripts support `--decode-mode`:

| Mode | Description | Speed |
|------|-------------|-------|
| `greedy` | Argmax CTC — fastest, no LM | Fastest |
| `beam_lm` | Beam search + KenLM language model | ~2× slower |
| `both` | Returns both (for evaluation) | ~2× slower |

```bash
python inference/cpu_infer.py --audio speech.wav --language hi \
  --preprocessor extracted_models/preprocessor.pt \
  --am extracted_models/am_model_cpu.pt \
  --decode-mode greedy   # or beam_lm or both
```

---

## Model Files Summary

| File | Size | Used by | Notes |
|------|------|---------|-------|
| `am_model.pt` | 2.4 GB | CUDA GPU | Original CUDA TorchScript |
| `am_model_cpu.pt` | 2.4 GB | CPU | Patched from am_model.pt |
| `am_model_mps.pt` | 2.4 GB | Apple MPS | Patched from am_model_cpu.pt |
| `preprocessor.pt` | 92 KB | All TorchScript modes | Mel feature extractor |
| `600m_trained_60epochs.nemo` | 2.4 GB | NeMo | Full model checkpoint |
| `lm/indic_lm.bin` | 623 MB | All modes (optional) | KenLM binary LM |
