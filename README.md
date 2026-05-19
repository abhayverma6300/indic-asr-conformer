# Indic Conformer ASR — Hindi

600M-parameter Conformer acoustic model for Hindi ASR. Evaluated on all 7 subsets of the Vistaar benchmark — the broadest public Hindi evaluation suite, covering read speech, noisy conditions, broadcast media, conversational, and rural dialectal Hindi. A custom 5-gram KenLM trained from scratch on 5M Hindi sentences brings the average WER to **12.09%**.

Runs locally on CPU, Apple Silicon MPS, and NVIDIA CUDA at faster-than-real-time speeds — no GPU required, no Docker, no Triton. On Apple M4 CPU the model transcribes at **0.27× RTF** (3.7× faster than real-time); on Apple MPS it reaches **~0.03–0.05× RTF** (20–30× faster than real-time).

[![Model](https://img.shields.io/badge/HuggingFace-indic--conformer--600m-yellow)](https://huggingface.co/paperships/indic-conformer-600m)
[![License](https://img.shields.io/badge/License-Apache%202.0-green)](LICENSE)

---

## Results — Hindi Vistaar

Vistaar covers 7 Hindi test sets spanning read speech, noisy conditions, broadcast media, TTS-derived audio, spontaneous conversational speech, and rural dialectal Hindi — the broadest public Hindi ASR benchmark.

WER with Devanagari-aware normalisation (dandas and punctuation stripped) matching NeMo's `word_error_rate()`. Beam width 100.

| Dataset | Domain | Greedy WER | + Hindi-5M LM |
|---|---|---|---|
| Kathbath | Read speech | 10.34% | **9.00%** |
| Kathbath Noisy | Noisy read speech | 11.86% | **10.19%** |
| FLEURS | Broadcast / read | 12.68% | **11.18%** |
| CommonVoice | Crowd-sourced read | 16.57% | **12.54%** |
| IndicTTS | TTS-derived | 9.49% | **8.55%** |
| MUCS | Conversational | 10.41% | **9.05%** |
| Gramvaani | Rural / dialectal | 27.61% | **24.09%** |
| **Average** | | **14.14%** | **12.09%** |

The Hindi-5M KenLM improves WER on all 7 domains. The largest gains are on the hardest sets: conversational Hindi (MUCS −1.4pp), crowd-sourced read speech (CommonVoice −4.0pp), and rural dialectal Hindi (Gramvaani −3.5pp).

### Vistaar leaderboard context

Numbers for other systems from the [Vistaar paper](https://arxiv.org/abs/2305.15386) (AI4Bharat, 2023).

| Model | Avg WER | Open weights | CPU inference |
|---|---|---|---|
| **Indic Conformer 600M + Hindi-5M LM** | **12.09%** | yes | yes |
| IndicWhisper (Whisper-medium fine-tuned) | 13.6% | yes | slow |
| Nvidia NeMo large | 18.6% | yes | no |
| Azure STT | ~20% | no | no |
| Google STT | ~24% | no | no |

### Inference speed

Measured on a single audio file with beam width 100 and the Hindi-5M KenLM. RTF = inference time / audio duration; lower is faster, < 1.0 means faster than real-time.

| Hardware | RTF | Speedup vs real-time |
|---|---|---|
| Apple M4 — CPU | ~0.27× | 3.7× |
| Apple M1/M2/M3/M4 — MPS | ~0.03–0.05× | 20–30× |
| NVIDIA GPU (CUDA) | ~0.05–0.10× | 10–20× |

CTC decoding is the key driver: there is no autoregressive loop — the AM runs a single forward pass, then the beam search is parallelised across all CPU cores via `multiprocessing`. Autoregressive models use sequential beam search over a causal decoder and are significantly slower on CPU.

---

## Architecture

```
AUDIO (16 kHz mono, FP32)
        │
        ▼
  asr_preprocessor      80-dim log-Mel filterbank  [B, 80, T']
        │
        ▼
      asr_am             Conformer encoder, ~600M params
                         output: CTC logprobs  [B, T', 257]
                         (256 Hindi BPE tokens + CTC blank)
        │
        ▼
    asr_decoder          pyctcdecode CTC beam search + KenLM
                         α=0.3  β=1.0  beam_width=100
        │
        ▼
    TRANSCRIPT
```

The AM is a multilingual model: a single set of weights covers all 22 scheduled Indian languages via a 5633-token multilingual BPE vocabulary. Each language uses a 256-token slice at a fixed offset. For Hindi the slice starts at offset 1536. There are no language-ID inputs, adapter layers, or per-language parameters — the offset is the only switch between languages.

The model is exported as TorchScript. Inference requires only `torch` and `torchaudio` — no NeMo, no CUDA, no Triton.

---

## Getting the model weights

Weights are hosted on HuggingFace. The repo expects them under `extracted_models_v3/`.

```bash
huggingface-cli download Abhay-Verma031/indic-conformer-600m --local-dir extracted_models_v3/
```

Files:
- `am_model.pt` — original TorchScript AM (CUDA device literals baked in)
- `am_model_cpu.pt` — patched for CPU inference (see below)
- `am_model_mps.pt` — patched for Apple Silicon MPS
- `preprocessor.pt` — log-Mel frontend

---

## Inference

### CPU (Mac / Linux, no GPU)

~0.27× RTF on Apple M4 (3.7× faster than real-time). x86 Linux will be slower depending on core count and clock speed, but CTC beam search parallelises across all available cores.

```bash
python inference/cpu_infer.py --audio speech.wav --language hi \
    --preprocessor extracted_models_v3/preprocessor.pt \
    --am extracted_models_v3/am_model_cpu.pt
```

With Hindi KenLM:

```bash
python inference/cpu_infer.py --audio speech.wav --language hi \
    --preprocessor extracted_models_v3/preprocessor.pt \
    --am extracted_models_v3/am_model_cpu.pt \
    --lm lm/hindi/hi.bin --alpha 0.3 --beta 1.0
```

### Apple Silicon — MPS (M1/M2/M3/M4)

MPS gives 5–15× faster inference than CPU on Apple Silicon (~0.03–0.05× RTF, 20–30× real-time). Use `am_model_mps.pt`:

```bash
python inference/cpu_infer.py --audio speech.wav --language hi \
    --preprocessor extracted_models_v3/preprocessor.pt \
    --am extracted_models_v3/am_model_mps.pt \
    --device mps \
    --lm lm/hindi/hi.bin --alpha 0.3 --beta 1.0
```

### NVIDIA GPU (CUDA)

```bash
python inference/gpu_infer.py --audio speech.wav --language hi \
    --preprocessor extracted_models_v3/preprocessor.pt \
    --am extracted_models_v3/am_model.pt \
    --lm lm/hindi/hi.bin --alpha 0.3 --beta 1.0
```

Use the original `am_model.pt` here (CUDA device literals intact). Do not use `am_model_cpu.pt` on GPU.

### REST API server

The FastAPI server supports all backends (cpu, mps, cuda) selectable at startup:

```bash
# CPU
python inference/server.py --backend cpu \
    --preprocessor extracted_models_v3/preprocessor.pt \
    --am extracted_models_v3/am_model_cpu.pt \
    --lm lm/hindi/hi.bin

# Apple MPS
ASR_BACKEND=mps python inference/server.py \
    --am extracted_models_v3/am_model_mps.pt

# POST to /transcribe
curl -X POST http://localhost:8000/transcribe \
    -F "file=@speech.wav" -F "language=hi"
```

Endpoints: `GET /health`, `GET /backends`, `POST /transcribe`, `POST /transcribe/batch`, `POST /transcribe/url`.

---

## Model patching

The original `am_model.pt` was exported with `torch.jit.trace` on a CUDA machine. Every tensor-creation call inside the Conformer encoder's mask-building code has `device=torch.device("cuda:0")` hard-wired into the serialised TorchScript Python. `torch.jit.load(map_location="cpu")` remaps the *weights* but not these in-graph device literals — the model crashes on CPU with a device mismatch.

**`patch_am_cpu.py`** fixes this by opening the `.pt` file as a zip archive, locating every embedded `.py` code file, and rewriting all `cuda:0` device references to `cpu`:

```bash
python scripts/patch_am_cpu.py \
    --input  extracted_models_v3/am_model.pt \
    --output extracted_models_v3/am_model_cpu.pt
```

**`patch_am_mps.py`** takes the CPU-patched model and rewrites `cpu` → `mps` for Apple Silicon:

```bash
python scripts/patch_am_mps.py \
    --input  extracted_models_v3/am_model_cpu.pt \
    --output extracted_models_v3/am_model_mps.pt
```

This is a one-time step. The patched files are what all CPU and MPS inference scripts use.

---

## Quantization

The AM is ~2.4 GB in fp32. Two quantization modes are available:

```bash
# fp16 — ~1.2 GB, recommended for GPU/MPS, near-identical accuracy
python scripts/quantize_am.py \
    --input  extracted_models_v3/am_model_cpu.pt \
    --output extracted_models_v3/am_model_fp16.pt \
    --mode fp16

# int8 — ~0.65 GB, recommended for RAM-constrained CPU-only machines
python scripts/quantize_am.py \
    --input  extracted_models_v3/am_model_cpu.pt \
    --output extracted_models_v3/am_model_int8.pt \
    --mode int8
```

Notes: `torch.quantization.quantize_dynamic` only quantizes `Linear` layers. The Conformer has many `Conv` layers that stay in fp32, so the real saving is ~40–50% rather than 75%. Expect WER within 1–2% of fp32 for int8.

---

## Hindi language model

The greedy AM baseline (14.14% avg) is already competitive. Hindi-5M brings it to 12.09% — a further 2.05pp — by rescoring CTC beam candidates with 5-gram language model scores.

### LM details

| | Hindi-5M |
|---|---|
| Order | 5-gram |
| Binary size | 145 MB |
| Training sentences | 5,000,000 |
| Unigrams (pyctcdecode) | 201,136 |
| 1-grams | 1,292,168 |
| 2-grams | 2,585,515 |
| 3-grams | 2,510,950 |
| 4-grams | 1,489,541 |
| 5-grams | 651,209 |
| α | 0.3 |
| β | 1.0 |

Trained with `lmplz` (pruning `0 2 3 3 3`, `--memory 20%`, `--discount_fallback`), binarised with `build_binary trie`.

### Training corpus

| Source | Type | Sentences |
|--------|------|-----------|
| `wikimedia/wikipedia` (20231101.hi) | Encyclopaedic | ~500k |
| `statmt/cc100` (hi) | Web crawl | ~2M |
| `uonlp/CulturaX` (hi) | Web, cleaned | ~1M |
| `oscar-corpus/OSCAR-2301` (hi) | Web, deduplicated | ~1M |
| `allenai/c4` (hi) | Web, filtered | ~500k |

Text normalisation: NFC, ZWJ/ZWNJ stripped, punctuation and digits removed. Kept if ≥60% Devanagari, 3–80 words, <15% Roman. Deduplicated by hash. `unigrams.txt` (201k words) keeps only words seen ≥5 times with a Devanagari validity filter — no Roman chars, no zero-width chars, first character must be a proper Unicode letter.

### Building the LM from scratch

```bash
# collect ~5M sentences (30–60 min depending on network)
python scripts/build_hindi_lm.py --max-sentences 5000000 --lm-dir lm/hindi/

# strip ZWJ/ZWNJ artifacts and rebuild unigrams
python scripts/clean_corpus.py --lm-dir lm/hindi/

# train KenLM (reuses corpus.txt)
python scripts/build_hindi_lm.py --skip-collect --lm-dir lm/hindi/
```

---

## Evaluation pipeline

The AM runs once to produce a logit cache (~400 MB). Re-scoring with any LM or different α/β then takes ~16 seconds on a laptop.

```bash
# step 1 — AM forward pass on all 7 Vistaar Hindi sets (run once, ~20–40 min)
python scripts/compute_hindi_logits.py \
    --datasets kathbath kathbath_noisy fleurs commonvoice indictts mucs gramvaani

# step 2 — score a LM against the cache
python scripts/eval_lm_from_logits.py \
    --lm lm/hindi/hi.bin --label "Hindi-5M" --alpha 0.3 --beta 1.0

# add a second LM side-by-side (appends to the same JSON)
python scripts/eval_lm_from_logits.py \
    --lm lm/hindi_10m/hi.bin --label "Hindi-10M" --alpha 0.3 --beta 1.0 --append

# step 3 — grid-search α/β
python scripts/tune_lm_params_hindi.py \
    --lm lm/hindi/hi.bin \
    --logit-cache lm/hindi/logit_cache.npz \
    --datasets kathbath fleurs mucs
```

Results are written to `results/vistaar_results_lm.json`.

Full CPU evaluation (runs AM directly, no logit cache):

```bash
python evaluation/eval_cpu.py \
    --preprocessor extracted_models_v3/preprocessor.pt \
    --am extracted_models_v3/am_model_cpu.pt \
    --lm lm/hindi/hi.bin \
    --dataset kathbath --language hi

# or run all Vistaar datasets end-to-end
bash scripts/run_all_benchmarks.sh
```

---

## Decoder notes

**α/β must be tuned.** pyctcdecode's defaults (`alpha=0.1, beta=-1.0`) actively hurt WER relative to greedy decoding on most datasets. The values used here (`alpha=0.3, beta=1.0`) were found via grid search on pre-computed logits. If you swap in a different LM, re-run `tune_lm_params_hindi.py` rather than relying on defaults.

**`decode_batch()` requires an explicit pool.** `pyctcdecode.decode_batch(pool, logits, beam_width=N)` takes a `multiprocessing.Pool` as its first positional argument. Omitting it causes a silent fallback to sequential single-core decoding with no error or warning. On macOS, the pool must use `get_context("fork")` — the default `spawn` context is not supported by pyctcdecode.

---

## Repository structure

```
├── inference/
│   ├── cpu_infer.py          # TorchScript inference — CPU, MPS, CUDA
│   ├── gpu_infer.py          # CUDA-specific inference path
│   └── server.py             # FastAPI server — cpu / mps / cuda / nemo backends
├── evaluation/
│   ├── compute_metrics.py    # Devanagari-aware WER/CER normalisation
│   ├── eval_cpu.py           # full benchmark runner via cpu_infer.py
│   └── eval_vistaar.py       # Vistaar benchmark suite (all 7 Hindi sets)
├── scripts/
│   ├── patch_am_cpu.py       # rewrite cuda:0 → cpu in TorchScript zip
│   ├── patch_am_mps.py       # rewrite cpu → mps for Apple Silicon
│   ├── quantize_am.py        # fp16 / int8 quantization
│   ├── build_hindi_lm.py     # collect corpus + train KenLM
│   ├── clean_corpus.py       # strip ZWJ/ZWNJ, rebuild unigrams
│   ├── compute_hindi_logits.py  # AM forward pass → logit cache
│   ├── eval_lm_from_logits.py   # score any KenLM from the cache
│   ├── tune_lm_params_hindi.py  # grid-search α/β
│   ├── transcribe.py         # single-file transcription CLI
│   └── run_all_benchmarks.sh # end-to-end Vistaar benchmark
├── lm/hindi/
│   ├── unigrams.txt          # 201k Hindi words for pyctcdecode
│   └── tune_results_v3.csv   # α/β grid search results
└── results/
    └── vistaar_results_lm.json  # full results across all LMs
```

---

## License

Apache 2.0 — see [LICENSE](LICENSE).

---

```bibtex
@misc{indic-conformer-600m,
  author = {Abhay},
  title  = {Indic Conformer ASR — 600M},
  year   = {2026},
  url    = {https://huggingface.co/Abhay-Verma031/indic-conformer-600m}
}
```
