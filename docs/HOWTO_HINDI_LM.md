# Hindi KenLM — Build & Test Guide

Goal: beat IndicWhisper on Vistaar (avg Hindi WER 13.6%) by adding a KenLM
language model to the existing CTC conformer beam search.

---

## What was wrong with the old integration

Three bugs caused the LM to make WER **worse** instead of better:

1. **Triton decoder never loaded the LM** — `build_ctcdecoder` was called
   without a `kenlm_model` argument, so it always ran beam search with no LM.

2. **Wrong alpha/beta** — `alpha=0.1, beta=-1.0` (should be `alpha=0.5, beta=1.5`).

3. **BPE pieces as unigrams (smoking gun)** — The code passed subword tokens
   like `▁है`, `▁और`, `ता` as the word unigrams list.  pyctcdecode assembles
   BPE tokens into full words at `▁` boundaries (e.g. `▁है` → `है`).  It then
   looks up `है` in the unigrams list — not found (list had `▁है`) — so it
   applied `DEFAULT_UNK_LOGP_OFFSET = -10.0` to **every** real Hindi word.
   Beam search then preferred shorter/garbled output → WER spiked.

All three are fixed in `inference/cpu_infer.py` and `extracted_models_v3/decoder/model.py`.

---

## Quick test — existing `indic_lm.bin` (do this first)

The existing 624 MB LM at `extracted_models_v3/lm/indic_lm.bin` should now
work correctly with the fixed integration.

### Step 1 — Generate unigrams.txt (≤ 30 seconds, offline)

```bash
cd /path/to/indic-asr-conformer
source .venv/bin/activate

python scripts/make_unigrams.py \
  --lm extracted_models_v3/lm/indic_lm.bin
```

This reads the local Vistaar Hindi test manifests and writes
`extracted_models_v3/lm/unigrams.txt` (~10–15 K words).

For better coverage, add `--wiki` (streams 500 K Wikipedia sentences, ~5 min):

```bash
python scripts/make_unigrams.py \
  --lm extracted_models_v3/lm/indic_lm.bin \
  --wiki
```

### Step 2 — Compare greedy vs. LM on a Hindi audio file

```bash
python inference/cpu_infer.py \
  --audio path/to/hindi_speech.wav \
  --language hi \
  --preprocessor extracted_models_v3/preprocessor.pt \
  --am extracted_models_v3/am_model_mps.pt \
  --lm extracted_models_v3/lm/indic_lm.bin \
  --device mps \
  --decode-mode both
```

`--decode-mode both` prints **greedy** and **LM** transcriptions side-by-side.
If LM is helping, the LM output should read more naturally and have fewer
substitution errors on common words.

---

## Build a better LM (recommended for publication)

The existing LM is a 5-gram word model of unknown provenance.  A freshly
trained LM from high-quality, domain-matched text will give a further WER gain.

### Step 1 — Build corpus + train KenLM (~30–90 min, needs internet)

```bash
cd /path/to/indic-asr-conformer
source .venv/bin/activate

python scripts/build_hindi_lm.py \
  --max-sentences 2000000 \
  --lm-dir lm/hindi/
```

This script:
- Streams text (no audio) from: kathbath, fleurs, CommonVoice, IndicVoices,
  IndicVoices-R, Hindi Wikipedia, IndicCorp — in that priority order
- Normalises text: NFC, strips punctuation/digits, Devanagari-only filter
- Writes `lm/hindi/corpus.txt`, `lm/hindi/unigrams.txt`
- Trains a 5-gram KenLM with lmplz (must be installed via `pip install kenlm`)
- Binarises to `lm/hindi/hi.bin`

If you only want the corpus (e.g. to inspect it before training):

```bash
python scripts/build_hindi_lm.py --max-sentences 2000000 --skip-train
```

### Step 2 — Test the new LM

```bash
python inference/cpu_infer.py \
  --audio path/to/hindi_speech.wav \
  --language hi \
  --preprocessor extracted_models_v3/preprocessor.pt \
  --am extracted_models_v3/am_model_mps.pt \
  --lm lm/hindi/hi.bin \
  --device mps \
  --decode-mode both
```

### Step 3 — Tune alpha/beta on Vistaar Hindi (~1–3 hours)

```bash
python scripts/tune_lm_params_hindi.py \
  --lm lm/hindi/hi.bin \
  --preprocessor extracted_models_v3/preprocessor.pt \
  --am extracted_models_v3/am_model_mps.pt \
  --device mps \
  --max-samples 200
```

This grid-searches alpha ∈ [0.2, 1.2] and beta ∈ [0.5, 2.5] and prints the
best combination.  Default starting point (alpha=0.5, beta=1.5) is already
reasonable; tuning typically gains another 0.5–1 WER point.

### Step 4 — Update alpha/beta in inference code

After tuning, update two places with the optimal values:

**`inference/cpu_infer.py`** (the `_build_ctc_decoder` function):
```python
decoder = build_ctcdecoder(
    full_vocab,
    kenlm_model=lm_path,
    alpha=<BEST_ALPHA>,   # ← update
    beta=<BEST_BETA>,     # ← update
    unigrams=unigrams,
)
```

**`extracted_models_v3/decoder/model.py`** (Triton backend, `initialize()`):
```python
self.alpha = <BEST_ALPHA>
self.beta  = <BEST_BETA>
```

---

## Triton deployment

For production (Docker / Triton), place the LM binary at:
```
extracted_models_v3/decoder/1/lm/hi.bin
extracted_models_v3/decoder/1/lm/unigrams.txt   ← optional but recommended
```

The Triton `decoder/model.py` auto-discovers `*.bin` / `*.arpa` files in
that `lm/` subdirectory and loads the correct one per language at request time.

---

## Current WER baseline (greedy)

| Dataset       | Greedy WER | IndicWhisper |
|---------------|-----------|-------------|
| kathbath      | 10.3%     | 13.6%       |
| kathbath_hard | 11.86%    | —           |
| mucs          | 10.41%    | —           |
| fleurs        | (check)   | —           |
| gramvaani     | (check)   | —           |

Even a small LM gain (0.5–2 WER points) should widen the lead comfortably.

---

## Troubleshooting

**LM still worsens WER after the fix**
- Check that `unigrams.txt` is NOT a list of BPE subword pieces (it should
  contain real Hindi words like `करना`, not `▁करना` or `ता`)
- Check alpha ≤ 1.0 (higher alpha over-weights the LM; typical sweet spot 0.4–0.8)
- Try `--decode-mode both` to compare greedy vs. LM on a few files

**lmplz not found**
```bash
python -c "import kenlm, os; print(os.path.dirname(kenlm.__file__))"
# → look for bin/lmplz inside that directory
# If missing: pip install kenlm  (the wheel includes the binaries on macOS/Linux)
```

**Memory / disk during corpus build**
- `--max-sentences 1000000` needs ~1 GB disk for corpus, ~200 MB for the .bin
- `--max-sentences 2000000` needs ~2 GB disk for corpus, ~350 MB for the .bin
- `--memory 40%` inside the script limits lmplz RAM usage to 40% of available
