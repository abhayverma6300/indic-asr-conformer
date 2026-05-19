#!/usr/bin/env bash
# run_all_benchmarks.sh — Run all ASR benchmarks on CPU.
#
# Evaluates the model on:
#   HuggingFace datasets:
#     - FLEURS Hindi (google/fleurs)
#     - CommonVoice 17 Hindi (mozilla-foundation/common_voice_17_0)
#     - IndicSUPERB Hindi (ai4bharat/IndicSUPERB)
#
#   Vistaar benchmark suite (https://github.com/AI4Bharat/vistaar):
#     - Kathbath          (clean read speech)
#     - Kathbath Hard     (noisy/challenging)
#     - FLEURS            (Vistaar curated version)
#     - CommonVoice       (Vistaar curated version)
#     - IndicTTS          (TTS-quality clean speech)
#     - MUCS              (multilingual challenge speech)
#     - Gramvaani         (conversational rural Hindi — manual download required)
#
# Usage:
#   bash scripts/run_all_benchmarks.sh
#   bash scripts/run_all_benchmarks.sh --max-samples 100   # quick test
#   bash scripts/run_all_benchmarks.sh --skip-hf           # skip HuggingFace datasets
#   bash scripts/run_all_benchmarks.sh --skip-vistaar      # skip Vistaar downloads

set -euo pipefail

LANGUAGE="hi"
PREPROCESSOR="extracted_models/preprocessor.pt"
AM="extracted_models/am_model_cpu.pt"
LM="extracted_models/lm/indic_lm.bin"
RESULTS_DIR="results"
MAX_SAMPLES=""
SKIP_HF=0
SKIP_VISTAAR=0

while [[ $# -gt 0 ]]; do
  case $1 in
    --max-samples)   MAX_SAMPLES="--max-samples $2"; shift 2 ;;
    --skip-hf)       SKIP_HF=1; shift ;;
    --skip-vistaar)  SKIP_VISTAAR=1; shift ;;
    --language)      LANGUAGE="$2"; shift 2 ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done

mkdir -p "$RESULTS_DIR"

echo "============================================================"
echo "  Indic Conformer ASR — Full Benchmark Evaluation"
echo "  Language: $LANGUAGE  |  $(date)"
echo "============================================================"

if [[ $SKIP_HF -eq 0 ]]; then
  echo ""
  echo "━━━ HuggingFace Datasets ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

  echo ""
  echo "▶  FLEURS Hindi"
  python evaluation/eval_cpu.py \
    --dataset fleurs --language "$LANGUAGE" \
    --preprocessor "$PREPROCESSOR" --am "$AM" --lm "$LM" \
    --output "$RESULTS_DIR/hf_fleurs_${LANGUAGE}.json" \
    $MAX_SAMPLES || echo "  ⚠️  FLEURS failed"

  echo ""
  echo "▶  CommonVoice 17 Hindi"
  python evaluation/eval_cpu.py \
    --dataset commonvoice --language "$LANGUAGE" \
    --preprocessor "$PREPROCESSOR" --am "$AM" --lm "$LM" \
    --output "$RESULTS_DIR/hf_commonvoice_${LANGUAGE}.json" \
    $MAX_SAMPLES || echo "  ⚠️  CommonVoice failed"

  echo ""
  echo "▶  IndicSUPERB Hindi"
  python evaluation/eval_cpu.py \
    --dataset indicsuperb --language "$LANGUAGE" \
    --preprocessor "$PREPROCESSOR" --am "$AM" --lm "$LM" \
    --output "$RESULTS_DIR/hf_indicsuperb_${LANGUAGE}.json" \
    $MAX_SAMPLES || echo "  ⚠️  IndicSUPERB failed"
fi

if [[ $SKIP_VISTAAR -eq 0 ]]; then
  echo ""
  echo "━━━ Vistaar Benchmarks ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

  for BENCH in kathbath kathbath_hard fleurs commonvoice indictts mucs; do
    echo ""
    echo "▶  Vistaar / $BENCH"
    python evaluation/eval_vistaar.py \
      --dataset "$BENCH" --language "$LANGUAGE" \
      --preprocessor "$PREPROCESSOR" --am "$AM" --lm "$LM" \
      --output "$RESULTS_DIR/vistaar_${BENCH}_${LANGUAGE}.json" \
      $MAX_SAMPLES || echo "  ⚠️  $BENCH failed — continuing"
  done

  echo ""
  echo "ℹ️   Gramvaani requires manual download."
  echo "     Obtain data and run: python evaluation/eval_vistaar.py --dataset gramvaani ..."
fi

echo ""
echo "============================================================"
echo "  Summary"
echo "============================================================"
python3 - <<PYEOF
import json, glob
from pathlib import Path

files = sorted(glob.glob("$RESULTS_DIR/*.json"))
hdr = f"\n{'Dataset':<32} {'N':>5} {'Greedy WER':>11} {'LM WER':>8} {'LM CER':>8} {'RTF':>6}"
print(hdr)
print("=" * len(hdr.expandtabs()))
for f in files:
    try:
        d = json.loads(Path(f).read_text())
        rows = d.get("results", [d]) if isinstance(d, dict) else [d]
        for r in rows:
            name = r.get("dataset", Path(f).stem)
            # Support old format (single wer) and new (greedy_wer + lm_wer)
            gw = r.get("greedy_wer", r.get("wer", 0))
            lw = r.get("lm_wer",    r.get("wer", 0))
            lc = r.get("lm_cer",    r.get("cer", 0))
            print(f"{name:<32} {r.get('num_samples',0):>5} "
                  f"{gw:>11.2f} {lw:>8.2f} {lc:>8.2f} {r.get('rtf',0):>6.3f}")
    except Exception:
        pass
print()
PYEOF

echo "✅  Done. Results in: $RESULTS_DIR/"
