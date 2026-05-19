"""
eval_fleurs.py — Evaluate the Indic Conformer model on Google FLEURS via Triton.

Usage:
    # Start server first:
    bash scripts/start_server.sh

    # Then run eval:
    python evaluation/eval_fleurs.py --language hi
    python evaluation/eval_fleurs.py --language hi bn ta --max-samples 100
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from evaluation.compute_metrics import compute_wer, compute_cer, EvalResult, print_results_table
from evaluation.triton_eval_base import run_dataset_eval, ENSEMBLE_MODEL

try:
    from datasets import load_dataset
except ImportError:
    raise SystemExit("pip install datasets")

FLEURS_LANG_MAP = {
    "hi": "hi_in", "bn": "bn_in", "ta": "ta_in", "te": "te_in",
    "mr": "mr_in", "gu": "gu_in", "kn": "kn_in", "ml": "ml_in",
    "pa": "pa_in", "or": "or_in", "as": "as_in", "ur": "ur_pk",
    "ne": "ne_np",
}


def evaluate_language(language: str, triton_url: str, max_samples: int | None,
                      model_name: str | None) -> EvalResult | None:
    fleurs_name = FLEURS_LANG_MAP.get(language)
    if not fleurs_name:
        print(f"⚠️  No FLEURS subset for '{language}'"); return None

    print(f"\n📥  FLEURS {fleurs_name} (test split) ...")
    ds = load_dataset("google/fleurs", fleurs_name, split="test", trust_remote_code=True)

    samples = [
        {
            "id": s.get("id", i),
            "audio": s["audio"]["array"],
            "sr": s["audio"]["sampling_rate"],
            "reference": s["transcription"],
        }
        for i, s in enumerate(ds)
    ]

    print(f"🎙️  {len(samples)} samples → Triton @ {triton_url}  lang={language}")
    refs, hyps, details, errors = run_dataset_eval(
        samples, language, triton_url, model_name or ENSEMBLE_MODEL, max_samples)

    wer = compute_wer(refs, hyps, language)
    cer = compute_cer(refs, hyps, language)
    rtf = sum(d["rtf"] for d in details) / max(len(details), 1)
    r = EvalResult("FLEURS", language, len(details), wer, cer, rtf, errors, details)
    print(r)
    return r


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--language", nargs="+", default=["hi"])
    parser.add_argument("--triton-url", default="localhost:8000")
    parser.add_argument("--model", default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--output", default="results/fleurs_results.json")
    args = parser.parse_args()

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    results = [r for lang in args.language
               if (r := evaluate_language(lang, args.triton_url, args.max_samples, args.model))]
    print_results_table(results)

    out = [{"dataset": r.dataset, "language": r.language, "num_samples": r.num_samples,
            "wer": round(r.wer, 4), "cer": round(r.cer, 4), "rtf": round(r.rtf, 4),
            "errors": r.errors, "details": r.details} for r in results]
    Path(args.output).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\n💾  {args.output}")


if __name__ == "__main__":
    main()
