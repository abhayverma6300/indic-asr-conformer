"""
eval_commonvoice.py — Mozilla Common Voice evaluation via Triton.

Usage:
    python evaluation/eval_commonvoice.py --language hi --version 17.0
    python evaluation/eval_commonvoice.py --language hi bn --max-samples 500

Note: Common Voice requires HuggingFace login:
    huggingface-cli login
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from evaluation.compute_metrics import compute_wer, compute_cer, EvalResult, print_results_table
from evaluation.triton_eval_base import run_dataset_eval

try:
    from datasets import load_dataset
except ImportError:
    raise SystemExit("pip install datasets")

CV_LANG_MAP = {
    "hi": "hi", "bn": "bn", "ta": "ta", "te": "te",
    "mr": "mr", "gu": "gu", "kn": "kn", "ml": "ml",
    "pa": "pa", "ur": "ur",
}


def evaluate_language(language: str, cv_version: str, triton_url: str,
                      max_samples: int | None, model_name: str | None) -> EvalResult | None:
    cv_lang = CV_LANG_MAP.get(language)
    if not cv_lang:
        print(f"⚠️  No Common Voice subset for '{language}'"); return None

    ds_name = f"mozilla-foundation/common_voice_{cv_version.replace('.', '_')}"
    print(f"\n📥  Common Voice {cv_version} / {cv_lang} (test split) ...")
    try:
        ds = load_dataset(ds_name, cv_lang, split="test", trust_remote_code=True, token=True)
    except Exception as e:
        print(f"❌  {e}\n    Run: huggingface-cli login")
        return None

    samples = [
        {
            "id": s.get("path", i),
            "audio": s["audio"]["array"],
            "sr": s["audio"]["sampling_rate"],
            "reference": s["sentence"],
        }
        for i, s in enumerate(ds)
    ]

    print(f"🎙️  {len(samples)} samples → Triton @ {triton_url}")
    refs, hyps, details, errors = run_dataset_eval(
        samples, triton_url, model_name, max_samples)

    wer = compute_wer(refs, hyps, language)
    cer = compute_cer(refs, hyps, language)
    rtf = sum(d["rtf"] for d in details) / max(len(details), 1)
    r = EvalResult(f"CommonVoice-{cv_version}", language, len(details), wer, cer, rtf, errors, details)
    print(r)
    return r


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--language", nargs="+", default=["hi"])
    parser.add_argument("--version", default="17.0")
    parser.add_argument("--triton-url", default="localhost:8000")
    parser.add_argument("--model", default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--output", default="results/commonvoice_results.json")
    args = parser.parse_args()

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    results = [r for lang in args.language
               if (r := evaluate_language(lang, args.version, args.triton_url,
                                          args.max_samples, args.model))]
    print_results_table(results)

    out = [{"dataset": r.dataset, "language": r.language, "num_samples": r.num_samples,
            "wer": round(r.wer, 4), "cer": round(r.cer, 4), "rtf": round(r.rtf, 4),
            "errors": r.errors} for r in results]
    Path(args.output).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\n💾  {args.output}")


if __name__ == "__main__":
    main()
