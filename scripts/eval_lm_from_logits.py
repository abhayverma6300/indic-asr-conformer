#!/usr/bin/env python3
"""
eval_lm_from_logits.py  —  Test any KenLM against pre-computed AM logits.

The AM never runs here.  Generate the logit cache once with:
  python scripts/compute_hindi_logits.py

Then test as many LMs as you want instantly:
  python scripts/eval_lm_from_logits.py --lm lm/hindi/hi.bin
  python scripts/eval_lm_from_logits.py --lm extracted_models_v3/lm/indic_lm.bin --label "V3-624M"
  python scripts/eval_lm_from_logits.py --lm lm/docker/hi_6gram_on_train.bin --label "Docker-6gram"

Results are saved to --output (JSON).  Each run overwrites or creates the file.
Pass --append to accumulate multiple LM runs into one JSON for side-by-side comparison.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np


# ── WER ───────────────────────────────────────────────────────────────────────

def _greedy(logits: np.ndarray, vocab: list) -> str:
    """Mirrors cpu_infer._greedy_decode — skips <unk>/<s> to match original WER baseline."""
    ids   = np.argmax(logits, axis=-1)
    blank = len(vocab)
    tokens, prev = [], blank
    for idx in ids:
        if idx != blank and idx != prev and idx < len(vocab):
            c = vocab[idx]
            if c not in ("<unk>", "<s>"):
                tokens.append(c)
        prev = idx
    return "".join(tokens).replace("▁", " ").strip()


def _wer(ref: str, hyp: str) -> Tuple[int, int]:
    # Use the canonical normaliser from evaluation/compute_metrics.py —
    # same one that produced the v3 baseline numbers.
    from evaluation.compute_metrics import normalise
    r = normalise(ref, "hi").split()
    h = normalise(hyp, "hi").split()
    d = list(range(len(h) + 1))
    for rw in r:
        nd = [d[0] + 1]
        for j, hw in enumerate(h):
            nd.append(min(d[j + 1] + 1, nd[j] + 1, d[j] + (0 if rw == hw else 1)))
        d = nd
    return d[-1], len(r)


# ── Load logit cache ──────────────────────────────────────────────────────────

def load_cache(path: Path):
    """
    Returns:
        ds_names: list[str]
        refs    : list[str]
        logits  : list[np.ndarray]  each shape (T, 257)
    """
    data     = np.load(path, allow_pickle=True)
    ds_names = [str(x) for x in data["ds_names"]]
    refs     = [str(x) for x in data["refs"]]
    flat     = data["flat_logits"]
    sizes    = data["sizes"]

    logits = []
    offset = 0
    for T in sizes:
        logits.append(flat[offset : offset + int(T)])
        offset += int(T)

    return ds_names, refs, logits


# ── WER table helpers ─────────────────────────────────────────────────────────

def _compute_wer_table(ds_names, refs, hyps):
    """Return list of (dataset, wer_pct, n_samples)."""
    unique_ds = list(dict.fromkeys(ds_names))
    rows = []
    for ds in unique_ds:
        idxs = [i for i, d in enumerate(ds_names) if d == ds]
        total_e = total_w = 0
        for i in idxs:
            e, w = _wer(refs[i], hyps[i])
            total_e += e
            total_w += w
        wer = 100.0 * total_e / max(total_w, 1)
        rows.append((ds, wer, len(idxs)))
    return rows


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--logits",    default="lm/hindi/logit_cache.npz",
                    help="Path to logit cache produced by compute_hindi_logits.py")
    ap.add_argument("--lm",        required=True,
                    help="KenLM .bin (or .arpa) file to evaluate")
    ap.add_argument("--label",     default=None,
                    help="Human-readable label for this LM (default: filename)")
    ap.add_argument("--alpha",     type=float, default=0.3)
    ap.add_argument("--beta",      type=float, default=1.0)
    ap.add_argument("--beam-width",type=int,   default=100)
    ap.add_argument("--output",    default="results/vistaar_results_lm.json",
                    help="Where to write/update results JSON")
    ap.add_argument("--unigrams",  default=None,
                    help="Path to unigrams.txt to use (default: look next to --lm, "
                         "then fall back to lm/hindi/unigrams.txt)")
    ap.add_argument("--append",    action="store_true",
                    help="Add this LM's results to an existing JSON instead of overwriting")
    ap.add_argument("--datasets",  nargs="+", default=None,
                    help="Only score these datasets (default: all in cache)")
    args = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root))

    label = args.label or Path(args.lm).name

    # ── Load vocab (needed for unigrams) ──────────────────────────────────────
    from inference.cpu_infer import VOCABS
    vocab_hi = [v for v in VOCABS["hi"] if v != "<s>"]

    # ── Load cache ────────────────────────────────────────────────────────────
    cache_path = Path(args.logits)
    if not cache_path.is_absolute():
        cache_path = root / cache_path
    if not cache_path.exists():
        sys.exit(
            f"ERROR: logit cache not found: {cache_path}\n"
            f"Run first:  python scripts/compute_hindi_logits.py"
        )

    print(f"\nLoading logit cache: {cache_path} …", flush=True)
    ds_names, refs, logits = load_cache(cache_path)

    # Filter datasets if requested
    if args.datasets:
        keep = set(args.datasets)
        idxs    = [i for i, d in enumerate(ds_names) if d in keep]
        ds_names = [ds_names[i] for i in idxs]
        refs     = [refs[i]     for i in idxs]
        logits   = [logits[i]   for i in idxs]

    n = len(logits)
    mb = sum(a.nbytes for a in logits) / 1e6
    print(f"  {n:,} samples  ({mb:.0f} MB)  datasets: {list(dict.fromkeys(ds_names))}")

    # Recompute greedy live from raw logits (never trust cached strings)
    greedy_hyps = [_greedy(l, vocab_hi) for l in logits]
    print(f"  Greedy decoded {n:,} samples\n")

    # ── Build decoder ─────────────────────────────────────────────────────────
    lm_path  = Path(args.lm)
    if not lm_path.is_absolute():
        lm_path = root / lm_path
    if not lm_path.exists():
        sys.exit(f"ERROR: LM not found: {lm_path}")

    from pyctcdecode import build_ctcdecoder

    # Unigram resolution order:
    #   1. --unigrams flag (explicit override)
    #   2. unigrams.txt next to the LM file
    #   3. lm/hindi/unigrams.txt (our best corpus-derived list, 200k+)
    def _resolve_unigrams(explicit, lm_path, root):
        candidates = []
        if explicit:
            candidates.append(Path(explicit) if Path(explicit).is_absolute() else root / explicit)
        candidates.append(lm_path.with_name("unigrams.txt"))
        candidates.append(root / "lm" / "hindi" / "unigrams.txt")
        for p in candidates:
            if p.exists():
                return p
        return None

    uni_path = _resolve_unigrams(args.unigrams, lm_path, root)
    unigrams = None
    if uni_path:
        with open(uni_path, encoding="utf-8") as f:
            unigrams = [l.strip() for l in f if l.strip()]
        print(f"  📖 {len(unigrams):,} unigrams from {uni_path}")

    print(f"  Building decoder  [{label}]  α={args.alpha}  β={args.beta} …", flush=True)
    decoder = build_ctcdecoder(
        vocab_hi,
        kenlm_model_path=str(lm_path),
        alpha=args.alpha,
        beta=args.beta,
        unigrams=unigrams,
    )

    # ── Beam search (parallel) ────────────────────────────────────────────────
    print(f"  Beam search (beam={args.beam_width}, all CPU cores) …", flush=True)
    t0 = time.time()
    import multiprocessing as _mp
    ctx = _mp.get_context("fork")   # macOS default is "spawn" which pyctcdecode doesn't support
    with ctx.Pool() as pool:
        lm_hyps = decoder.decode_batch(pool, logits, beam_width=args.beam_width)
    elapsed = time.time() - t0
    print(f"  Done in {elapsed:.1f}s  ({elapsed / n * 1000:.0f}ms/sample)\n")

    # ── WER tables ────────────────────────────────────────────────────────────
    greedy_rows = _compute_wer_table(ds_names, refs, greedy_hyps)
    lm_rows     = _compute_wer_table(ds_names, refs, lm_hyps)
    lm_map      = {ds: wer for ds, wer, _ in lm_rows}

    print("=" * 65)
    print(f"  {'Dataset':<22}  {'Greedy':>8}  {label:>12}  {'Δ':>9}  {'N':>6}")
    print(f"  {'-'*22}  {'-'*8}  {'-'*12}  {'-'*9}  {'-'*6}")
    for ds, g_wer, n_samp in greedy_rows:
        lw  = lm_map.get(ds, float("nan"))
        d   = lw - g_wer
        arr = "↓" if d < -0.05 else ("↑" if d > 0.05 else "→")
        print(f"  {ds:<22}  {g_wer:>7.2f}%  {lw:>11.2f}%  {arr}{abs(d):>7.2f}pp  {n_samp:>6}")

    avg_g = sum(r[1] for r in greedy_rows) / len(greedy_rows)
    avg_l = sum(r[1] for r in lm_rows)     / len(lm_rows)
    d     = avg_l - avg_g
    arr   = "↓" if d < -0.05 else ("↑" if d > 0.05 else "→")
    print(f"  {'-'*22}  {'-'*8}  {'-'*12}  {'-'*9}  {'-'*6}")
    print(f"  {'AVERAGE':<22}  {avg_g:>7.2f}%  {avg_l:>11.2f}%  {arr}{abs(d):>7.2f}pp")
    print("=" * 65)
    print()

    # ── Save / append results JSON ────────────────────────────────────────────
    out_path = Path(args.output)
    if not out_path.is_absolute():
        out_path = root / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Load existing if appending
    existing = {}
    if args.append and out_path.exists():
        with open(out_path, encoding="utf-8") as f:
            existing = json.load(f)

    # Build per-dataset results keyed by dataset name
    results_by_ds = existing.get("results_by_dataset", {})
    for ds, g_wer, n_samp in greedy_rows:
        entry = results_by_ds.setdefault(ds, {"num_samples": n_samp, "greedy_wer": round(g_wer, 4), "lm_runs": {}})
        entry["lm_runs"][label] = {
            "lm_path":   str(lm_path),
            "alpha":     args.alpha,
            "beta":      args.beta,
            "beam_width": args.beam_width,
            "lm_wer":    round(lm_map[ds], 4),
            "delta_pp":  round(lm_map[ds] - g_wer, 4),
        }

    out_json = {
        "language": "hi",
        "logit_cache": str(cache_path),
        "results_by_dataset": results_by_ds,
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2, ensure_ascii=False)
    print(f"  Results {'appended to' if args.append else 'saved →'} {out_path}")


if __name__ == "__main__":
    main()
