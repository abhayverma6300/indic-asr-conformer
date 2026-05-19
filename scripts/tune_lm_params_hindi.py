#!/usr/bin/env python3
"""
tune_lm_params_hindi.py — Grid-search alpha + beta for the Hindi KenLM.

Runs CTC beam-search with the new LM over the local Hindi test manifests
and reports WER for every (alpha, beta) combination.  Pick the pair with
the lowest WER across all datasets to use in cpu_infer.py and the Triton
decoder.

Usage
-----
  python scripts/tune_lm_params_hindi.py --lm lm/hindi/hi.bin \\
      --preprocessor extracted_models_v3/preprocessor.pt \\
      --am extracted_models_v3/am_model_cpu.pt

Options
-------
  --lm          Path to KenLM .bin (or .arpa) file  [required]
  --preprocessor  TorchScript preprocessor.pt
  --am            TorchScript am_model_cpu.pt
  --device      cpu | mps  (default: cpu)
  --datasets    Space-separated list; default: kathbath fleurs mucs
  --alpha-range Min Max Step  (default: 0.2 1.2 0.1)
  --beta-range  Min Max Step  (default: 0.5 2.5 0.5)
  --beam-width  (default: 100)
  --output      CSV file for full results (default: lm/hindi/tune_results.csv)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from itertools import product
from pathlib import Path
from typing import List, Tuple
import numpy as np

import numpy as np

# ── WER helper ───────────────────────────────────────────────────────────────

def _wer(ref: str, hyp: str) -> Tuple[int, int]:
    """Return (edit_distance, ref_word_count) using canonical Devanagari normalisation."""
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


# ── Vocabulary helper (same as cpu_infer.py) ─────────────────────────────────

# ── Load models via cpu_infer (handles MPS probe + fallback) ─────────────────

def _load_models(preprocessor_path: str, am_path: str, device: str):
    """Load TorchScript models using cpu_infer's caching + MPS-safe loader."""
    from inference.cpu_infer import load_torchscript
    return load_torchscript(preprocessor_path, am_path, device=device)


# ── Decode one audio file ────────────────────────────────────────────────────

def _get_logits(preprocessor, am, wav_path: str, device: str):
    """Load wav, run preprocessor + AM, return Hindi-sliced log-probs (T, 257)."""
    import torch, torchaudio
    from inference.cpu_infer import VOCAB_START, _ts_am_device

    waveform, sr = torchaudio.load(wav_path)
    if sr != 16000:
        waveform = torchaudio.functional.resample(waveform, sr, 16000)
    waveform = waveform.mean(0, keepdim=True).squeeze(0)   # (T,)
    audio_np = waveform.numpy()

    # Use cpu_infer's load_audio-compatible path
    audio_t  = torch.from_numpy(audio_np).unsqueeze(0)            # (1, T)
    length_t = torch.tensor([audio_np.shape[0]], dtype=torch.int32)

    # Preprocessor always on CPU
    with torch.no_grad():
        features, feat_len = preprocessor(audio_t, length_t)

    # AM on actual device (may have fallen back from mps→cpu)
    am_dev = _ts_am_device or device
    features = features.to(am_dev)
    feat_len = feat_len.to(am_dev)

    with torch.no_grad():
        log_probs = am(features, feat_len.int())   # (1, T, V_full)
    if isinstance(log_probs, (list, tuple)):
        log_probs = log_probs[0]
    log_probs = log_probs.float().cpu()            # (1, T, V_full) on CPU

    start = VOCAB_START.get("hi", 1536)
    # Slice to Hindi 256 BPE tokens + blank (last column)
    log_probs_hi = torch.cat([
        log_probs[:, :, start : start + 256],
        log_probs[:, :, -1:]
    ], dim=-1)
    return log_probs_hi[0].numpy()                 # (T, 257)


# ── Build decoder with given alpha / beta ─────────────────────────────────────

def _build_decoder(lm_path: str, alpha: float, beta: float, unigrams=None):
    from pyctcdecode import build_ctcdecoder
    from inference.cpu_infer import VOCABS

    vocab = list(VOCABS["hi"])
    if "<s>" in vocab:
        vocab.remove("<s>")

    decoder = build_ctcdecoder(
        vocab,
        kenlm_model_path=lm_path,   # pyctcdecode ≥ 0.4 parameter name
        alpha=alpha,
        beta=beta,
        unigrams=unigrams,
    )
    return decoder


def _load_unigrams(lm_path: str, unigrams_arg: str = None, project_root: Path = None):
    """Load unigrams from --unigrams arg, or next to the LM, or lm/hindi/unigrams.txt."""
    candidates = []
    if unigrams_arg:
        candidates.append(Path(unigrams_arg))
    candidates.append(Path(lm_path).with_name("unigrams.txt"))
    if project_root is not None:
        candidates.append(project_root / "lm" / "hindi" / "unigrams.txt")

    for p in candidates:
        if p.exists():
            with open(p, encoding="utf-8") as f:
                words = [line.strip() for line in f if line.strip()]
            print(f"  Loaded {len(words):,} unigrams from {p}")
            return words
    return None


# ── Evaluate over a manifest ──────────────────────────────────────────────────

def _eval_manifest(
    manifest_path: Path,
    preprocessor,
    am,
    decoder,
    device: str,
    beam_width: int,
    max_samples: int = 200,
) -> float:
    """Return WER% over up to max_samples examples from a manifest."""
    total_edits = 0
    total_words = 0
    n = 0
    n_err = 0
    first_err = None

    with open(manifest_path, encoding="utf-8") as f:
        for line in f:
            if n >= max_samples:
                break
            try:
                row = json.loads(line.strip())
            except json.JSONDecodeError:
                continue
            wav = row.get("audio_filepath", "")
            ref = row.get("text", "").strip()
            if not ref:
                continue
            if not Path(wav).exists():
                base = manifest_path.parent.parent.parent  # vistaar_data/
                wav_full = base / wav
                if not wav_full.exists():
                    continue
                wav = str(wav_full)

            try:
                logits = _get_logits(preprocessor, am, wav, device)
                hyp = decoder.decode(logits, beam_width=beam_width)
            except Exception as e:
                n_err += 1
                if first_err is None:
                    first_err = str(e).split("\n")[0][:100]
                continue

            edits, words = _wer(ref, hyp)
            total_edits += edits
            total_words += words
            n += 1

    if n == 0 and first_err:
        print(f"    ⚠  All samples failed. First error: {first_err}", file=sys.stderr)
    return 100.0 * total_edits / max(total_words, 1)


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lm", required=True, help="KenLM .bin or .arpa file")
    parser.add_argument("--preprocessor", default="extracted_models_v3/preprocessor.pt")
    parser.add_argument("--am",           default="extracted_models_v3/am_model_cpu.pt")
    parser.add_argument("--device",       default="cpu", choices=["cpu", "mps"])
    parser.add_argument("--datasets",     nargs="+",
                        default=["kathbath", "fleurs", "mucs"],
                        help="Dataset names to evaluate on")
    parser.add_argument("--alpha-range",  nargs=3, type=float,
                        default=[0.2, 1.2, 0.1], metavar=("MIN","MAX","STEP"))
    parser.add_argument("--beta-range",   nargs=3, type=float,
                        default=[0.5, 2.5, 0.5], metavar=("MIN","MAX","STEP"))
    parser.add_argument("--beam-width",   type=int, default=50,
                        help="Beam width for tuning (default 50 — fast; use 100+ for final eval)")
    parser.add_argument("--max-samples",  type=int, default=200,
                        help="Utterances per manifest per alpha/beta combo (speed vs accuracy)")
    parser.add_argument("--output",       default="lm/hindi/tune_results.csv")
    parser.add_argument("--logit-cache",  default=None,
                        help="Path to pre-computed logit cache (.npz) from compute_hindi_logits.py. "
                             "If provided, skips AM inference entirely (much faster).")
    parser.add_argument("--unigrams",     default=None,
                        help="Unigrams.txt path. Falls back to: next to LM, then lm/hindi/unigrams.txt")
    args = parser.parse_args()

    # Add project root to path so we can import inference.cpu_infer
    project_root = Path(__file__).parent.parent
    sys.path.insert(0, str(project_root))

    lm_path = Path(args.lm)
    if not lm_path.exists():
        sys.exit(f"ERROR: LM not found: {lm_path}")

    # Resolve logit-cache path relative to project_root if not absolute
    logit_cache_path = None
    if args.logit_cache:
        p = Path(args.logit_cache)
        if not p.is_absolute():
            p = project_root / p
        logit_cache_path = p

    # cache: list of (dataset_name, ref_text, logits_numpy)
    cached: List[tuple] = []

    if logit_cache_path is not None and logit_cache_path.exists():
        # ── Fast path: load pre-computed logits from .npz cache ──────────────
        print(f"Loading logit cache from {logit_cache_path} ...")
        npz = np.load(logit_cache_path, allow_pickle=True)
        cache_ds_names = npz["ds_names"]       # (N,) object
        cache_refs     = npz["refs"]            # (N,) object
        flat_logits    = npz["flat_logits"]     # (sum_T, 257) float32
        sizes          = npz["sizes"]           # (N,) int32

        # Split flat_logits back into per-sample arrays
        splits = np.split(flat_logits, np.cumsum(sizes[:-1]))

        requested = set(args.datasets)
        ds_counts: dict = {}
        for ds_name, ref, logits in zip(cache_ds_names, cache_refs, splits):
            ds_name = str(ds_name)
            if ds_name not in requested:
                continue
            cached.append((ds_name, str(ref), logits))
            ds_counts[ds_name] = ds_counts.get(ds_name, 0) + 1

        for ds_name in args.datasets:
            count = ds_counts.get(ds_name, 0)
            print(f"  {ds_name}: {count} samples loaded from cache")

        if not cached:
            sys.exit("No matching samples found in cache for the requested datasets.")

    else:
        # ── Standard path: find manifests and run AM inference ────────────────
        if logit_cache_path is not None:
            print(f"  Warning: logit cache not found at {logit_cache_path}, falling back to AM inference.",
                  file=sys.stderr)

        # Find Hindi manifests
        vistaar_root = project_root / "vistaar_data"
        manifests: List[Path] = []
        for ds in args.datasets:
            m = vistaar_root / ds / "hindi" / "manifest.json"
            if m.exists():
                manifests.append(m)
            else:
                print(f"  Warning: manifest not found, skipping: {m}", file=sys.stderr)

        if not manifests:
            sys.exit("No Hindi manifests found under vistaar_data/")

        print(f"Manifests: {[str(m) for m in manifests]}")
        print(f"LM:        {lm_path}")
        print(f"Device:    {args.device}")
        print()

        # Load AM (uses cpu_infer's cache + MPS probe)
        print("Loading models ...")
        preprocessor, am = _load_models(args.preprocessor, args.am, args.device)

        # ── Pre-compute ALL logits once — AM is the bottleneck, not beam search ─
        # This turns O(combos × samples) AM passes into O(samples) AM passes.
        # Only beam search (fast, ~50ms/sample) reruns per combo.
        print("Pre-computing logits for all samples (AM runs once per sample) ...")
        for manifest in manifests:
            ds_name = manifest.parent.parent.name
            n_ok = n_err = 0
            first_err = None
            with open(manifest, encoding="utf-8") as f:
                for line in f:
                    if n_ok >= args.max_samples:
                        break
                    try:
                        row = json.loads(line.strip())
                    except json.JSONDecodeError:
                        continue
                    wav = row.get("audio_filepath", "")
                    ref = row.get("text", "").strip()
                    if not ref:
                        continue
                    wav_path = Path(wav)
                    if not wav_path.exists():
                        wav_path = manifest.parent.parent.parent / wav
                    if not wav_path.exists():
                        continue
                    try:
                        logits = _get_logits(preprocessor, am, str(wav_path), args.device)
                        cached.append((ds_name, ref, logits))
                        n_ok += 1
                    except Exception as e:
                        n_err += 1
                        if first_err is None:
                            first_err = str(e)[:120]
            print(f"  {ds_name}: {n_ok} ok, {n_err} errors" +
                  (f"  (first: {first_err})" if first_err else ""))

    if not cached:
        sys.exit("No samples cached — check AM path and device.")

    # Load unigrams once — passed to every decoder build so the unk penalty is correct
    unigrams = _load_unigrams(str(lm_path), unigrams_arg=args.unigrams, project_root=project_root)

    # Build alpha/beta grid
    a_min, a_max, a_step = args.alpha_range
    b_min, b_max, b_step = args.beta_range

    def _frange(lo, hi, step):
        vals = []
        v = lo
        while v <= hi + 1e-9:
            vals.append(round(v, 4))
            v += step
        return vals

    alphas = _frange(a_min, a_max, a_step)
    betas  = _frange(b_min, b_max, b_step)
    combos = list(product(alphas, betas))

    # Memory estimate
    logit_bytes = sum(l.nbytes for _, _, l in cached)
    print(f"\n  Cached {len(cached)} logits  ({logit_bytes/1e6:.0f} MB RAM)")
    print(f"  Grid: {len(combos)} combos × {len(cached)} samples  "
          f"(parallel decode_batch per combo)\n")

    # Pre-extract flat lists once — avoids rebuilding each combo iteration
    cached_ds   = [x[0] for x in cached]
    cached_refs = [x[1] for x in cached]
    logits_list = [x[2] for x in cached]

    # Dataset names in cache order (must match cached_ds, not args.datasets order)
    ds_names = list(dict.fromkeys(cached_ds))

    # Fork pool for macOS (spawn context not supported by pyctcdecode)
    import multiprocessing as _mp
    _pool_ctx = _mp.get_context("fork")

    best_wer = float("inf")
    best_params = None

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["alpha", "beta"] + ds_names + ["avg_wer"])

        for i, (alpha, beta) in enumerate(combos):
            t0 = time.time()
            decoder = _build_decoder(str(lm_path), alpha, beta, unigrams=unigrams)

            # Parallel beam search across all samples at once
            with _pool_ctx.Pool() as pool:
                hyps = decoder.decode_batch(pool, logits_list, beam_width=args.beam_width)

            # Accumulate WER per dataset
            ds_edits: dict = {d: [0, 0] for d in ds_names}   # [total_edits, total_words]
            for ds_name, ref, hyp in zip(cached_ds, cached_refs, hyps):
                e, w = _wer(ref, hyp)
                ds_edits[ds_name][0] += e
                ds_edits[ds_name][1] += w

            wers = [round(100 * ds_edits[d][0] / max(ds_edits[d][1], 1), 4)
                    for d in ds_names]
            avg_wer = round(sum(wers) / len(wers), 4)
            elapsed = time.time() - t0

            writer.writerow([alpha, beta] + wers + [avg_wer])
            csvfile.flush()

            marker = " ← best" if avg_wer < best_wer else ""
            print(f"  [{i+1:3d}/{len(combos)}] α={alpha:.2f}  β={beta:.2f}  "
                  f"WERs={wers}  avg={avg_wer:.2f}%  ({elapsed:.1f}s){marker}")

            if avg_wer < best_wer:
                best_wer = avg_wer
                best_params = (alpha, beta)

    print()
    print("════════════════════════════════════════════════════════")
    print(f"  Best params: alpha={best_params[0]}  beta={best_params[1]}")
    print(f"  Best avg WER: {best_wer:.2f}%")
    print(f"  Full results: {out_path}")
    print("════════════════════════════════════════════════════════")
    print()
    print("Update cpu_infer.py _build_ctc_decoder() with these values,")
    print("and extracted_models_v3/decoder/model.py initialize() with:")
    print(f"  self.alpha = {best_params[0]}")
    print(f"  self.beta  = {best_params[1]}")


if __name__ == "__main__":
    main()
