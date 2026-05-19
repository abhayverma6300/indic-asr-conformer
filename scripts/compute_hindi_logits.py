#!/usr/bin/env python3
"""
compute_hindi_logits.py  —  Run AM on Vistaar Hindi datasets and save logits to disk.

Run this ONCE.  The output .npz file can then be reused by eval_lm_from_logits.py
to test any number of LMs without ever touching the AM again.

Usage
-----
  python scripts/compute_hindi_logits.py
  python scripts/compute_hindi_logits.py --device mps
  python scripts/compute_hindi_logits.py --datasets kathbath fleurs mucs gramvaani
  python scripts/compute_hindi_logits.py --max-samples 500  # quick smoke-test
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np



# ── Greedy decode ─────────────────────────────────────────────────────────────

def _greedy(logits: np.ndarray, vocab: list) -> str:
    ids   = np.argmax(logits, axis=-1)
    blank = len(vocab)
    tokens, prev = [], blank
    for idx in ids:
        if idx != blank and idx != prev and idx < len(vocab):
            c = vocab[idx]
            if c not in ("<unk>", "<s>"):   # skip special tokens — same as cpu_infer._greedy_decode
                tokens.append(c)
        prev = idx
    return "".join(tokens).replace("▁", " ").strip()


# ── Load manifest ─────────────────────────────────────────────────────────────

def _load_manifest(path: Path, root: Path, max_n: int) -> List[Tuple[str, str]]:
    samples = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if len(samples) >= max_n:
                break
            try:
                row = json.loads(line.strip())
            except json.JSONDecodeError:
                continue
            text = (row.get("text") or row.get("sentence") or "").strip()
            if not text:
                continue
            wav = Path(row.get("audio_filepath", ""))
            if not wav.exists():
                wav = root / wav
            if wav.exists():
                samples.append((str(wav), text))
    return samples


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--preprocessor", default="extracted_models_v3/preprocessor.pt")
    ap.add_argument("--am",           default="extracted_models_v3/am_model_cpu.pt")
    ap.add_argument("--device",       default="cpu", choices=["cpu", "mps", "cuda"])
    ap.add_argument("--vistaar",      default="vistaar_data")
    ap.add_argument("--datasets",     nargs="+", default=None,
                    help="Subset of dataset names; default: all found under vistaar_data")
    ap.add_argument("--max-samples",  type=int, default=10_000,
                    help="Max utterances per dataset")
    ap.add_argument("--output",       default="lm/hindi/logit_cache.npz",
                    help="Where to save the logit cache")
    args = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root))

    from inference.cpu_infer import load_torchscript, VOCABS, VOCAB_START, _ts_am_device
    import torch, torchaudio

    vistaar = Path(args.vistaar)
    if not vistaar.is_dir():
        vistaar = root / args.vistaar

    # ── Find manifests ────────────────────────────────────────────────────────
    all_manifests = sorted(vistaar.glob("*/hindi/manifest.json"))
    if args.datasets:
        all_manifests = [m for m in all_manifests
                         if m.parent.parent.name in args.datasets]
    if not all_manifests:
        sys.exit("No Hindi manifests found.")

    print()
    print("=" * 60)
    print("  compute_hindi_logits.py — AM inference pass")
    print("=" * 60)
    print(f"  AM       : {args.am}")
    print(f"  Device   : {args.device}")
    print(f"  Datasets : {[m.parent.parent.name for m in all_manifests]}")
    print(f"  Output   : {args.output}")
    print()

    # ── Load AM ───────────────────────────────────────────────────────────────
    print("Loading AM …", flush=True)
    preprocessor, am = load_torchscript(args.preprocessor, args.am, device=args.device)
    from inference.cpu_infer import _ts_am_device as am_device
    vocab_hi = [v for v in VOCABS["hi"] if v != "<s>"]
    start_hi  = VOCAB_START.get("hi", 1536)

    # ── AM forward pass ───────────────────────────────────────────────────────
    print("\nRunning AM forward pass …")
    t_start = time.time()

    # Parallel arrays — built up per sample
    all_ds      = []
    all_refs    = []
    all_greedy  = []
    all_logits  = []   # variable-length, stored as list then concatenated

    for manifest in all_manifests:
        ds = manifest.parent.parent.name
        samples = _load_manifest(manifest, vistaar, args.max_samples)
        print(f"  {ds}: {len(samples):,} samples", flush=True)
        n_ok = n_err = 0
        first_err = None

        for wav_path, ref in samples:
            try:
                waveform, sr = torchaudio.load(wav_path)
                if sr != 16000:
                    waveform = torchaudio.functional.resample(waveform, sr, 16000)
                waveform = waveform.mean(0)
                audio_t  = waveform.unsqueeze(0)
                length_t = torch.tensor([waveform.shape[0]], dtype=torch.int32)

                with torch.no_grad():
                    feats, feat_len = preprocessor(audio_t, length_t)

                dev = am_device or args.device
                with torch.no_grad():
                    logprobs = am(feats.to(dev), feat_len.to(dev).int())
                if isinstance(logprobs, (list, tuple)):
                    logprobs = logprobs[0]
                logprobs = logprobs.float().cpu()

                logits_hi = torch.cat([
                    logprobs[:, :, start_hi : start_hi + 256],
                    logprobs[:, :, -1:]
                ], dim=-1)[0].numpy()   # (T, 257)

                greedy_hyp = _greedy(logits_hi, vocab_hi)

                all_ds.append(ds)
                all_refs.append(ref)
                all_greedy.append(greedy_hyp)
                all_logits.append(logits_hi)
                n_ok += 1

            except Exception as e:
                n_err += 1
                if first_err is None:
                    first_err = str(e).split("\n")[0][:100]

            if (n_ok + n_err) % 200 == 0 and (n_ok + n_err) > 0:
                print(f"    … {n_ok} ok  {n_err} err", flush=True)

        status = f"    → {n_ok} ok"
        if n_err:
            status += f", {n_err} errors"
        if first_err:
            status += f"  (first: {first_err})"
        print(status)

    if not all_logits:
        sys.exit("No samples processed.")

    elapsed = time.time() - t_start
    total_mb = sum(a.nbytes for a in all_logits) / 1e6
    print(f"\n  {len(all_logits):,} samples in {elapsed:.1f}s  ({total_mb:.0f} MB logits)")

    # ── Save .npz ─────────────────────────────────────────────────────────────
    out_path = Path(args.output)
    if not out_path.is_absolute():
        out_path = root / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    flat  = np.concatenate(all_logits, axis=0)          # (sum_T, 257)
    sizes = np.array([a.shape[0] for a in all_logits], dtype=np.int32)

    np.savez_compressed(
        out_path,
        ds_names    = np.array(all_ds,     dtype=object),
        refs        = np.array(all_refs,   dtype=object),
        greedy_hyps = np.array(all_greedy, dtype=object),
        flat_logits = flat,
        sizes       = sizes,
    )

    file_mb = out_path.stat().st_size / 1e6
    print(f"  💾 Saved → {out_path}  ({file_mb:.0f} MB on disk)")
    print()
    print("Now run any LM evaluation without re-running the AM:")
    print(f"  python scripts/eval_lm_from_logits.py --lm lm/hindi/hi.bin")
    print()


if __name__ == "__main__":
    main()
