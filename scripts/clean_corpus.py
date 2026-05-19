#!/usr/bin/env python3
"""
clean_corpus.py  —  Fix ZWJ/ZWNJ and bad unigrams in an existing corpus.txt.

Rewrites corpus.txt in-place (via a temp file) and rebuilds unigrams.txt.
No re-downloading needed.

Usage:
  python scripts/clean_corpus.py --lm-dir lm/hindi/
"""
import argparse, re, unicodedata, sys
from collections import Counter
from pathlib import Path

_ZWX_RE      = re.compile(r"[​‌‍‎‏﻿­]")
_MISC_SYM_RE = re.compile(r"[°…·•–—―※★☆©®™]")
_PUNCT_RE    = re.compile(r"[।॥,;:\"'!?()\[\]{}<>@#$%^&*+=|\\/_~`\-]")
_DIGIT_RE    = re.compile(r"[0-9०-९]")
_ROMAN_RE    = re.compile(r"[a-zA-Z]")
_MULTI_SP    = re.compile(r"  +")


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = _ZWX_RE.sub("", text)
    text = _MISC_SYM_RE.sub(" ", text)
    text = _PUNCT_RE.sub(" ", text)
    text = _DIGIT_RE.sub(" ", text)
    text = _MULTI_SP.sub(" ", text)
    return text.strip()


def is_valid_word(w: str) -> bool:
    if not w or len(w) < 2 or len(w) > 40:
        return False
    if _ROMAN_RE.search(w):
        return False
    if "‌" in w or "‍" in w:   # ZWNJ / ZWJ
        return False
    if unicodedata.category(w[0]) not in ("Lo", "Ll", "Lu", "Lt"):
        return False
    return sum(1 for c in w if "ऀ" <= c <= "ॿ") >= 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lm-dir", default="lm/hindi/")
    ap.add_argument("--min-freq", type=int, default=5)
    args = ap.parse_args()

    lm_dir       = Path(args.lm_dir)
    corpus_path  = lm_dir / "corpus.txt"
    unigrams_path = lm_dir / "unigrams.txt"
    tmp_path     = lm_dir / "corpus.tmp"

    print(f"Cleaning {corpus_path} …", flush=True)

    counter     = Counter()
    kept = dropped = zwx_fixed = 0

    with open(corpus_path, encoding="utf-8") as fin, \
         open(tmp_path,    "w", encoding="utf-8") as fout:
        for i, line in enumerate(fin):
            raw = line.rstrip("\n")
            had_zwx = bool(_ZWX_RE.search(raw))
            text = normalise(raw)
            if not text:
                dropped += 1
                continue
            if had_zwx:
                zwx_fixed += 1
            fout.write(text + "\n")
            kept += 1
            for w in text.split():
                if is_valid_word(w):
                    counter[w] += 1
            if (i + 1) % 500_000 == 0:
                print(f"  … {i+1:,} lines processed", flush=True)

    # Atomically replace corpus
    tmp_path.replace(corpus_path)
    print(f"  ✅ kept {kept:,}  dropped {dropped:,}  ZWJ/ZWNJ fixed {zwx_fixed:,}")

    # Rebuild unigrams
    unigrams = sorted(w for w, c in counter.items() if c >= args.min_freq)
    with open(unigrams_path, "w", encoding="utf-8") as f:
        for w in unigrams:
            f.write(w + "\n")
    print(f"  ✅ unigrams: {len(unigrams):,} words (freq ≥ {args.min_freq})  →  {unigrams_path}")
    print("\nNow run lmplz:")
    print(f"  python scripts/build_hindi_lm.py --skip-collect --lm-dir {args.lm_dir}")


if __name__ == "__main__":
    main()
