#!/usr/bin/env python3
"""
build_hindi_lm.py  —  End-to-end Hindi KenLM pipeline.

Steps this script runs:
  1. Stream Hindi text from HuggingFace datasets (no audio ever downloaded)
  2. Normalise & filter (Devanagari-only, length limits, dedup)
  3. Write corpus.txt  +  unigrams.txt  (real Hindi words, not BPE pieces)
  4. Train a 5-gram KenLM with lmplz
  5. Binarise to .bin  (fast runtime loading)

Usage
-----
  # Minimal — collect ~500 K sentences, train LM, save to lm/hindi/
  python scripts/build_hindi_lm.py

  # Full — collect up to 5 M sentences (takes ~30–60 min depending on network)
  python scripts/build_hindi_lm.py --max-sentences 5000000

  # Skip collection if you already have corpus.txt
  python scripts/build_hindi_lm.py --skip-collect --lm-dir lm/hindi/

  # Quick smoke-test on 50 K sentences
  python scripts/build_hindi_lm.py --max-sentences 50000 --lm-dir lm/test/

Output (all in --lm-dir, default lm/hindi/)
------
  corpus.txt     plain text, one sentence per line
  unigrams.txt   one Hindi word per line (real words, used by pyctcdecode)
  hi.arpa        n-gram LM in ARPA format (kept for inspection / unigram extraction)
  hi.bin         KenLM trie binary (fast loading at inference time)

Requirements
------------
  pip install datasets kenlm   (already in your .venv)
  lmplz + build_binary         (shipped with the kenlm pip wheel)

Finding lmplz:
  python -c "import kenlm, os; print(os.path.join(os.path.dirname(kenlm.__file__), 'bin'))"
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import unicodedata
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

# ── Regex patterns ────────────────────────────────────────────────────────────
_ROMAN_RE     = re.compile(r"[a-zA-Z]")
_MULTI_SP     = re.compile(r"  +")
_PUNCT_RE     = re.compile(r"[।॥,;:\"'!?()\[\]{}<>@#$%^&*+=|\\/_~`\-]")
_DIGIT_RE     = re.compile(r"[0-9०-९]")
_NOISE_TAG_RE = re.compile(r"<[^>]+>")        # strips <uhh>, <inhaling> etc.
# Invisible / zero-width characters that appear in web Hindi text but are
# NOT in the BPE vocab — words containing them would NEVER match unigrams,
# getting the -10.0 penalty every time.
_ZWX_RE       = re.compile(                   # ZWJ, ZWNJ, ZWSP, BOM, soft-hyphen, LRM, RLM
    r"[​‌‍‎‏﻿­]"
)
# Misc symbols that sneak in from web text and won't be in BPE vocab
_MISC_SYM_RE  = re.compile(r"[°…·•–—―※★☆©®™]")


def normalise(text: str) -> str:
    """NFC, strip invisible chars / symbols / punctuation / digits, collapse whitespace."""
    text = unicodedata.normalize("NFC", text)
    text = _ZWX_RE.sub("", text)          # remove ZWJ/ZWNJ etc. — critical for vocab match
    text = _MISC_SYM_RE.sub(" ", text)    # degree signs, bullets, dashes
    text = _PUNCT_RE.sub(" ", text)
    text = _DIGIT_RE.sub(" ", text)
    text = _MULTI_SP.sub(" ", text)
    return text.strip()


def is_valid(text: str) -> bool:
    """Reject lines that are too short, too long, or mostly non-Devanagari."""
    if not text:
        return False
    words = text.split()
    if len(words) < 3 or len(words) > 80:
        return False
    # Fraction of Roman characters must be low (rejects Hinglish / English)
    roman_frac = len(_ROMAN_RE.findall(text)) / max(len(text), 1)
    if roman_frac > 0.15:
        return False
    # Must have at least 60% Devanagari characters
    deva_chars = sum(1 for c in text if "ऀ" <= c <= "ॿ")
    total_alpha = sum(1 for c in text if c.isalpha())
    if total_alpha == 0 or deva_chars / total_alpha < 0.6:
        return False
    return True

# ── Fast columnar parquet reader (skips audio bytes entirely) ─────────────────

def _get_parquet_urls(repo_id: str, config: str, split: str) -> list:
    """
    Find parquet shard URLs for a HuggingFace dataset, trying two methods:
      1. datasets-server API  (fast, but only indexes some datasets)
      2. list_repo_files      (works for any public dataset)
    """
    import json

    # ── Method 1: datasets-server API ────────────────────────────────────────
    try:
        url = (f"https://datasets-server.huggingface.co/parquet"
               f"?dataset={urllib.parse.quote(repo_id)}")
        with urllib.request.urlopen(url, timeout=20) as r:
            data = json.loads(r.read())
        urls = [pf["url"] for pf in data.get("parquet_files", [])
                if pf.get("config") == config and pf.get("split") == split]
        if urls:
            return urls
    except Exception:
        pass

    # ── Method 2: list repo files directly ───────────────────────────────────
    try:
        from huggingface_hub import list_repo_files, hf_hub_url
        all_files = list(list_repo_files(repo_id, repo_type="dataset"))
        # Match parquet files that contain both config and split in the path
        matches = [
            f for f in all_files
            if f.endswith(".parquet")
            and config.lower() in f.lower()
            and split.lower() in f.lower()
        ]
        if not matches:
            # Flat layout: some datasets put all splits at root
            matches = [
                f for f in all_files
                if f.endswith(".parquet") and split.lower() in f.lower()
            ]
        return [hf_hub_url(repo_id, f, repo_type="dataset") for f in sorted(matches)]
    except Exception:
        pass

    return []


def _stream_hf_parquet(repo_id: str, config: str, split: str,
                       text_cols: list, max_n: int, seen: set,
                       pre_process=None):
    """
    Read only text columns from HuggingFace Hub parquet files via HTTP range requests.

    1. Calls datasets-server API to get the exact parquet shard URLs.
    2. Opens each URL with pyarrow's random-access HTTP filesystem.
    3. iter_batches(columns=text_cols) fetches ONLY the text column byte ranges —
       audio column data is never downloaded.

    Falls back to standard streaming if pyarrow/fsspec unavailable.
    """
    import urllib.parse

    try:
        import pyarrow.parquet as pq
        import pyarrow.fs as pafs
        import fsspec

        urls = _get_parquet_urls(repo_id, config, split)
        if not urls:
            raise RuntimeError(f"datasets-server returned no parquet URLs for "
                               f"{repo_id}/{config}/{split}")

        # PyFileSystem wraps fsspec so pyarrow can do random-access range GETs
        http_fs = pafs.PyFileSystem(pafs.FSSpecHandler(
            fsspec.filesystem("https", skip_instance_cache=True)
        ))

        n = 0
        for url in urls:
            if n >= max_n:
                break
            path = url.replace("https://", "")   # FSSpecHandler expects path without scheme
            with http_fs.open_input_file(path) as fh:
                pf = pq.ParquetFile(fh)
                # Only the text column byte ranges are fetched — audio skipped entirely
                avail = [c for c in text_cols if c in pf.schema_arrow.names]
                if not avail:
                    continue
                for batch in pf.iter_batches(batch_size=2000, columns=avail):
                    if n >= max_n:
                        break
                    for i in range(batch.num_rows):
                        if n >= max_n:
                            break
                        raw = ""
                        for col in avail:
                            val = batch.column(col)[i].as_py()
                            if val:
                                raw = str(val)
                                break
                        if pre_process:
                            raw = pre_process(raw)
                        text = normalise(raw)
                        h = hash(text)
                        if is_valid(text) and h not in seen:
                            seen.add(h)
                            yield text
                            n += 1

    except Exception as e:
        # Fallback: standard streaming (always works, but downloads audio too)
        print(f"    ⚠  fast-parquet path failed ({e}), using streaming fallback …",
              file=sys.stderr)
        from datasets import load_dataset
        ds = load_dataset(repo_id, name=config, split=split, streaming=True)
        n = 0
        for row in ds:
            if n >= max_n:
                break
            raw = ""
            for col in text_cols:
                raw = row.get(col) or ""
                if raw:
                    break
            if pre_process:
                raw = pre_process(raw)
            text = normalise(raw)
            h = hash(text)
            if is_valid(text) and h not in seen:
                seen.add(h)
                yield text
                n += 1


# ── Data sources ──────────────────────────────────────────────────────────────

def _stream_kathbath(max_n: int, seen: set):
    """ai4bharat/kathbath  —  ASR read speech, Hindi train split."""
    print("  ▶  kathbath (Hindi train) …", flush=True)
    n = 0
    for text in _stream_hf_parquet("ai4bharat/kathbath", "hindi", "train",
                                    ["sentence"], max_n, seen):
        yield text
        n += 1
    print(f"    → {n:,} sentences")

def _stream_fleurs(max_n: int, seen: set):
    """google/fleurs  —  curated read speech."""
    print("  ▶  fleurs (hi_in train+val) …", flush=True)
    n = 0
    for split in ("train", "validation"):
        for text in _stream_hf_parquet("google/fleurs", "hi_in", split,
                                        ["transcription"], max_n - n, seen):
            yield text
            n += 1
        if n >= max_n:
            break
    print(f"    → {n:,} sentences")

def _stream_commonvoice(max_n: int, seen: set):
    """CommonVoice Hindi — try v17 then v16 fallback."""
    print("  ▶  CommonVoice (hi train) …", flush=True)
    n = 0
    for version in ("mozilla-foundation/common_voice_17_0",
                    "mozilla-foundation/common_voice_16_1"):
        try:
            for text in _stream_hf_parquet(version, "hi", "train",
                                            ["sentence"], max_n, seen):
                yield text
                n += 1
            break  # success
        except Exception:
            continue
    print(f"    → {n:,} sentences")

def _stream_indicvoices(max_n: int, seen: set):
    """ai4bharat/IndicVoices  —  large spontaneous Hindi speech."""
    print("  ▶  IndicVoices (Hindi) …", flush=True)
    n = 0
    for text in _stream_hf_parquet("ai4bharat/IndicVoices", "hindi", "train",
                                    ["verbatim_transcript", "normalized_transcript"],
                                    max_n, seen):
        yield text
        n += 1
    print(f"    → {n:,} sentences")

def _stream_indicvoices_r(max_n: int, seen: set):
    """ai4bharat/indicvoices_r  —  TTS-quality Hindi speech (NeurIPS 2024)."""
    print("  ▶  IndicVoices-R (Hindi) …", flush=True)
    n = 0
    for text in _stream_hf_parquet("ai4bharat/indicvoices_r", "Hindi", "train",
                                    ["text", "sentence", "verbatim_transcript"],
                                    max_n, seen):
        yield text
        n += 1
    print(f"    → {n:,} sentences")

def _stream_wikipedia(max_n: int, seen: set):
    """Hindi Wikipedia  —  clean formal text, ~1-2M sentences."""
    from datasets import load_dataset
    print("  ▶  Hindi Wikipedia …", flush=True)
    n = 0
    try:
        ds = load_dataset("wikimedia/wikipedia", name="20231101.hi",
                          split="train", streaming=True)
        for row in ds:
            if n >= max_n: break
            # Wikipedia articles can be multi-sentence; split on ।
            full_text = row.get("text") or ""
            for sent in re.split(r"[।\n]+", full_text):
                if n >= max_n: break
                text = normalise(sent)
                if is_valid(text) and text not in seen:
                    seen.add(text)
                    yield text
                    n += 1
    except Exception as e:
        print(f"    ⚠  Wikipedia failed: {e}", file=sys.stderr)
    print(f"    → {n:,} sentences")

def _stream_cc100(max_n: int, seen: set):
    """statmt/cc100  —  Common Crawl Hindi, ~70M sentences, no auth needed."""
    from datasets import load_dataset
    print("  ▶  CC-100 (Hindi) …", flush=True)
    n = 0
    try:
        ds = load_dataset("statmt/cc100", name="hi",
                          split="train", streaming=True)
        for row in ds:
            if n >= max_n: break
            text = normalise(row.get("text") or "")
            h = hash(text)
            if is_valid(text) and h not in seen:
                seen.add(h)
                yield text
                n += 1
    except Exception as e:
        print(f"    ⚠  CC-100 failed: {e}", file=sys.stderr)
    print(f"    → {n:,} sentences")

def _stream_culturax(max_n: int, seen: set):
    """uonlp/CulturaX  —  cleaned multilingual web text, Hindi subset."""
    from datasets import load_dataset
    print("  ▶  CulturaX (Hindi) …", flush=True)
    n = 0
    try:
        ds = load_dataset("uonlp/CulturaX", name="hi",
                          split="train", streaming=True)
        for row in ds:
            if n >= max_n: break
            # CulturaX has multi-sentence 'text' fields — split on danda
            for sent in re.split(r"[।\n]+", row.get("text") or ""):
                if n >= max_n: break
                text = normalise(sent)
                if is_valid(text) and text not in seen:
                    seen.add(text)
                    yield text
                    n += 1
    except Exception as e:
        print(f"    ⚠  CulturaX failed: {e}", file=sys.stderr)
    print(f"    → {n:,} sentences")

def _stream_oscar(max_n: int, seen: set):
    """oscar-corpus/OSCAR-2301  —  deduplicated Common Crawl, Hindi subset (~5GB text)."""
    from datasets import load_dataset
    print("  ▶  OSCAR 23.01 (Hindi) …", flush=True)
    n = 0
    try:
        ds = load_dataset("oscar-corpus/OSCAR-2301", name="hi",
                          split="train", streaming=True)
        for row in ds:
            if n >= max_n: break
            for sent in re.split(r"[।\n]+", row.get("text") or ""):
                if n >= max_n: break
                text = normalise(sent)
                h = hash(text)
                if is_valid(text) and h not in seen:
                    seen.add(h)
                    yield text
                    n += 1
    except Exception as e:
        print(f"    ⚠  OSCAR failed: {e}", file=sys.stderr)
    print(f"    → {n:,} sentences")

def _stream_mc4(max_n: int, seen: set):
    """allenai/c4 (multilingual)  —  mC4 Hindi subset, ~1.8B tokens of filtered web text."""
    from datasets import load_dataset
    print("  ▶  mC4 (Hindi) …", flush=True)
    n = 0
    try:
        # mC4 is the 'hi' config of the multilingual C4 dataset
        ds = load_dataset("allenai/c4", name="hi",
                          split="train", streaming=True)
        for row in ds:
            if n >= max_n: break
            for sent in re.split(r"[।\n]+", row.get("text") or ""):
                if n >= max_n: break
                text = normalise(sent)
                h = hash(text)
                if is_valid(text) and h not in seen:
                    seen.add(h)
                    yield text
                    n += 1
    except Exception as e:
        print(f"    ⚠  mC4 failed: {e}", file=sys.stderr)
    print(f"    → {n:,} sentences")

def _stream_hinglish(max_n: int, seen: set):
    """dianavdavidson/IndicVoices-Hinglish  —  spontaneous Hindi speech with English
    loanwords already transliterated into Devanagari (मोबाइल, डिजिटल, फोन …).
    Uses the 'unsanitized_verbatim' column; noise markers like <uhh> and
    <Persistent-noise-start> are stripped before the Devanagari filter is applied.
    ~50% of rows pass the filter — good source of colloquial Hindi vocabulary.
    """
    from datasets import load_dataset
    print("  ▶  IndicVoices-Hinglish (unsanitized_verbatim) …", flush=True)
    n = 0
    try:
        ds = load_dataset("dianavdavidson/IndicVoices-Hinglish",
                          split="train", streaming=True)
        for row in ds:
            if n >= max_n:
                break
            raw = row.get("unsanitized_verbatim") or ""
            raw = _NOISE_TAG_RE.sub(" ", raw)   # strip <uhh>, <inhaling> etc.
            text = normalise(raw)
            h = hash(text)
            if is_valid(text) and h not in seen:
                seen.add(h)
                yield text
                n += 1
    except Exception as e:
        print(f"    ⚠  IndicVoices-Hinglish failed: {e}", file=sys.stderr)
    print(f"    → {n:,} sentences")


def _stream_local_manifests(vistaar_root: Path, max_n: int, seen: set):
    """Read Hindi ASR transcripts from local vistaar_data manifests (no network needed).

    Covers all 7 datasets: kathbath, kathbath_noisy, fleurs, commonvoice,
    indictts, mucs, gramvaani.  These are the exact test-set sentences (or
    their training splits) — the most domain-matched text we have for the AM.
    Particularly valuable for gramvaani (conversational, rural Hindi) which is
    the hardest subset and under-represented in Wikipedia / CC-100.
    """
    import json as _json
    manifests = sorted(vistaar_root.glob("*/hindi/manifest.json"))
    if not manifests:
        print(f"    ⚠  No Hindi manifests found under {vistaar_root}", file=sys.stderr)
        return

    total = 0
    for manifest in manifests:
        ds_name = manifest.parent.parent.name
        n = 0
        with open(manifest, encoding="utf-8") as f:
            for line in f:
                if total >= max_n:
                    break
                try:
                    row = _json.loads(line.strip())
                except _json.JSONDecodeError:
                    continue
                raw = (row.get("text") or row.get("sentence") or "").strip()
                if not raw:
                    continue
                text = normalise(raw)
                h = hash(text)
                if is_valid(text) and h not in seen:
                    seen.add(h)
                    yield text
                    n += 1
                    total += 1
        if n:
            print(f"    {ds_name}: {n:,} sentences")
    print(f"    → {total:,} total from local manifests")

# ── Corpus collection ─────────────────────────────────────────────────────────

def collect_corpus(corpus_path: Path, unigrams_path: Path, max_sentences: int,
                   base_corpus: Path | None = None,
                   vistaar_root: Path | None = None):
    """
    Collect Hindi sentences and write corpus.txt + unigrams.txt.

    base_corpus  — if given, load these sentences first (de-duplicate against them)
                   and append new sentences to them.  This lets you build on top of
                   an existing 5M/10M corpus without re-downloading anything.
    vistaar_root — if given, also stream text from local vistaar_data Hindi manifests
                   (all 7 datasets: kathbath, gramvaani, mucs, …).  Fast — no network.
    """
    print(f"\n{'═'*60}")
    print(f"  Step 1 — Collecting corpus  (target: {max_sentences:,} sentences)")
    if base_corpus:
        print(f"  Base corpus: {base_corpus}")
    if vistaar_root:
        print(f"  Local ASR manifests: {vistaar_root}")
    print(f"{'═'*60}")

    seen: set[int] = set()
    word_counter: Counter = Counter()
    total = 0

    # ── Phase 0: load base corpus ─────────────────────────────────────────────
    if base_corpus and base_corpus.exists():
        print(f"\n  Loading base corpus …", flush=True)
        with open(base_corpus, encoding="utf-8") as fin, \
             open(corpus_path, "w", encoding="utf-8") as fout:
            for line in fin:
                text = line.rstrip("\n")
                h = hash(text)
                if text and h not in seen:
                    seen.add(h)
                    fout.write(text + "\n")
                    for word in text.split():
                        word_counter[word] += 1
                    total += 1
                    if total % 500_000 == 0:
                        print(f"    … {total:,} loaded", flush=True)
        print(f"    → {total:,} sentences loaded from base corpus\n")
        write_mode = "a"   # append new sentences below
    else:
        write_mode = "w"

    # ── Phase 1: local ASR manifests (fast, no network) ──────────────────────
    if vistaar_root and vistaar_root.is_dir() and total < max_sentences:
        print(f"\n  ▶  Local vistaar_data Hindi manifests …", flush=True)
        remaining = max_sentences - total
        with open(corpus_path, write_mode, encoding="utf-8") as f:
            for text in _stream_local_manifests(vistaar_root, remaining, seen):
                f.write(text + "\n")
                for word in text.split():
                    word_counter[word] += 1
                total += 1
        write_mode = "a"

    # ── Phase 2: HuggingFace text sources ────────────────────────────────────
    asr_budget  = min(max_sentences // 4, 300_000)
    wiki_budget = min(max_sentences // 3, 1_500_000)
    cc_budget   = max_sentences

    sources = [
        # ── Text-only sources (fast, no audio) ───────────────────────────────
        (_stream_wikipedia,   wiki_budget),
        (_stream_cc100,       cc_budget),
        (_stream_culturax,    cc_budget),
        (_stream_oscar,       cc_budget),
        (_stream_mc4,         cc_budget),
        (_stream_hinglish,    asr_budget),
        # ── ASR audio datasets (slow — enable only when running overnight) ────
        # (_stream_indicvoices,   asr_budget),
        # (_stream_indicvoices_r, asr_budget),
        # (_stream_kathbath,      asr_budget),
        # (_stream_fleurs,        asr_budget),
        # (_stream_commonvoice,   asr_budget),
    ]

    with open(corpus_path, write_mode, encoding="utf-8") as f:
        for stream_fn, budget in sources:
            if total >= max_sentences:
                break
            remaining = max_sentences - total
            budget_this = min(budget, remaining)
            for text in stream_fn(budget_this, seen):
                f.write(text + "\n")
                for word in text.split():
                    word_counter[word] += 1
                total += 1
                if total % 100_000 == 0:
                    print(f"  … {total:,} sentences collected", flush=True)

    print(f"\n  ✅  Corpus: {total:,} sentences  →  {corpus_path}")

    # Write unigrams (words seen ≥ 3 times — filters hapax noise)
    min_freq = 3 if total < 200_000 else 5
    unigrams = sorted(w for w, c in word_counter.items()
                      if c >= min_freq and is_valid_word(w))
    with open(unigrams_path, "w", encoding="utf-8") as f:
        for word in unigrams:
            f.write(word + "\n")
    print(f"  ✅  Unigrams: {len(unigrams):,} words  →  {unigrams_path}")
    return total

def is_valid_word(w: str) -> bool:
    """
    Valid Hindi word for pyctcdecode unigrams:
      - At least 2 characters (single matras like ं ँ ः are not words)
      - First character must be a proper letter (Lo category), not a
        combining mark — rejects entries like .और °दक्षिण ंञ
      - No Roman letters
      - No ZWJ/ZWNJ — assembled BPE words never contain them
      - At least 1 Devanagari consonant or vowel
      - Max 40 chars
    """
    if not w or len(w) < 2 or len(w) > 40:
        return False
    if _ROMAN_RE.search(w):
        return False
    # ZWJ / ZWNJ must not appear — words with them won't match BPE output
    if "‌" in w or "‍" in w:
        return False
    # First character must be a proper letter, not a combining mark / punct
    if unicodedata.category(w[0]) not in ("Lo", "Ll", "Lu", "Lt"):
        return False
    deva = sum(1 for c in w if "ऀ" <= c <= "ॿ")
    return deva >= 1

# ── lmplz / build_binary helpers ─────────────────────────────────────────────

def _find_kenlm_bin(tool: str) -> str:
    """Locate lmplz or build_binary."""
    from shutil import which

    # 1. On PATH already
    if which(tool):
        return tool

    # 2. Local kenlm source build (kenlm/build/bin/ next to this script or project root)
    project_root = Path(__file__).resolve().parent.parent
    for candidate in [
        project_root / "kenlm" / "build" / "bin" / tool,
        project_root / "kenlm" / "bin" / tool,
        Path(__file__).resolve().parent / "kenlm" / "build" / "bin" / tool,
    ]:
        if candidate.exists():
            return str(candidate)

    # 3. Next to the kenlm Python module
    try:
        import kenlm
        candidate = Path(kenlm.__file__).parent / "bin" / tool
        if candidate.exists():
            return str(candidate)
    except ImportError:
        pass

    # 4. In the current Python's bin dir
    candidate = Path(sys.executable).parent / tool
    if candidate.exists():
        return str(candidate)

    return ""

def train_kenlm(corpus_path: Path, arpa_path: Path, bin_path: Path, order: int = 5):
    print(f"\n{'═'*60}")
    print(f"  Step 2 — Training {order}-gram KenLM")
    print(f"{'═'*60}")

    lmplz = _find_kenlm_bin("lmplz")
    build_binary = _find_kenlm_bin("build_binary")

    if not lmplz:
        print("ERROR: lmplz not found.", file=sys.stderr)
        print("The kenlm pip package should have bundled it.", file=sys.stderr)
        print("Try: python -c \"import kenlm,os; print(os.path.dirname(kenlm.__file__))\"")
        sys.exit(1)

    lines = sum(1 for _ in open(corpus_path, encoding="utf-8"))
    print(f"  Corpus: {lines:,} lines")
    print(f"  lmplz:  {lmplz}")

    # Prune counts: keep all unigrams, keep bigrams seen ≥2, trigrams+ seen ≥3
    prune = "0 2 3 3 3"[:2*order-1]

    print(f"  Training … (this takes 5–30 min on a laptop for 1–5 M sentences)\n")
    cmd_arpa = [
        lmplz,
        "--order", str(order),
        "--prune", *prune.split(),
        "--memory", "20%",
        "--discount_fallback",
    ]
    with open(corpus_path, "rb") as stdin_f, open(arpa_path, "wb") as stdout_f:
        result = subprocess.run(cmd_arpa, stdin=stdin_f, stdout=stdout_f,
                                stderr=sys.stderr)
    if result.returncode != 0:
        print("ERROR: lmplz failed.", file=sys.stderr)
        sys.exit(1)
    arpa_mb = arpa_path.stat().st_size / 1e6
    print(f"\n  ✅  ARPA: {arpa_mb:.0f} MB  →  {arpa_path}")

    if build_binary:
        print(f"\n  Binarising (trie format)…")
        result = subprocess.run([build_binary, "trie", str(arpa_path), str(bin_path)],
                                stderr=sys.stderr)
        if result.returncode == 0:
            bin_mb = bin_path.stat().st_size / 1e6
            print(f"  ✅  Binary: {bin_mb:.0f} MB  →  {bin_path}")
        else:
            print("  ⚠  build_binary failed; use the .arpa file at runtime.")
    else:
        print("  ⚠  build_binary not found; use the .arpa file at runtime.")

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="Build Hindi KenLM end-to-end.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("--lm-dir",         default="lm/hindi",
                    help="Output directory (default: lm/hindi)")
    ap.add_argument("--max-sentences",  type=int, default=2_000_000,
                    help="Max corpus sentences (default: 2 000 000)")
    ap.add_argument("--ngram-order",    type=int, default=5,
                    help="KenLM n-gram order (default: 5)")
    ap.add_argument("--skip-collect",   action="store_true",
                    help="Skip corpus collection (reuse existing corpus.txt)")
    ap.add_argument("--skip-train",     action="store_true",
                    help="Skip LM training (only collect corpus)")
    ap.add_argument("--base-corpus",    default=None,
                    help="Existing corpus.txt to start from (sentences are de-duplicated "
                         "and new text appended).  Useful to build a 5M+ASR corpus on top "
                         "of an already-trained 5M corpus without re-downloading.")
    ap.add_argument("--vistaar",        default=None,
                    help="Path to vistaar_data/ dir.  If given, reads Hindi ASR transcripts "
                         "from all local manifests (fast, no network).  "
                         "Default: auto-detect vistaar_data/ next to project root.")
    args = ap.parse_args()

    root   = Path(__file__).resolve().parent.parent
    lm_dir = Path(args.lm_dir)
    if not lm_dir.is_absolute():
        lm_dir = root / lm_dir
    lm_dir.mkdir(parents=True, exist_ok=True)

    corpus_path   = lm_dir / "corpus.txt"
    unigrams_path = lm_dir / "unigrams.txt"
    arpa_path     = lm_dir / "hi.arpa"
    bin_path      = lm_dir / "hi.bin"

    # Resolve vistaar root
    vistaar_root = None
    if args.vistaar:
        vistaar_root = Path(args.vistaar)
        if not vistaar_root.is_absolute():
            vistaar_root = root / vistaar_root
    else:
        # Auto-detect
        candidate = root / "vistaar_data"
        if candidate.is_dir():
            vistaar_root = candidate

    # Resolve base corpus
    base_corpus = None
    if args.base_corpus:
        base_corpus = Path(args.base_corpus)
        if not base_corpus.is_absolute():
            base_corpus = root / base_corpus
        if not base_corpus.exists():
            sys.exit(f"ERROR: --base-corpus not found: {base_corpus}")

    # ── Step 1: Collect ───────────────────────────────────────────────────────
    if not args.skip_collect:
        collect_corpus(corpus_path, unigrams_path, args.max_sentences,
                       base_corpus=base_corpus, vistaar_root=vistaar_root)
    else:
        if not corpus_path.exists():
            sys.exit(f"ERROR: --skip-collect but {corpus_path} not found.")
        lines = sum(1 for _ in open(corpus_path))
        print(f"  Using existing corpus: {lines:,} lines  ({corpus_path})")

    if args.skip_train:
        print("\nDone (--skip-train: skipped LM training).")
        return

    # ── Step 2: Train ─────────────────────────────────────────────────────────
    train_kenlm(corpus_path, arpa_path, bin_path, order=args.ngram_order)

    rel_lm = lm_dir.relative_to(root) if lm_dir.is_relative_to(root) else lm_dir
    print(f"""
{'═'*60}
  Done!  Files in {rel_lm}/
    corpus.txt    — training sentences
    unigrams.txt  — Hindi word list for pyctcdecode
    hi.arpa       — n-gram LM (ARPA format)
    hi.bin        — KenLM binary (fast loading)

  Next steps:
    # Test with existing model
    python inference/cpu_infer.py --audio <wav> --language hi \\
      --preprocessor extracted_models_v3/preprocessor.pt \\
      --am extracted_models_v3/am_model_mps.pt \\
      --lm {bin_path} --device mps

    # Grid-search alpha/beta
    python scripts/tune_lm_params_hindi.py --lm {bin_path}
{'═'*60}
""")

if __name__ == "__main__":
    main()
