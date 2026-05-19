"""
compute_metrics.py — WER and CER computation for ASR evaluation.

Uses NeMo-style corpus-level computation:
  - Text is normalised (NFC, punctuation stripped, whitespace collapsed)
  - Corpus-level: total_edits / total_reference_words  (not per-utt average)
  - Edit distance implemented inline (no external dependency beyond stdlib)

This matches NeMo's word_error_rate() function and avoids jiwer's hidden
transforms, which can silently mangle Devanagari text.
"""

import re
import unicodedata
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Edit distance (Levenshtein) — pure Python, O(n) space
# ---------------------------------------------------------------------------

def _edit_distance(a: list, b: list) -> int:
    """
    Standard Levenshtein edit distance between two sequences.
    Pure Python — no external dependency.
    Numerically identical to the editdistance library and NeMo's implementation.
    """
    m, n = len(a), len(b)
    prev = list(range(n + 1))
    curr = [0] * (n + 1)
    for i in range(1, m + 1):
        curr[0] = i
        for j in range(1, n + 1):
            if a[i - 1] == b[j - 1]:
                curr[j] = prev[j - 1]
            else:
                curr[j] = 1 + min(prev[j], curr[j - 1], prev[j - 1])
        prev, curr = curr, prev
    return prev[n]


# ---------------------------------------------------------------------------
# Text normalisation
# ---------------------------------------------------------------------------

# Characters that appear in Vistaar reference transcripts but are never
# produced by the CTC model — stripping them from both sides before WER
# ensures they don't inflate the error count.
#
# Covered:
#   |          — pipe separator used in several Indic datasets (e.g. MUCS, GramVaani)
#   ।  ॥       — Hindi danda and double-danda
#   ,  .  !  ? — standard punctuation
#   -  :  ;    — dashes / colons
#   "  '  "  " ' ' — straight and curly quotation marks (U+0022/27, U+201C/D, U+2018/9)
#   ( ) [ ] { } — brackets
#   /  \        — slashes
#   @  #  %  &  * — special symbols
#   _           — underscores (appear in some manifests as word fillers)
#
# Zero-width / invisible characters stripped separately (never produced by CTC):
#   U+200B ZERO WIDTH SPACE
#   U+200C ZERO WIDTH NON-JOINER
#   U+200D ZERO WIDTH JOINER  (used in Devanagari to suppress ligatures)
#   U+FEFF BOM / ZERO WIDTH NO-BREAK SPACE
#
# Build patterns with explicit codepoints to avoid encoding / quote ambiguity.
def _build_char_class(*codepoints: int, extra: str = "") -> re.Pattern:
    """Build a compiled regex character class from codepoints + a literal extra string."""
    chars = "".join(chr(cp) for cp in codepoints)
    return re.compile("[" + re.escape(chars) + re.escape(extra) + "]")

_PUNCT_HINDI = _build_char_class(
    # Devanagari punctuation
    0x0964, 0x0965,   # । ॥  danda, double-danda
    # ASCII punctuation the model never produces
    0x007C, 0x002C, 0x002E, 0x0021, 0x003F, 0x002D, 0x003A, 0x003B,
    0x0022, 0x0027,   # straight double/single quote
    0x0028, 0x0029, 0x005B, 0x005D, 0x007B, 0x007D,  # brackets
    0x002F, 0x005C,   # slashes
    0x0040, 0x0023, 0x0025, 0x0026, 0x002A, 0x005F,  # @ # % & * _
    # Curly / typographic quotes
    0x201C, 0x201D,   # " "
    0x2018, 0x2019,   # ' '
)
_PUNCT_GENERIC = _build_char_class(
    0x007C, 0x002C, 0x002E, 0x0021, 0x003F, 0x002D, 0x003A, 0x003B,
    0x0022, 0x0027,
    0x0028, 0x0029, 0x005B, 0x005D, 0x007B, 0x007D,
    0x002F, 0x005C,
    0x0040, 0x0023, 0x0025, 0x0026, 0x002A, 0x005F,
    0x201C, 0x201D, 0x2018, 0x2019,
)
# Zero-width invisibles: U+200B U+200C U+200D U+FEFF — never produced by CTC
_ZERO_WIDTH = _build_char_class(0x200B, 0x200C, 0x200D, 0xFEFF)


def normalise_hindi(text: str) -> str:
    """
    Normalise Hindi/Devanagari text for fair WER comparison.
    - NFC Unicode normalisation
    - Strip zero-width / invisible characters the model never produces
    - Strip punctuation and separator characters the model never produces
    - Collapse whitespace
    """
    text = unicodedata.normalize("NFC", text)
    text = _ZERO_WIDTH.sub("", text)
    text = _PUNCT_HINDI.sub(" ", text)
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    return text


def normalise_generic(text: str) -> str:
    """Generic normalisation for non-Devanagari Indic scripts."""
    text = unicodedata.normalize("NFC", text)
    text = _ZERO_WIDTH.sub("", text)
    text = _PUNCT_GENERIC.sub(" ", text)
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    return text


NORMALISE_FN = {
    "hi":  normalise_hindi,
    "mr":  normalise_hindi,
    "sa":  normalise_hindi,
    "ne":  normalise_hindi,
    "mai": normalise_hindi,
    "ks":  normalise_hindi,
    "doi": normalise_hindi,
    "brx": normalise_hindi,
    "mni": normalise_hindi,
}


def normalise(text: str, language: str = "hi") -> str:
    fn = NORMALISE_FN.get(language, normalise_generic)
    return fn(text)


# ---------------------------------------------------------------------------
# NeMo-style corpus-level WER / CER
#
# NeMo reference: nemo/collections/asr/metrics/wer.py → word_error_rate()
#
# Key properties:
#   • Corpus-level: sum all edits then divide by sum of all reference words.
#     (NOT the average of per-utterance WERs — that inflates WER on short utts.)
#   • Word-level edit distance for WER, character-level for CER.
#   • Caller is expected to normalise text first (done inside these functions).
# ---------------------------------------------------------------------------

def compute_wer(
    references: list[str],
    hypotheses: list[str],
    language:   str = "hi",
) -> float:
    """
    Corpus-level Word Error Rate (%), NeMo style.
    Returns (total_word_edits / total_reference_words) * 100.
    """
    total_edits = 0
    total_words = 0
    for ref, hyp in zip(references, hypotheses):
        ref_words = normalise(ref, language).split()
        hyp_words = normalise(hyp, language).split()
        total_words += len(ref_words)
        total_edits += _edit_distance(ref_words, hyp_words)
    if total_words == 0:
        return 0.0
    return (total_edits / total_words) * 100.0


def compute_cer(
    references: list[str],
    hypotheses: list[str],
    language:   str = "hi",
) -> float:
    """
    Corpus-level Character Error Rate (%), NeMo style.
    Spaces are removed before char-level comparison (standard CER convention).
    Returns (total_char_edits / total_reference_chars) * 100.
    """
    total_edits = 0
    total_chars = 0
    for ref, hyp in zip(references, hypotheses):
        ref_chars = list(normalise(ref, language).replace(" ", ""))
        hyp_chars = list(normalise(hyp, language).replace(" ", ""))
        total_chars += len(ref_chars)
        total_edits += _edit_distance(ref_chars, hyp_chars)
    if total_chars == 0:
        return 0.0
    return (total_edits / total_chars) * 100.0


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class EvalResult:
    dataset:     str
    language:    str
    num_samples: int
    wer:         float
    cer:         float
    rtf:         float = 0.0
    errors:      int   = 0
    details:     list  = field(default_factory=list)

    def __str__(self) -> str:
        s = (
            f"[{self.dataset} / {self.language}]  "
            f"n={self.num_samples}  WER={self.wer:.2f}%  CER={self.cer:.2f}%"
        )
        if self.rtf:
            s += f"  RTF={self.rtf:.3f}"
        if self.errors:
            s += f"  errors={self.errors}"
        return s


def print_results_table(results: list[EvalResult]) -> None:
    """Pretty-print a summary results table."""
    header = f"{'Dataset':<30} {'Lang':<6} {'N':>6} {'WER %':>8} {'CER %':>8}"
    print("\n" + "=" * len(header))
    print(header)
    print("=" * len(header))
    for r in results:
        print(f"{r.dataset:<30} {r.language:<6} {r.num_samples:>6} {r.wer:>8.2f} {r.cer:>8.2f}")
    print("=" * len(header) + "\n")
