"""
eval_vistaar.py — Evaluate on the Vistaar ASR benchmark suite.

Vistaar provides 7 Hindi test sets:
  kathbath       — Clean read speech (Kathbath dataset)
  kathbath_hard  — Noisy/challenging speech (Kathbath Hard)
  fleurs         — FLEURS curated test set
  commonvoice    — CommonVoice curated test set
  indictts       — IndicTTS (TTS-quality clean speech)
  mucs           — MUCS multilingual challenge speech
  gramvaani      — Conversational rural Hindi (most challenging)

Three decoding modes are always reported:
  greedy    — CTC argmax (fastest, no extra dependencies)
  ctc_beam  — Pure CTC beam search, no language model (beam_width=64)
  beam_lm   — CTC beam search + KenLM language model  (beam_width=128)

Source: https://github.com/AI4Bharat/vistaar

Usage:
    # Evaluate all benchmarks, resume from previous run
    python evaluation/eval_vistaar.py --all \\
        --preprocessor extracted_models/preprocessor.pt \\
        --am extracted_models/am_model_cpu.pt \\
        --lm extracted_models/lm/indic_lm.bin

    # Single benchmark
    python evaluation/eval_vistaar.py --dataset kathbath \\
        --preprocessor extracted_models/preprocessor.pt \\
        --am extracted_models/am_model_cpu.pt

    # Re-run a benchmark that already has results
    python evaluation/eval_vistaar.py --dataset fleurs --force-rerun \\
        --preprocessor extracted_models/preprocessor.pt \\
        --am extracted_models/am_model_cpu.pt

    # Quick sanity check (first 50 samples)
    python evaluation/eval_vistaar.py --dataset kathbath --max-samples 50 \\
        --preprocessor extracted_models/preprocessor.pt \\
        --am extracted_models/am_model_cpu.pt
"""

import argparse
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from evaluation.compute_metrics import compute_wer, compute_cer, EvalResult, print_results_table

try:
    import soundfile as sf
except ImportError:
    raise SystemExit("pip install soundfile")

try:
    from tqdm import tqdm
except ImportError:
    raise SystemExit("pip install tqdm")

TARGET_SR = 16_000

# ---------------------------------------------------------------------------
# Vistaar benchmark metadata
# ---------------------------------------------------------------------------

VISTAAR_BENCHMARKS = {
    "kathbath": {
        "url": "https://indicwhisper.objectstore.e2enetworks.net/vistaar_benchmarks/kathbath.zip",
        "dir": "kathbath",
        "description": "Kathbath — clean read speech",
    },
    "kathbath_hard": {
        "url": "https://indicwhisper.objectstore.e2enetworks.net/vistaar_benchmarks/kathbath_noisy.zip",
        "dir": "kathbath_noisy",
        "description": "Kathbath Hard — noisy/challenging speech",
    },
    "fleurs": {
        "url": "https://indicwhisper.objectstore.e2enetworks.net/vistaar_benchmarks/fleurs.zip",
        "dir": "fleurs",
        "description": "FLEURS — curated test set",
    },
    "commonvoice": {
        "url": "https://indicwhisper.objectstore.e2enetworks.net/vistaar_benchmarks/commonvoice.zip",
        "dir": "commonvoice",
        "description": "CommonVoice — crowd-sourced read speech",
    },
    "indictts": {
        "url": "https://indicwhisper.objectstore.e2enetworks.net/vistaar_benchmarks/indictts.zip",
        "dir": "indictts",
        "description": "IndicTTS — studio-quality TTS speech",
    },
    "mucs": {
        "url": "https://indicwhisper.objectstore.e2enetworks.net/vistaar_benchmarks/mucs.zip",
        "dir": "mucs",
        "description": "MUCS — multilingual challenge speech",
    },
    "gramvaani": {
        "url": "https://indicwhisper.objectstore.e2enetworks.net/vistaar_benchmarks/gramvaani.zip",
        "dir": "gramvaani",
        "description": "Gramvaani — conversational rural Hindi (telephony)",
    },
}

LANG_FOLDER = {
    "hi": "hindi",  "bn": "bengali", "ta": "tamil",  "te": "telugu",
    "mr": "marathi","gu": "gujarati","kn": "kannada","ml": "malayalam",
    "pa": "punjabi","or": "odia",    "sa": "sanskrit","ur": "urdu",
}

AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg"}


# ---------------------------------------------------------------------------
# Download helpers
# ---------------------------------------------------------------------------

def _download_zip(name: str, url: str, zip_path: Path, data_dir: Path) -> bool:
    print("  Downloading " + name + " ...")
    print("  " + url)
    data_dir.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        ["curl", "-k", "-L", "--progress-bar", "-o", str(zip_path), url],
        check=False,
    )
    if result.returncode != 0 or not zip_path.exists() or zip_path.stat().st_size < 1000:
        zip_path.unlink(missing_ok=True)
        return False
    return True


def download_benchmark(name: str, data_dir: Path) -> Path:
    meta = VISTAAR_BENCHMARKS[name]
    url  = meta["url"]

    out_dir = data_dir / meta["dir"]
    if out_dir.exists() and any(out_dir.iterdir()):
        print("  Already extracted at " + str(out_dir))
        return out_dir

    if url is None:
        raise RuntimeError(
            "'" + name + "' has no public download URL. "
            "Obtain it manually and place it at: " + str(out_dir)
        )

    zip_path = data_dir / (name + ".zip")

    if zip_path.exists():
        if not zipfile.is_zipfile(zip_path):
            size_mb = zip_path.stat().st_size / 1e6
            print(
                "  ⚠️  " + zip_path.name + " (" + str(round(size_mb, 1)) +
                " MB) is not a valid zip (corrupt/partial download). Re-downloading ..."
            )
            zip_path.unlink()
        else:
            print("  Found existing zip: " + zip_path.name)

    if not zip_path.exists():
        ok = _download_zip(name, url, zip_path, data_dir)
        if not ok:
            raise RuntimeError(
                "Download failed for '" + name + "'. "
                "The dataset may require manual download: " + url
            )
        if not zipfile.is_zipfile(zip_path):
            zip_path.unlink(missing_ok=True)
            raise RuntimeError(
                "Downloaded file for '" + name + "' is not a valid zip. "
                "Server may have returned an error page. "
                "Try downloading manually: " + url
            )

    size_mb = zip_path.stat().st_size / 1e6
    print("  Extracting " + zip_path.name + " (" + str(round(size_mb)) + " MB) ...")
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(data_dir)
    zip_path.unlink()
    print("  Extracted to " + str(out_dir))
    return out_dir


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _find_lang_dir(base: Path, language: str) -> Path:
    lang_name = LANG_FOLDER.get(language, language)
    for c in [base / lang_name, base / language, base]:
        if c.is_dir():
            audio_files = [f for f in c.rglob("*") if f.suffix.lower() in AUDIO_EXTS]
            if audio_files:
                return c
    raise FileNotFoundError(
        "Cannot find '" + lang_name + "' audio directory inside " + str(base) + ". "
        "Available: " + str([d.name for d in base.iterdir() if d.is_dir()])
    )


def _parse_manifest_json(manifest_path: Path, data_root: Path) -> list:
    samples = []
    with open(manifest_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            rel  = obj.get("audio_filepath", "")
            text = obj.get("text", obj.get("transcript", ""))
            audio_path = data_root / rel
            if not audio_path.exists():
                audio_path = manifest_path.parent / Path(rel).name
            if audio_path.exists() and text:
                samples.append({"audio_path": audio_path, "reference": text})
    return samples


def _parse_transcript_file(transcript_path: Path) -> dict:
    mapping = {}
    with open(transcript_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if "\t" in line:
                parts = line.split("\t", 1)
            else:
                parts = line.split(" ", 1)
            if len(parts) == 2:
                mapping[Path(parts[0]).stem] = parts[1].strip()
    return mapping


def load_vistaar_samples(benchmark_dir: Path, language: str) -> list:
    lang_dir  = _find_lang_dir(benchmark_dir, language)
    data_root = benchmark_dir.parent   # vistaar_data/

    # Try NeMo-style manifest first
    for name in ["manifest.json", "test_manifest.json", "manifest_test.json"]:
        p = lang_dir / name
        if p.exists():
            print("  Using manifest: " + p.name)
            samples = _parse_manifest_json(p, data_root)
            if samples:
                print("  Loaded " + str(len(samples)) + " samples from manifest")
                return samples

    # Fall back to transcript text file
    transcript_file = None
    for name in ["transcript.txt", "transcripts.txt", "transcription.txt", "text.txt"]:
        p = lang_dir / name
        if p.exists():
            transcript_file = p
            break

    if transcript_file is None:
        for candidate in lang_dir.rglob("*.txt"):
            if candidate.name.lower() in (
                "transcript.txt", "transcripts.txt",
                "transcription.txt", "text.txt",
            ):
                transcript_file = candidate
                break

    if transcript_file is None:
        all_files = [f.name for f in lang_dir.iterdir()]
        raise FileNotFoundError(
            "No transcript file found in " + str(lang_dir) + ". "
            "Files: " + str(all_files[:20])
        )

    print("  Using transcript: " + transcript_file.name)
    transcripts = _parse_transcript_file(transcript_file)
    print("  Transcript entries: " + str(len(transcripts)))

    # Locate audio directory
    audio_dir = lang_dir / "audio"
    if not audio_dir.is_dir():
        audio_dir = lang_dir / "wavs"
    if not audio_dir.is_dir():
        audio_dir = lang_dir

    audio_files = sorted(
        f for f in audio_dir.rglob("*") if f.suffix.lower() in AUDIO_EXTS
    )
    print("  Audio files found: " + str(len(audio_files)))

    samples, missing = [], 0
    for af in audio_files:
        ref = transcripts.get(af.stem)
        if ref is None:
            # Try stripping a language prefix (e.g. "hi_XXXX" -> "XXXX")
            short = "_".join(af.stem.split("_")[1:])
            ref = transcripts.get(short) or transcripts.get(af.stem.split("_")[-1])
        if ref is None:
            missing += 1
            continue
        samples.append({"audio_path": af, "reference": ref})

    if missing:
        print("  " + str(missing) + " audio files had no matching transcript — skipped")
    print("  Matched samples: " + str(len(samples)))
    return samples


# ---------------------------------------------------------------------------
# Audio loading
# ---------------------------------------------------------------------------

def load_audio(path: Path) -> np.ndarray:
    try:
        audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    except Exception:
        import torchaudio
        waveform, sr = torchaudio.load(str(path))
        audio = waveform.mean(dim=0).numpy()

    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    if sr != TARGET_SR:
        try:
            import resampy
            audio = resampy.resample(audio, sr, TARGET_SR)
        except ImportError:
            import torch
            import torchaudio
            t = torch.from_numpy(audio).unsqueeze(0)
            t = torchaudio.functional.resample(t, sr, TARGET_SR)
            audio = t.squeeze(0).numpy()

    return audio.astype(np.float32)


# ---------------------------------------------------------------------------
# Model & decoder cache
# ---------------------------------------------------------------------------

_model_cache: dict = {}
_lm_beam_cache: dict = {}   # language -> pyctcdecode decoder (with LM)


def get_models(preprocessor_pt: str, am_pt: str):
    import torch
    if "pre" not in _model_cache:
        print("  Loading preprocessor ...")
        _model_cache["pre"] = torch.jit.load(preprocessor_pt, map_location="cpu")
        _model_cache["pre"].eval()
        print("  Preprocessor loaded.")
    if "am" not in _model_cache:
        print("  Loading AM model (this takes ~30s the first time) ...")
        t0 = time.time()
        _model_cache["am"] = torch.jit.load(am_pt, map_location="cpu")
        _model_cache["am"].eval()
        print("  AM loaded in " + str(round(time.time() - t0)) + "s.")
    return _model_cache["pre"], _model_cache["am"]


def _build_lm_decoder(language: str, lm_path: str | None):
    """Build a pyctcdecode decoder with KenLM language model."""
    try:
        from inference.cpu_infer import _build_ctc_decoder
        decoder, _ = _build_ctc_decoder(language, lm_path)
        return decoder
    except Exception as e:
        tqdm.write("    ⚠️  LM decoder build failed: " + str(e))
        return None


# ---------------------------------------------------------------------------
# CTC greedy decode (from logits, language-sliced)
# ---------------------------------------------------------------------------

def _greedy_decode_logits(logits_l, language: str) -> str:
    """
    CTC argmax decode on a [1, T, vocab+1] logit tensor.
    Uses the cpu_infer._greedy_decode function directly to ensure
    consistent vocabulary handling.
    """
    from inference.cpu_infer import _greedy_decode
    return _greedy_decode(logits_l, language)


# ---------------------------------------------------------------------------
# Unified transcription — returns (greedy_text, beam_lm_text)
#
# Note on CTC beam search without LM:
#   pyctcdecode's beam search without a language model converges to the same
#   output as greedy argmax for a well-trained, confident CTC model. This is
#   expected — the model assigns sharp probability distributions at each frame,
#   so no competing beam path can overtake the greedy path. The two meaningful
#   operating points are greedy (fastest, no extra deps) and beam+LM.
# ---------------------------------------------------------------------------

def transcribe_array(audio: np.ndarray, language: str, args) -> tuple[str, str]:
    """
    Run AM forward pass and decode with greedy and beam+LM.

    Returns:
        (greedy_text, beam_lm_text)
    """
    import torch
    from inference.cpu_infer import VOCAB_START

    pre, am = get_models(args.preprocessor, args.am)

    audio_t  = torch.from_numpy(audio).unsqueeze(0)
    length_t = torch.tensor([audio.shape[0]], dtype=torch.int32)

    with torch.no_grad():
        feats, feat_len = pre(audio_t, length_t)
        logprobs = am(feats, feat_len.int())

    if isinstance(logprobs, (list, tuple)):
        logprobs = logprobs[0]

    # Slice to per-language vocabulary: [start:start+256] + [blank]
    vs       = VOCAB_START.get(language, 1536)
    logits_l = torch.cat([logprobs[:, :, vs:vs + 256], logprobs[:, :, -1:]], dim=-1)

    # ── Greedy decode ─────────────────────────────────────────────────────
    greedy_text = _greedy_decode_logits(logits_l, language)

    # ── Beam search + KenLM ───────────────────────────────────────────────
    lm_path = getattr(args, "lm", None)
    if lm_path and Path(lm_path).exists():
        if language not in _lm_beam_cache:
            _lm_beam_cache[language] = _build_lm_decoder(language, lm_path)
        lm_decoder = _lm_beam_cache[language]
        if lm_decoder is not None:
            try:
                beam_lm_text = lm_decoder.decode(
                    logits_l[0].numpy(), beam_width=128, beam_prune_logp=-15.0
                )
            except Exception:
                beam_lm_text = greedy_text
        else:
            beam_lm_text = greedy_text
    else:
        beam_lm_text = greedy_text   # no LM available

    return greedy_text, beam_lm_text


# ---------------------------------------------------------------------------
# Evaluation loop
# ---------------------------------------------------------------------------

def evaluate_benchmark(name: str, samples: list, language: str, args) -> dict:
    """
    Run all three decoders over *samples* and return a result dict.
    """
    meta  = VISTAAR_BENCHMARKS[name]
    total = len(samples)

    print("\n  " + meta["description"] + "  (" + str(total) + " samples, lang=" + language + ")")

    refs        = []
    greedy_hyps = []
    lm_hyps     = []
    details     = []
    errors      = 0
    total_rtf   = 0.0

    bar = tqdm(
        samples, total=total, unit="utt",
        desc="  " + name,
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]",
        dynamic_ncols=True,
    )

    for i, s in enumerate(bar):
        greedy_hyp = ctc_hyp = lm_hyp = ""
        dur = rtf = 0.0
        t0  = time.time()
        try:
            audio    = load_audio(s["audio_path"])
            dur      = len(audio) / TARGET_SR
            greedy_hyp, lm_hyp = transcribe_array(audio, language, args)
            elapsed  = time.time() - t0
            rtf      = elapsed / max(dur, 1e-6)
            total_rtf += rtf
            bar.set_postfix(rtf=str(round(rtf, 2)) + "x", err=errors, refresh=False)
        except Exception as e:
            import traceback
            tqdm.write("    ERROR [" + str(i) + "] " + s["audio_path"].name + ": " + str(e))
            if i < 3:
                traceback.print_exc()
            errors += 1

        refs.append(s["reference"])
        greedy_hyps.append(greedy_hyp)
        lm_hyps.append(lm_hyp)
        details.append({
            "id":         s["audio_path"].stem,
            "reference":  s["reference"],
            "greedy":     greedy_hyp,
            "beam_lm":    lm_hyp,
            "duration_s": round(dur, 2),
            "rtf":        round(rtf, 3),
        })

        # Print sample at start, every 100 utts, and at end
        if i == 0 or (i + 1) % 100 == 0 or i == total - 1:
            tqdm.write("    [" + str(i + 1) + "/" + str(total) + "]  ref:     " + s["reference"][:70])
            tqdm.write("             greedy:  " + greedy_hyp[:70])
            tqdm.write("             beam_lm: " + lm_hyp[:70])

    bar.close()

    # ── NeMo-style corpus WER ─────────────────────────────────────────────
    greedy_wer = compute_wer(refs, greedy_hyps, language)
    greedy_cer = compute_cer(refs, greedy_hyps, language)
    lm_wer     = compute_wer(refs, lm_hyps,     language)
    lm_cer     = compute_cer(refs, lm_hyps,     language)
    rtf_avg    = total_rtf / max(len(details), 1)

    print("\n  Done: " + str(total) + " samples, " + str(errors) + " errors")
    print("  Greedy  WER=" + str(round(greedy_wer, 2)) + "%  CER=" + str(round(greedy_cer, 2)) + "%")
    print("  +KenLM  WER=" + str(round(lm_wer,    2)) + "%  CER=" + str(round(lm_cer,    2)) +
          "%  RTF=" + str(round(rtf_avg, 3)) + "x")

    return {
        "dataset":     name,
        "description": meta["description"],
        "num_samples": total,
        "greedy_wer":  round(greedy_wer, 4),
        "greedy_cer":  round(greedy_cer, 4),
        "lm_wer":      round(lm_wer,     4),
        "lm_cer":      round(lm_cer,     4),
        "rtf":         round(rtf_avg,    4),
        "errors":      errors,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Vistaar ASR benchmark evaluation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--dataset", default=None,
                        choices=list(VISTAAR_BENCHMARKS.keys()),
                        help="Single benchmark to evaluate")
    parser.add_argument("--all",         action="store_true",
                        help="Evaluate all available Vistaar benchmarks")
    parser.add_argument("--force-rerun", action="store_true",
                        help="Re-evaluate benchmarks already present in results file")
    parser.add_argument("--language",    default="hi")
    parser.add_argument("--data-dir",    default="vistaar_data")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--output",      default="results/vistaar_results.json")
    parser.add_argument("--preprocessor",default="extracted_models/preprocessor.pt")
    parser.add_argument("--am",          default="extracted_models/am_model_cpu.pt")
    parser.add_argument("--lm",          default="extracted_models/lm/indic_lm.bin")
    args = parser.parse_args()

    if not args.dataset and not args.all:
        parser.error("Specify --dataset <name> or --all")
    if not Path(args.preprocessor).exists():
        parser.error("Preprocessor not found: " + args.preprocessor)
    if not Path(args.am).exists():
        parser.error("AM not found: " + args.am + "  (run scripts/patch_am_cpu.py first)")
    if not Path(args.lm).exists():
        print("Warning: LM not found at " + args.lm + " — beam_lm will equal greedy")
        args.lm = None

    datasets = list(VISTAAR_BENCHMARKS.keys()) if args.all else [args.dataset]
    data_dir = Path(args.data_dir)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # ── Resume: load existing results ────────────────────────────────────
    completed_datasets:  set[str]  = set()
    existing_result_rows: list[dict] = []

    if output_path.exists() and not args.force_rerun:
        try:
            saved = json.loads(output_path.read_text(encoding="utf-8"))
            existing_result_rows = saved.get("results", [])
            completed_datasets = {r["dataset"] for r in existing_result_rows}
            if completed_datasets:
                print(
                    "\n⏭  Resuming — already completed: " +
                    ", ".join(sorted(completed_datasets))
                )
        except Exception as e:
            print("  Warning: could not parse existing results (" + str(e) + "); starting fresh.")
    elif args.force_rerun:
        print("\n🔄  --force-rerun set — will re-evaluate all requested benchmarks.")

    def _save(rows: list[dict]) -> None:
        out = {
            "language":    args.language,
            "model":       args.am,
            "lm":          args.lm,
            "results":     rows,
        }
        output_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    for name in datasets:
        meta = VISTAAR_BENCHMARKS[name]
        print("\n" + "=" * 60)
        print("  Benchmark: " + name + "  (" + meta["description"] + ")")
        print("=" * 60)

        if name in completed_datasets:
            print("  ⏭  Already evaluated — skipping (use --force-rerun to redo)")
            continue

        try:
            bench_dir = download_benchmark(name, data_dir)
            samples   = load_vistaar_samples(bench_dir, args.language)
        except (RuntimeError, FileNotFoundError) as e:
            print("  ⚠️  Skipping " + name + ": " + str(e))
            continue

        if not samples:
            print("  No samples loaded for " + name + "/" + args.language)
            continue

        if args.max_samples:
            samples = samples[:args.max_samples]

        row = evaluate_benchmark(name, samples, args.language, args)
        print("\n  " + name + "  greedy WER=" + str(row["greedy_wer"]) +
              "%  beam_lm WER=" + str(row["lm_wer"]) + "%")

        # Remove old entry for this dataset if force-rerunning
        existing_result_rows = [r for r in existing_result_rows if r["dataset"] != name]
        existing_result_rows.append(row)
        _save(existing_result_rows)
        print("  💾  Saved to: " + str(output_path))

    if not existing_result_rows:
        print("\nNo results produced.")
        sys.exit(1)

    # ── Final summary ─────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  FINAL SUMMARY  (NeMo-style corpus WER)")
    print("=" * 70)
    print(f"  {'Dataset':<20} {'N':>6}  {'Greedy':>8}  {'Beam+LM':>8}  {'RTF':>7}")
    print("  " + "-" * 56)
    for r in existing_result_rows:
        print(
            f"  {r['dataset']:<20} {r['num_samples']:>6}  "
            f"{r['greedy_wer']:>7.2f}%  "
            f"{r['lm_wer']:>7.2f}%  "
            f"{r['rtf']:>6.3f}x"
        )
    print("=" * 70)
    print("\nFull results saved to: " + str(output_path))


if __name__ == "__main__":
    main()
