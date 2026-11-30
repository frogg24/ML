#!/usr/bin/env python3
"""Russian partial-spoof pilot: inspect -> prepare -> build -> features -> validate.

No corpus-wide fitted transformations. Audio is 16 kHz mono PCM16.
Metadata are CSV/JSONL; numeric time sequences are NPZ, never stringified CSV cells.
Run --help and read README_RU.md before launching the real corpus.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib.metadata
import json
import math
import platform
import random
import re
import sys
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
from scipy.fft import dct
from scipy.io import wavfile
from scipy.signal import resample_poly

SR, HOP, WINDOW, NFFT = 16000, 320, 400, 512
SCHEMA_VERSION = 3
GENERATORS = ("chatterbox", "xtts")
MODELS = {
    "wav2vec": "facebook/wav2vec2-large-xlsr-53",
    "hubert": "facebook/hubert-large-ll60k",
}
SCALARS = ["log_rms_db", "zcr", "spectral_centroid_hz", "spectral_bandwidth_hz",
           "spectral_rolloff85_hz", "spectral_flatness", "spectral_flux", "crest_factor"]


def dump_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_jsonl(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def read_jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not fields:
        fields = list(rows[0]) if rows else ["sample_id"]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def stable_seed(seed, key):
    return int.from_bytes(hashlib.sha256(f"{seed}:{key}".encode()).digest()[:4], "little")


def load_audio(path):
    rate, x = wavfile.read(path)
    if x.dtype.kind in "iu":
        if x.dtype == np.uint8:
            x = (x.astype(np.float32) - 128) / 128
        else:
            x = x.astype(np.float32) / float(2 ** (8 * x.dtype.itemsize - 1))
    else:
        x = x.astype(np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError(f"Empty, nonfinite or unsupported waveform: {path}")
    if rate != SR:
        g = math.gcd(int(rate), SR)
        x = resample_poly(x, SR // g, int(rate) // g).astype(np.float32)
    if np.max(np.abs(x)) > 1.0001:
        raise ValueError(f"Input floating WAV outside [-1, 1]: {path}")
    return np.ascontiguousarray(x, dtype=np.float32)


def save_audio(path, x):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # One common quantization/export path for all three classes.
    q = np.rint(np.clip(x, -1, 32767 / 32768) * 32768).astype(np.int16)
    wavfile.write(path, SR, q)


def normalized_hash(x):
    return hashlib.sha256(np.asarray(x, dtype="<f4").tobytes()).hexdigest()


def text_key(s):
    return " ".join(re.findall(r"[а-яёa-z0-9]+", s.lower().replace("ё", "е")))


def resolve_manifest_path(root, raw, suffix_index, split="train"):
    # Linux, relative paths and old Windows absolute paths are all accepted.
    raw = str(raw).replace("\\", "/")
    p = Path(raw)
    audio_root = (root / split / "audio").resolve()
    for other in ("train", "test", "dev"):
        if other != split and f"{other}/audio/" in raw:
            raise ValueError(f"Manifest {split} points to {other}: {raw}")
    candidates = [p, root / raw, root / split / raw]
    for marker in (f"{split}/audio/", "audio/"):
        if marker in raw:
            tail = raw[raw.index(marker):]
            candidates += [root / tail, root / split / tail]
    for candidate in candidates:
        if candidate.is_file():
            try:
                candidate.resolve().relative_to(audio_root)
            except ValueError:
                continue
            return candidate.resolve()
    parts = [v for v in raw.split("/") if v not in ("", ".")]
    for size in (4, 3, 2):
        key = "/".join(parts[-size:])
        hits = suffix_index.get((size, key), [])
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            raise ValueError(f"Ambiguous path suffix: {raw}")
    # Never match only on basename: different books can contain the same name.
    raise FileNotFoundError(raw)


def inspect_corpus(args):
    root, out = Path(args.root).resolve(), Path(args.out).resolve()
    rows, excluded, seen = [], [], set()
    reports = {}
    for split in ("train", "test"):
        supplied = getattr(args, f"{split}_manifest")
        manifest = Path(supplied).resolve() if supplied else root / split / "manifest.json"
        audio_root = (root / split / "audio").resolve()
        if not manifest.is_file() or not audio_root.is_dir():
            raise FileNotFoundError(f"Need existing {split}: {manifest} and {audio_root}")
        suffix_index = defaultdict(list)
        for p in sorted(audio_root.rglob("*.wav")):
            p = p.resolve()
            for size in (2, 3, 4):
                suffix_index[(size, "/".join(p.parts[-size:]))].append(p)
        for number, item in enumerate(read_jsonl(manifest), 1):
            try:
                p = resolve_manifest_path(root, item["audio_filepath"], suffix_index, split)
                if str(p) in seen:
                    continue
                seen.add(str(p))
                rel_audio = p.relative_to(audio_root)
                if len(rel_audio.parts) < 3:
                    raise ValueError("Expected audio/<speaker>/<book>/<file.wav>")
                declared = float(item["duration"])
                text = item.get("text_no_preprocessing") or item.get("text", "")
                if not args.min_duration <= declared <= args.max_duration:
                    raise ValueError("duration_filter")
                if len(text_key(text).split()) < 4:
                    raise ValueError("too_few_words")
                rel = p.relative_to(root).as_posix()
                sid = hashlib.sha256(rel.encode()).hexdigest()[:16]
                rows.append({"source_id": sid, "source_path": rel, "split": split,
                             "speaker_id": rel_audio.parts[0], "book_id": rel_audio.parts[1],
                             "duration_manifest": declared, "text": text})
            except Exception as exc:
                excluded.append({"split": split, "line": number,
                                 "path": item.get("audio_filepath", ""), "reason": str(exc)})
        counts = Counter(r["speaker_id"] for r in rows if r["split"] == split)
        reports[split] = {"manifest": str(manifest), "eligible_records": sum(counts.values()),
                          "speakers": len(counts), "records_per_speaker": dict(counts)}
    write_jsonl(out / "inventory.jsonl", rows)
    write_csv(out / "inventory.csv", rows)
    write_jsonl(out / "audit_excluded.jsonl", excluded)
    overlap = sorted({r["speaker_id"] for r in rows if r["split"] == "train"} &
                     {r["speaker_id"] for r in rows if r["split"] == "test"})
    report = {"root": str(root), "subsets": reports, "speaker_overlap": overlap,
              "excluded": len(excluded), "original_split_preserved": True,
              "note": "Manifest durations only; selected WAVs are decoded in prepare. Native train/test are never resplit. Speaker overlap is reported honestly."}
    dump_json(out / "audit.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return rows


def select_balanced(rows, limit, seed):
    pools = defaultdict(list)
    for r in rows:
        pools[r["speaker_id"]].append(r)
    pools = {k: v for k, v in pools.items() if len(v) >= 2}
    if not pools:
        raise ValueError("Need speakers with at least two different recordings.")
    rng = random.Random(seed)
    speakers = sorted(pools)
    rng.shuffle(speakers)
    # Reserve at least two recordings per included speaker for same-speaker references.
    speakers = speakers[:min(len(speakers), limit // 2)]
    for s in speakers:
        rng.shuffle(pools[s])
    selected = []
    for _ in range(2):
        for s in speakers:
            selected.append(pools[s].pop())
    while len(selected) < limit:
        added = False
        for s in speakers:
            if pools[s] and len(selected) < limit:
                selected.append(pools[s].pop())
                added = True
        if not added:
            break
    return selected


def make_assignments(rows, folds):
    from sklearn.model_selection import GroupKFold
    dev = [r for r in rows if r["split"] == "train"]
    groups = np.array([r["speaker_id"] for r in dev])
    if len(set(groups)) < folds:
        raise ValueError(f"Need at least {folds} TRAIN speakers for grouped CV; found {len(set(groups))}. Add train speakers or reduce --folds. Test is never moved into train.")
    assignments = {}
    for r in rows:
        if r["split"] == "test":
            assignments[r["source_id"]] = ("test", -1)
    for fold, (_, val) in enumerate(GroupKFold(n_splits=folds).split(np.arange(len(dev)), groups=groups)):
        for i in val:
            assignments[dev[i]["source_id"]] = ("train", fold)
    assert len(assignments) == len(rows)
    return [dict(r, split=assignments[r["source_id"]][0],
                 fold=assignments[r["source_id"]][1]) for r in rows]


def prepare(args):
    root, out = Path(args.root).resolve(), Path(args.out).resolve()
    fingerprint = {"schema": SCHEMA_VERSION, "root": str(root),
                   "train_manifest": args.train_manifest, "test_manifest": args.test_manifest,
                   "train_count": args.train_count, "test_count": args.test_count,
                   "train_generators": args.train_generators, "test_generators": args.test_generators,
                   "seed": args.seed, "folds": args.folds, "min_duration": args.min_duration,
                   "max_duration": args.max_duration, "whisper_model": args.whisper_model,
                   "crossfade_ms": args.crossfade_ms, "tts_device": args.tts_device,
                   "asr_similarity": args.asr_similarity, "features": args.features}
    if (out / "config.json").exists():
        saved = read_json(out / "config.json")
        if saved.get("xtts_train_extension"):
            raise ValueError("This dataset was extended in place. Continue with add_xtts_train.py; features, validate and cv remain available. Do not rebuild it with run/build/prepare.")
        if saved != fingerprint:
            raise ValueError("Existing output has a different configuration. Use a NEW --out directory.")
        if (out / "sources.jsonl").exists():
            existing = read_jsonl(out / "sources.jsonl")
            for r in existing:
                if normalized_hash(load_audio(root / r["source_path"])) != r["audio_hash"]:
                    raise ValueError(f"Source changed since prepare: {r['source_path']}")
            print(f"Reusing verified fixed split: {len(existing)} sources")
            return existing
    rows = inspect_corpus(args)
    selected = []
    for split in ("train", "test"):
        selected.extend(select_balanced([r for r in rows if r["split"] == split],
                                        getattr(args, f"{split}_count"), stable_seed(args.seed, split)))
    rows = selected
    valid, errors, hashes = [], [], {}
    for r in rows:
        try:
            x = load_audio(root / r["source_path"])
            duration = len(x) / SR
            if not args.min_duration <= duration <= args.max_duration:
                raise ValueError("actual_duration_filter")
            if abs(duration - r["duration_manifest"]) > 0.15:
                raise ValueError("manifest_duration_mismatch")
            if np.sqrt(np.mean(x * x)) < 1e-5:
                raise ValueError("silent_audio")
            h = normalized_hash(x)
            if h in hashes:
                previous = hashes[h]
                if previous["split"] != r["split"]:
                    raise RuntimeError(f"CROSS_SPLIT_DUPLICATE: {previous['source_path']} == {r['source_path']}. Resolve duplicate source audio before modeling.")
                raise ValueError(f"duplicate_normalized_audio:{previous['source_id']}")
            hashes[h] = r
            valid.append(dict(r, duration=duration, audio_hash=h,
                              input_peak=float(np.max(np.abs(x)))))
        except RuntimeError:
            raise
        except Exception as exc:
            errors.append(dict(r, reason=str(exc)))
    counts = Counter((r["split"], r["speaker_id"]) for r in valid)
    rows = [r for r in valid if counts[(r["split"], r["speaker_id"])] >= 2]
    if not rows:
        raise ValueError("No valid source pool remains.")
    if {r["split"] for r in rows} != {"train", "test"}:
        raise ValueError("Both native train and test must contain usable sources.")
    rows = make_assignments(rows, args.folds)
    for split in ("train", "test"):
        actual = sum(r["split"] == split for r in rows)
        print(f"{split}: selected {actual}/{getattr(args, split + '_count')} requested sources")
    write_jsonl(out / "sources.jsonl", rows)
    write_csv(out / "sources.csv", rows)
    write_jsonl(out / "prepare_excluded.jsonl", errors)
    dump_json(out / "config.json", fingerprint)
    print(f"Prepared {len(rows)} sources; ORIGINAL train/test preserved. CV only within train.")
    return rows


def choose_span(words, total_samples, rng, target_duration=None):
    candidates = []
    for i in range(len(words)):
        for length in range(2, 6):
            part = words[i:i + length]
            if len(part) != length:
                continue
            start = int(round(float(part[0]["start"]) * SR))
            end = int(round(float(part[-1]["end"]) * SR))
            duration = (end - start) / SR
            if start < int(0.35 * SR) or end > total_samples - int(0.35 * SR):
                continue
            if 0.4 <= duration <= 2.5:
                text = " ".join(w["word"].strip() for w in part)
                if len(text_key(text).split()) >= 2:
                    candidates.append((start, end, text))
    if not candidates:
        raise ValueError("No internal 2–5-word span of 0.4–2.5 seconds.")
    if target_duration is not None:
        candidates.sort(key=lambda c: abs((c[1] - c[0]) / SR - target_duration))
        candidates = candidates[:min(5, len(candidates))]
    return rng.choice(candidates)


def match_gain(insert, reference):
    a = float(np.sqrt(np.mean(insert ** 2)))
    b = float(np.sqrt(np.mean(reference ** 2)))
    if a < 1e-6 or b < 1e-6:
        raise ValueError("Silent insertion or silent replaced span.")
    return insert * np.clip(b / a, 10 ** (-10 / 20), 10 ** (10 / 20))


def edit_audio(original, start, end, insert, crossfade, fake):
    before, after = original[:start], original[end:]
    c = int(crossfade)
    if not (0 <= start < end <= len(original)):
        raise ValueError("Invalid source interval")
    if c < 0 or c * 2 >= len(insert) or c > min(len(before), len(after)):
        raise ValueError("Invalid crossfade")
    if c:
        ramp = (np.arange(c, dtype=np.float32) + 1) / (c + 1)
        left = before[-c:] * (1 - ramp) + insert[:c] * ramp
        right = insert[-c:] * (1 - ramp) + after[:c] * ramp
        result = np.concatenate([before[:-c], left, insert[c:-c], right, after[c:]])
        offset = len(before) - c
        mixed = [(offset, offset + c), (offset + len(insert) - c, offset + len(insert))]
    else:
        result = np.concatenate([before, insert, after])
        offset, mixed = len(before), []
    intervals = [(offset, offset + len(insert))] if fake else []
    # Whole-utterance attenuation only when needed, same rule for all classes.
    peak = float(np.max(np.abs(result)))
    gain = min(1.0, 0.98 / max(peak, 1e-12))
    result = (result * gain).astype(np.float32)
    return result, intervals, mixed, [offset, offset + len(insert)], gain


def frame_grid(n):
    starts = np.arange(0, n, HOP, dtype=np.int64)
    ends = np.minimum(starts + HOP, n)
    return starts, ends, (starts + ends) / (2 * SR)


def intersection_lengths(starts, ends, intervals):
    lengths = np.zeros(len(starts), np.int64)
    for a, b in intervals:
        lengths += np.maximum(0, np.minimum(ends, b) - np.maximum(starts, a))
    return lengths


def label_frames(n, fake_intervals, mixed_intervals, borders=()):
    starts, ends, times = frame_grid(n)
    fraction = intersection_lengths(starts, ends, fake_intervals) / (ends - starts)
    # Exclude crossfades from loss: a mixed waveform has no pure real/fake label.
    valid = intersection_lengths(starts, ends, mixed_intervals) == 0
    border = np.zeros(len(starts), bool)
    for b in borders:
        border |= np.abs(times - b / SR) <= 0.04
    return {"time_s": times, "start_sample": starts, "end_sample": ends,
            "fake_fraction": fraction.astype(np.float32),
            "y": (fraction >= 0.5).astype(np.uint8),
            "label_valid": valid, "is_splice_border": border}


class SpeechBackend:
    """Lazy imports: inspect/prepare/basic features do not load TTS or torch."""
    def __init__(self, args, out):
        self.args, self.out = args, Path(out)
        self.whisper = self.tts = None
        self.generator = None

    def words(self, path):
        x = load_audio(path)
        cache = self.out / "cache" / "alignment" / (normalized_hash(x) + ".json")
        if cache.exists():
            data = read_json(cache)
            if data["model"] == self.args.whisper_model:
                return data["words"]
        if self.whisper is None:
            from faster_whisper import WhisperModel
            self.whisper = WhisperModel(self.args.whisper_model, device="cpu", compute_type="int8")
        segments, _ = self.whisper.transcribe(x, language="ru", word_timestamps=True,
                                             vad_filter=False, beam_size=5)
        words = [{"word": w.word.strip(), "start": float(w.start), "end": float(w.end)}
                 for seg in segments for w in (seg.words or []) if w.word.strip()]
        words = [w for w in words if 0 <= w["start"] < w["end"] <= len(x) / SR + 0.05]
        if not words:
            raise ValueError("Whisper returned no words")
        dump_json(cache, {"model": self.args.whisper_model, "words": words})
        return words

    def synthesize(self, text, reference, destination, seed, generator):
        import torch
        if self.generator != generator:
            self.release()
            if generator == "chatterbox":
                from chatterbox.mtl_tts import ChatterboxMultilingualTTS
                self.tts = ChatterboxMultilingualTTS.from_pretrained(device=self.args.tts_device)
            elif generator == "xtts":
                # Same narrow compatibility shim as in the user's working notebook.
                # No files in site-packages are changed, no license acceptance is automated.
                import transformers.pytorch_utils as pytorch_utils
                if not hasattr(pytorch_utils, "isin_mps_friendly"):
                    pytorch_utils.isin_mps_friendly = torch.isin
                from TTS.api import TTS
                self.tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(self.args.tts_device)
            else:
                raise ValueError(f"Unsupported generator: {generator}")
            self.generator = generator
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        with torch.inference_mode():
            if generator == "chatterbox":
                generated = self.tts.generate(text, language_id="ru", audio_prompt_path=str(reference))
                x = generated.detach().cpu().float().numpy()
                rate = int(self.tts.sr)
            else:
                x = np.asarray(self.tts.tts(text=text, speaker_wav=str(reference), language="ru"), dtype=np.float32)
                rate = int(self.tts.synthesizer.output_sample_rate)
        x = x.mean(axis=0) if x.ndim == 2 else x
        if rate != SR:
            g = math.gcd(rate, SR)
            x = resample_poly(x, SR // g, rate // g).astype(np.float32)
        if not np.isfinite(x).all() or not len(x):
            raise ValueError("Invalid TTS output")
        peak = float(np.max(np.abs(x)))
        if peak > 0.98:
            x = x * (0.98 / peak)
        save_audio(destination, x)

    def release(self):
        self.tts = self.whisper = None
        self.generator = None
        gc.collect()
        if "torch" in sys.modules:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def generators_for(args, split):
    return getattr(args, split + "_generators").split(",")


def build_triplet(args, source, donor, backend, generator):
    root, out = Path(args.root), Path(args.out)
    sid = source["source_id"]
    cache_record = out / "records" / f"{sid}_{generator}.json"
    if cache_record.exists():
        result = read_json(cache_record)
        if all((out / r["audio_path"]).exists() and (out / r["labels_path"]).exists() for r in result):
            return result
    original = load_audio(root / source["source_path"])
    donor_audio = load_audio(root / donor["source_path"])
    if normalized_hash(original) != source["audio_hash"] or normalized_hash(donor_audio) != donor["audio_hash"]:
        raise ValueError("Source/donor changed after split")
    rng = random.Random(stable_seed(args.seed, sid))
    start, end, phrase = choose_span(backend.words(root / source["source_path"]), len(original), rng)
    donor_start, donor_end, donor_text = choose_span(
        backend.words(root / donor["source_path"]), len(donor_audio), rng, (end - start) / SR)
    if not 0.5 <= (donor_end - donor_start) / (end - start) <= 1.8:
        raise ValueError("REAL donor duration ratio outside [0.5, 1.8]")
    tts_path = out / "cache" / "tts" / f"{sid}_{generator}.wav"
    tts_path.parent.mkdir(parents=True, exist_ok=True)
    # Reuse only a cache saved for this fixed plan; plan changes require a new out.
    if not tts_path.exists():
        backend.synthesize(phrase, root / donor["source_path"], tts_path,
                           stable_seed(args.seed, sid + generator), generator)
    fake = load_audio(tts_path)
    fake_words = backend.words(tts_path)
    recognized = " ".join(w["word"] for w in fake_words)
    similarity = SequenceMatcher(None, text_key(phrase), text_key(recognized)).ratio()
    if similarity < args.asr_similarity:
        raise ValueError(f"TTS ASR QC failed: similarity={similarity:.3f}")
    a = max(0, int(round((fake_words[0]["start"] - 0.03) * SR)))
    b = min(len(fake), int(round((fake_words[-1]["end"] + 0.05) * SR)))
    fake = fake[a:b]
    if not 0.5 <= len(fake) / (end - start) <= 1.8:
        raise ValueError("FAKE duration ratio outside [0.5, 1.8]")
    fake = match_gain(fake, original[start:end])
    real_insert = match_gain(donor_audio[donor_start:donor_end], original[start:end])
    c = int(round(args.crossfade_ms * SR / 1000))
    results = []
    for kind in ("BONAFIDE", "REAL_SPLICE", "PARTIAL_FAKE"):
        sample_id = f"{sid}_{kind.lower()}" + (f"_{generator}" if kind == "PARTIAL_FAKE" else "")
        if kind == "BONAFIDE":
            gain = min(1.0, 0.98 / max(float(np.max(np.abs(original))), 1e-12))
            audio, intervals, mixed, borders = original * gain, [], [], []
            insert_text = ""
        else:
            is_fake = kind == "PARTIAL_FAKE"
            audio, intervals, mixed, borders, gain = edit_audio(
                original, start, end, fake if is_fake else real_insert, c, is_fake)
            insert_text = phrase if is_fake else donor_text
        audio_rel, labels_rel = f"audio/{sample_id}.wav", f"labels/{sample_id}.npz"
        save_audio(out / audio_rel, audio)
        exported_hash = normalized_hash(load_audio(out / audio_rel))
        # REAL+REAL is still a valid negative even inside its crossfade.
        # Only REAL+FAKE mixtures have an ambiguous authenticity target.
        labels = label_frames(len(audio), intervals, mixed if intervals else [], borders)
        (out / "labels").mkdir(exist_ok=True)
        np.savez_compressed(out / labels_rel, **labels)
        results.append({"sample_id": sample_id, "source_id": sid,
                        "speaker_id": source["speaker_id"], "book_id": source["book_id"],
                        "source_path": source["source_path"], "source_hash": source["audio_hash"],
                        "reference_source_id": donor["source_id"] if kind != "BONAFIDE" else "",
                        "reference_hash": donor["audio_hash"] if kind != "BONAFIDE" else "",
                        "sample_type": kind, "generator": generator if kind == "PARTIAL_FAKE" else "",
                        "split": source["split"], "fold": source["fold"],
                        "audio_path": audio_rel, "labels_path": labels_rel,
                        "audio_hash": exported_hash,
                        "duration_s": len(audio) / SR, "num_samples": len(audio),
                        "sample_rate": SR, "label_file": int(bool(intervals)),
                        "fake_intervals_samples": [list(v) for v in intervals],
                        "mixed_intervals_samples": [list(v) for v in mixed],
                        "splice_borders_samples": borders, "crossfade_ms": args.crossfade_ms if kind != "BONAFIDE" else 0,
                        "source_cut_samples": [start, end] if kind != "BONAFIDE" else [],
                        "insert_text": insert_text, "tts_asr_similarity": similarity if kind == "PARTIAL_FAKE" else None,
                        "export_gain": float(gain), "channel": "clean",
                        "basic_path": f"features/basic/{sample_id}.npz",
                        "wav2vec_path": f"features/wav2vec/{sample_id}.npz",
                        "hubert_path": f"features/hubert/{sample_id}.npz"})
    dump_json(cache_record, results)
    return results


def complete_samples(args, sources, available):
    """Publish only complete sets; failed generations cannot change the class mix."""
    by_source = defaultdict(list)
    for r in available.values():
        by_source[r["source_id"]].append(r)
    result = []
    for source in sources:
        rows = by_source[source["source_id"]]
        expected = {("BONAFIDE", ""), ("REAL_SPLICE", "")} | {
            ("PARTIAL_FAKE", g) for g in generators_for(args, source["split"])}
        if {(r["sample_type"], r["generator"]) for r in rows} == expected:
            result.extend(sorted(rows, key=lambda r: r["sample_id"]))
    return result


def build(args, backend=None):
    out = Path(args.out)
    rows = prepare(args)
    dump_json(out / "environment.json", environment())
    pools = defaultdict(list)
    for r in rows:
        pools[(r["split"], r["fold"], r["speaker_id"])].append(r)
    backend = backend or SpeechBackend(args, out)
    available, failed = {}, []
    try:
        # Run each model once over all its sources, avoiding reload per utterance.
        for generator in GENERATORS:
            pending = [r for r in rows if generator in generators_for(args, r["split"])]
            for i, r in enumerate(pending):
                pool = pools[(r["split"], r["fold"], r["speaker_id"])]
                donors = sorted([d for d in pool if d["source_id"] != r["source_id"]], key=lambda d: d["source_id"])
                donor = random.Random(stable_seed(args.seed, r["source_id"] + "donor")).choice(donors)
                try:
                    for sample in build_triplet(args, r, donor, backend, generator):
                        available[sample["sample_id"]] = sample
                    print(f"{generator} [{i + 1}/{len(pending)}] OK {r['source_id']}", flush=True)
                except ImportError:
                    # A missing/broken package affects every source; stop at the first error.
                    raise
                except Exception as exc:
                    failed.append({"source_id": r["source_id"], "generator": generator, "reason": repr(exc)})
                    print(f"{generator} [{i + 1}/{len(pending)}] SKIP {r['source_id']}: {exc}", flush=True)
                    write_jsonl(out / "build_failures.jsonl", failed)
                # Already completed source sets remain reviewable after interruption.
                write_jsonl(out / "manifest.jsonl", complete_samples(args, rows, available))
            backend.release()
    finally:
        backend.release()
    samples = complete_samples(args, rows, available)
    write_jsonl(out / "build_failures.jsonl", failed)
    export_manifests(out, samples, args.folds)
    successful = {r["source_id"] for r in samples}
    dump_json(out / "build_report.json", {
        "planned_sources": len(rows), "successful_sources": len(successful),
        "omitted_sources": [r["source_id"] for r in rows if r["source_id"] not in successful],
        "examples": len(samples), "failed_generations": len(failed),
        "by_split_type_generator": dict(Counter(f"{r['split']}:{r['sample_type']}:{r['generator']}" for r in samples))})
    if not samples:
        raise ValueError("No complete source sets; see build_failures.jsonl")
    print(f"Built {len(samples)} examples from {len(successful)}/{len(rows)} sources; failed generations {len(failed)}")
    return samples


def export_manifests(out, samples, folds):
    fields = ["sample_id", "source_id", "sample_type", "generator", "duration_s", "split", "fold",
              "label_file", "audio_path", "labels_path", "basic_path", "wav2vec_path", "hubert_path"]
    write_csv(out / "manifest.csv", samples, fields)
    write_jsonl(out / "manifest.jsonl", samples)
    write_csv(out / "splits" / "train.csv", [r for r in samples if r["split"] == "train"], fields)
    write_csv(out / "splits" / "test.csv", [r for r in samples if r["split"] == "test"], fields)
    test = [r for r in samples if r["split"] == "test"]
    for generator in GENERATORS:
        if any(r["generator"] == generator for r in test):
            write_csv(out / "splits" / f"test_{generator}.csv",
                      [r for r in test if not r["generator"] or r["generator"] == generator], fields)
    for k in range(folds):
        write_csv(out / "splits" / f"fold_{k}_train.csv", [r for r in samples if r["split"] == "train" and r["fold"] != k], fields)
        write_csv(out / "splits" / f"fold_{k}_val.csv", [r for r in samples if r["split"] == "train" and r["fold"] == k], fields)


def triangle_filters(points, frequencies):
    weights = []
    for a, b, c in zip(points[:-2], points[1:-1], points[2:]):
        weights.append(np.maximum(0, np.minimum((frequencies - a) / (b - a), (c - frequencies) / (c - b))))
    return np.array(weights, np.float32)


def differences(x):
    # Symmetric +/-2-frame derivative; fixed local operation, no learned statistics.
    padded = np.pad(x, ((2, 2), (0, 0)), mode="edge")
    return ((padded[3:-1] - padded[1:-3]) + 2 * (padded[4:] - padded[:-4])) / 10


def basic_features(x):
    _, _, times = frame_grid(len(x))
    centers = np.rint(times * SR).astype(np.int64)
    padded = np.pad(x, (WINDOW, WINDOW))
    frames = np.stack([padded[c + WINDOW - WINDOW // 2:c + WINDOW + WINDOW // 2] for c in centers])
    win = np.hanning(WINDOW).astype(np.float32)
    amplitude = np.abs(np.fft.rfft(frames * win, n=NFFT)) / win.sum()
    power = amplitude ** 2
    frequencies = np.fft.rfftfreq(NFFT, 1 / SR)
    mel_max = 2595 * np.log10(1 + 8000 / 700)
    mel_points = 700 * (10 ** (np.linspace(0, mel_max, 82) / 2595) - 1)
    mel_bank = triangle_filters(mel_points, frequencies)
    linear_bank = triangle_filters(np.linspace(0, 8000, 130), frequencies)
    log_mel = 10 * np.log10(np.maximum(power @ mel_bank.T, 1e-12))
    log_linear = np.log(np.maximum(power @ linear_bank.T, 1e-12))
    lfcc = dct(log_linear, type=2, norm="ortho", axis=1)[:, :20]
    delta = differences(lfcc)
    lfcc60 = np.concatenate([lfcc, delta, differences(delta)], axis=1)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    total = np.maximum(amplitude.sum(axis=1), 1e-12)
    norm = amplitude / total[:, None]
    centroid = (norm * frequencies).sum(axis=1)
    bandwidth = np.sqrt((norm * (frequencies[None, :] - centroid[:, None]) ** 2).sum(axis=1))
    rolloff = frequencies[np.minimum((np.cumsum(norm, axis=1) < 0.85).sum(axis=1), len(frequencies) - 1)]
    flatness = np.exp(np.log(np.maximum(power, 1e-12)).mean(axis=1)) / np.maximum(power.mean(axis=1), 1e-12)
    flux = np.sum(np.diff(norm, axis=0, prepend=norm[:1]) ** 2, axis=1)
    # np.signbit treats zero as nonnegative; same convention at train/inference.
    zcr = np.mean(np.diff(np.signbit(frames), axis=1), axis=1)
    crest = np.max(np.abs(frames), axis=1) / np.maximum(rms, 1e-12)
    scalars = np.column_stack([20 * np.log10(np.maximum(rms, 1e-12)), zcr, centroid,
                              bandwidth, rolloff, flatness, flux, crest])
    features = np.concatenate([log_mel, lfcc60, scalars], axis=1).astype(np.float32)
    names = [f"mel_{i:03}" for i in range(80)] + [f"lfcc_{i:02}" for i in range(20)] + \
            [f"lfcc_delta_{i:02}" for i in range(20)] + [f"lfcc_delta2_{i:02}" for i in range(20)] + SCALARS
    if not np.isfinite(features).all():
        raise ValueError("Nonfinite acoustic features")
    return {"X": features, "time_s": times, "feature_names": np.array(names)}


def convolution_geometry(config):
    jump, receptive = 1, 1
    for kernel, stride in zip(config.conv_kernel, config.conv_stride):
        receptive += (int(kernel) - 1) * jump
        jump *= int(stride)
    return jump, receptive


def align_ssl(native, native_times, target_times):
    if native.ndim != 2 or len(native) != len(native_times) or not len(native):
        raise ValueError("Invalid SSL tensor/timestamps")
    # Fixed time interpolation, with nearest endpoint outside the native support.
    return np.column_stack([np.interp(target_times, native_times, native[:, j])
                            for j in range(native.shape[1])]).astype(np.float32)


def extract_features(args, samples=None):
    out = Path(args.out)
    samples = read_jsonl(out / "manifest.jsonl") if samples is None else samples
    requested = args.features.split(",")
    if any(v not in ("basic", "wav2vec", "hubert") for v in requested):
        raise ValueError("--features accepts basic,wav2vec,hubert")
    for group in requested:
        if group == "basic":
            for i, r in enumerate(samples):
                dest = out / r["basic_path"]
                if not dest.exists():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    temp = dest.with_name(dest.stem + ".tmp.npz")
                    np.savez_compressed(temp, **basic_features(load_audio(out / r["audio_path"])))
                    temp.replace(dest)
                print(f"basic [{i + 1}/{len(samples)}]", flush=True)
            continue
        import torch
        from transformers import AutoFeatureExtractor, AutoModel
        todo = [r for r in samples if not (out / r[f"{group}_path"]).exists()]
        if not todo:
            print(f"{group}: cached")
            continue
        device = args.ssl_device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        model_name = MODELS[group]
        existing_config = out / "features" / f"{group}_config.json"
        prior = read_json(existing_config) if existing_config.exists() else {}
        if prior and prior.get("model") != model_name:
            raise ValueError(f"Existing {group} model differs; cannot mix feature encoders")
        pinned_revision = prior.get("revision") or None
        processor = AutoFeatureExtractor.from_pretrained(model_name, revision=pinned_revision)
        model = AutoModel.from_pretrained(model_name, revision=pinned_revision).to(device).eval()
        jump, receptive = convolution_geometry(model.config)
        if jump != HOP:
            raise ValueError(f"Unexpected SSL stride {jump}")
        revision = getattr(model.config, "_commit_hash", None)
        dump_json(out / "features" / f"{group}_config.json", {
            "model": model_name, "revision": revision, "hidden_size": model.config.hidden_size,
            "layer": "last_hidden_state", "stride_samples": jump,
            "receptive_field_samples": receptive, "sample_rate": SR,
            "alignment": "linear interpolation by native convolution centers; nearest endpoint extrapolation",
            "device": device, "frozen": True})
        for i, r in enumerate(todo):
            x = load_audio(out / r["audio_path"])
            inputs = processor(x, sampling_rate=SR, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.inference_mode():
                native = model(**inputs).last_hidden_state[0].float().cpu().numpy()
            _, _, times = frame_grid(len(x))
            native_times = (np.arange(len(native)) * jump + (receptive - 1) / 2) / SR
            X = align_ssl(native, native_times, times)
            if X.shape[1] != 1024 or not np.isfinite(X).all():
                raise ValueError(f"Invalid {group} output {X.shape}")
            dest = out / r[f"{group}_path"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            temp = dest.with_name(dest.stem + ".tmp.npz")
            np.savez_compressed(temp, X=X, time_s=times, model=np.array(model_name),
                                revision=np.array(revision or "unknown"))
            temp.replace(dest)
            print(f"{group} [{i + 1}/{len(todo)}] {X.shape}", flush=True)
            del inputs, native, X
        del model, processor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    dump_json(out / "environment.json", environment())


def environment():
    versions = {}
    for name in ("numpy", "scipy", "scikit-learn", "torch", "torchaudio", "transformers",
                 "faster-whisper", "chatterbox-tts", "coqui-tts"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not-installed"
    return {"python": sys.version, "platform": platform.platform(), "versions": versions}


def assert_no_leakage(samples, sources, folds, train_generators="chatterbox", test_generators="chatterbox,xtts"):
    source_by_id = {r["source_id"]: r for r in sources}
    if len(source_by_id) != len(sources):
        raise ValueError("Duplicate source IDs")
    owners = defaultdict(set)
    for s in sources:
        owners[s["audio_hash"]].add((s["split"], s["fold"]))
    if any(len(x) > 1 for x in owners.values()):
        raise ValueError("Same normalized source audio occurs in different splits/folds")
    speaker_owner = defaultdict(set)
    for s in sources:
        speaker_owner[(s["split"], s["speaker_id"])].add(s["fold"])
    if any(len(x) > 1 for x in speaker_owner.values()):
        raise ValueError("Speaker leakage across train folds")
    ids = set()
    for r in samples:
        if r["sample_id"] in ids:
            raise ValueError("Duplicate sample ID")
        ids.add(r["sample_id"])
        source = source_by_id[r["source_id"]]
        if (r["split"], r["fold"]) != (source["split"], source["fold"]):
            raise ValueError("Derived example crossed source split")
        ref = r.get("reference_source_id")
        if ref:
            donor = source_by_id[ref]
            if (donor["split"], donor["fold"]) != (r["split"], r["fold"]):
                raise ValueError("Reference/donor leakage")
    by_source = defaultdict(set)
    for r in samples:
        by_source[r["source_id"]].add((r["sample_type"], r["generator"]))
    for sid, actual in by_source.items():
        expected_generators = source_by_id[sid].get("generators") or (
            train_generators if source_by_id[sid]["split"] == "train" else test_generators)
        expected = {("BONAFIDE", ""), ("REAL_SPLICE", "")} | {
            ("PARTIAL_FAKE", g) for g in expected_generators.split(",")}
        if actual != expected or sum(r["source_id"] == sid for r in samples) != len(expected):
            raise ValueError(f"Incomplete or unexpected source variants: {sid}")
    dev = [r for r in samples if r["split"] == "train"]
    test = [r for r in samples if r["split"] == "test"]
    if not dev or not test:
        raise ValueError("No development or test examples after QC")
    for k in range(folds):
        train = [r for r in dev if r["fold"] != k]
        val = [r for r in dev if r["fold"] == k]
        for label, part in (("train", train), ("val", val)):
            if {r["label_file"] for r in part} != {0, 1}:
                raise ValueError(f"Fold {k}: missing classes in {label} after QC")


def validate(args, rows=None, sources=None, publish=True):
    out = Path(args.out)
    rows = read_jsonl(out / "manifest.jsonl") if rows is None else rows
    sources = read_jsonl(out / "sources.jsonl") if sources is None else sources
    saved = read_json(out / "config.json")
    assert_no_leakage(rows, sources, args.folds, saved["train_generators"], saved["test_generators"])
    checked, frames = Counter(), Counter()
    groups = args.features.split(",")
    for r in rows:
        x = load_audio(out / r["audio_path"])
        if len(x) != r["num_samples"]:
            raise ValueError("Audio length mismatch")
        if normalized_hash(x) != r["audio_hash"]:
            raise ValueError(f"Exported audio changed: {r['sample_id']}")
        expected = label_frames(len(x), r["fake_intervals_samples"],
                                r["mixed_intervals_samples"] if r["label_file"] else [],
                                r["splice_borders_samples"])
        with np.load(out / r["labels_path"], allow_pickle=False) as labels:
            for key, values in expected.items():
                if not np.array_equal(labels[key], values):
                    raise ValueError(f"Label mismatch {r['sample_id']}:{key}")
            valid = labels["label_valid"]
            frames[f"{r['split']}:real"] += int(np.sum((labels["y"] == 0) & valid))
            frames[f"{r['split']}:fake"] += int(np.sum((labels["y"] == 1) & valid))
            frames[f"{r['split']}:ignored"] += int(np.sum(~valid))
            if r["label_file"] and not np.any((labels["y"] == 1) & valid):
                raise ValueError("No valid positive frames")
            for group in groups:
                path = out / r[f"{group}_path"]
                if not path.exists():
                    raise ValueError(f"Missing {group} features: {path}")
                with np.load(path, allow_pickle=False) as f:
                    X = f["X"]
                    dimensions = 148 if group == "basic" else 1024
                    if X.shape != (len(valid), dimensions) or not np.isfinite(X).all():
                        raise ValueError(f"Bad features {path}: {X.shape}")
                    if not np.array_equal(f["time_s"], labels["time_s"]):
                        raise ValueError(f"Time alignment mismatch: {path}")
                    if group != "basic" and str(f["model"]) != MODELS[group]:
                        raise ValueError("Unexpected frozen encoder")
        checked[f"{r['split']}:{r['sample_type']}"] += 1
    duration_stats = {}
    for split in ("train", "test"):
        for kind in ("BONAFIDE", "REAL_SPLICE", "PARTIAL_FAKE"):
            ds = [r["duration_s"] for r in rows if r["split"] == split and r["sample_type"] == kind]
            if ds:
                duration_stats[f"{split}:{kind}"] = {"count": len(ds), "seconds_total": float(sum(ds)),
                    "seconds_mean": float(np.mean(ds)), "seconds_median": float(np.median(ds)),
                    "seconds_min": float(min(ds)), "seconds_max": float(max(ds))}
    report = {"validation_passed": True, "examples": len(rows),
              "successful_sources": len({r['source_id'] for r in rows}),
              "planned_sources": len(sources), "examples_by_split_type": dict(checked),
              "frames_by_split_class": dict(frames),
              "speakers_by_split": {s: len({r['speaker_id'] for r in rows if r['split'] == s}) for s in ('train', 'test')},
              "cv_folds": args.folds, "feature_groups": groups,
              "examples_by_generator": dict(Counter(r["generator"] for r in rows if r["generator"])),
              "speaker_overlap_native_splits": sorted({r["speaker_id"] for r in sources if r["split"] == "train"} &
                                                      {r["speaker_id"] for r in sources if r["split"] == "test"}),
              "duration_statistics": duration_stats,
              "cv_example_counts": {str(k): {"train": sum(r['split'] == 'train' and r['fold'] != k for r in rows),
                                               "val": sum(r['split'] == 'train' and r['fold'] == k for r in rows)} for k in range(args.folds)},
              "note": "Variants share a source, not independent observations. Native train/test preserved; see speaker overlap. CV is grouped by speaker within train. REAL+FAKE crossfade frames are excluded from loss/metrics; REAL+REAL crossfades remain valid negatives."}
    if publish:
        dump_json(out / "validation_report.json", report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        export_manifests(out, rows, args.folds)
    return report


def load_xy(out, record, groups):
    arrays = []
    with np.load(out / record["labels_path"], allow_pickle=False) as labels:
        mask = labels["label_valid"]
        y = labels["y"][mask]
        times = labels["time_s"]
    for group in groups:
        with np.load(out / record[f"{group}_path"], allow_pickle=False) as data:
            if not np.array_equal(data["time_s"], times):
                raise ValueError("Feature/label timing differs")
            arrays.append(data["X"][mask])
    return np.concatenate(arrays, axis=1), y


def train_baseline(out, rows, groups, seed, epochs):
    from sklearn.linear_model import SGDClassifier
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    counts = np.zeros(2, dtype=np.int64)
    for r in rows:
        X, y = load_xy(out, r, groups)
        scaler.partial_fit(X)
        counts += np.bincount(y, minlength=2)
    if np.any(counts == 0):
        raise ValueError("Training fold has only one frame class")
    weights = {int(i): float(counts.sum() / (2 * counts[i])) for i in (0, 1)}
    model = SGDClassifier(loss="log_loss", alpha=1e-4, random_state=seed, class_weight=weights)
    rng = random.Random(seed)
    for epoch in range(epochs):
        order = list(rows)
        rng.shuffle(order)
        for r in order:
            X, y = load_xy(out, r, groups)
            model.partial_fit(scaler.transform(X), y, classes=np.array([0, 1]))
        print(f"baseline epoch {epoch + 1}/{epochs}", flush=True)
    return scaler, model, counts.tolist()


def baseline_metrics(out, rows, groups, scaler, model):
    from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, confusion_matrix
    ys, scores = [], []
    for r in rows:
        X, y = load_xy(out, r, groups)
        ys.append(y)
        scores.append(model.predict_proba(scaler.transform(X))[:, 1])
    y, p = np.concatenate(ys), np.concatenate(scores)
    pred = p >= 0.5
    return {"frame_f1": float(f1_score(y, pred, zero_division=0)),
            "frame_precision": float(precision_score(y, pred, zero_division=0)),
            "frame_recall": float(recall_score(y, pred, zero_division=0)),
            "frame_roc_auc": float(roc_auc_score(y, p)),
            "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
            "threshold": 0.5, "frames": len(y)}


def cross_validate(args):
    validate(args)
    out, groups = Path(args.out), args.features.split(",")
    dev = [r for r in read_jsonl(out / "manifest.jsonl") if r["split"] == "train"]
    results = []
    for fold in range(args.folds):
        train = [r for r in dev if r["fold"] != fold]
        val = [r for r in dev if r["fold"] == fold]
        scaler, model, counts = train_baseline(out, train, groups, args.seed + fold, args.epochs)
        results.append(dict(fold=fold, train_frames_by_class=counts,
                            **baseline_metrics(out, val, groups, scaler, model)))
        print(results[-1], flush=True)
    metrics = ["frame_f1", "frame_precision", "frame_recall", "frame_roc_auc"]
    report = {"baseline": "SGD logistic classification of frozen per-frame features; no temporal network",
              "features": groups, "epochs": args.epochs, "folds": results,
              "mean": {k: float(np.mean([r[k] for r in results])) for k in metrics},
              "std": {k: float(np.std([r[k] for r in results], ddof=1)) for k in metrics},
              "test_used_for_training_or_selection": False}
    dump_json(out / "cv_results.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def evaluate_test(args):
    out, groups = Path(args.out), args.features.split(",")
    if not (out / "cv_results.json").exists():
        raise ValueError("Run cv and choose settings without test first.")
    if (out / "test_results.json").exists():
        raise ValueError("Test was already evaluated. Do not retune on this same held-out result.")
    cv = read_json(out / "cv_results.json")
    if groups != cv["features"] or args.epochs != cv["epochs"]:
        raise ValueError("Final settings must match the chosen cv configuration.")
    validate(args)
    rows = read_jsonl(out / "manifest.jsonl")
    train, test = [r for r in rows if r["split"] == "train"], [r for r in rows if r["split"] == "test"]
    scaler, model, counts = train_baseline(out, train, groups, args.seed, args.epochs)
    report = {"baseline": cv["baseline"], "features": groups, "epochs": args.epochs,
              "train_frames_by_class": counts, "all_test": baseline_metrics(out, test, groups, scaler, model),
              "test_by_generator": {g: baseline_metrics(out, [r for r in test if not r["generator"] or r["generator"] == g],
                                                       groups, scaler, model)
                                    for g in args.test_generators.split(",")},
              "unseen_generators": sorted({r["generator"] for r in test if r["generator"]} -
                                          {r["generator"] for r in train if r["generator"]})}
    dump_json(out / "test_results.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["audit", "prepare", "build", "features", "validate", "run", "cv", "evaluate-test"])
    p.add_argument("--root", default=r"C:\ulstu\maga\ML")
    p.add_argument("--out", default=r"C:\ulstu\maga\ML\partial_spoof_pilot_v2")
    p.add_argument("--train-manifest", default=None, help="Defaults to <root>/train/manifest.json (JSONL)")
    p.add_argument("--test-manifest", default=None, help="Defaults to <root>/test/manifest.json (JSONL)")
    p.add_argument("--train-count", type=int, default=240)
    p.add_argument("--test-count", type=int, default=60)
    p.add_argument("--train-generators", default="chatterbox,xtts")
    p.add_argument("--test-generators", default="chatterbox,xtts")
    p.add_argument("--asr-similarity", type=float, default=0.65)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--min-duration", type=float, default=3)
    p.add_argument("--max-duration", type=float, default=12)
    p.add_argument("--crossfade-ms", type=float, default=10)
    p.add_argument("--whisper-model", default="small")
    p.add_argument("--tts-device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--ssl-device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--features", default="basic,wav2vec,hubert")
    p.add_argument("--epochs", type=int, default=5, help="Optional simple baseline only")
    return p


def main():
    args = parser().parse_args()
    if min(args.train_count, args.test_count) < 2 or args.folds < 2 or args.crossfade_ms < 0:
        raise ValueError("Invalid train/test counts, folds or crossfade")
    if not 0 <= args.asr_similarity <= 1 or not 0 < args.min_duration < args.max_duration:
        raise ValueError("Invalid QC threshold or duration limits")
    for split in ("train", "test"):
        values = generators_for(args, split)
        if len(values) != len(set(values)) or not set(values) <= set(GENERATORS) or not all(values):
            raise ValueError("Generators: use chatterbox, xtts or chatterbox,xtts (no spaces)")
    if args.command == "audit":
        inspect_corpus(args)
    elif args.command == "prepare":
        prepare(args)
    elif args.command == "build":
        build(args)
    elif args.command == "features":
        extract_features(args)
    elif args.command == "validate":
        validate(args)
    elif args.command == "cv":
        cross_validate(args)
    elif args.command == "evaluate-test":
        evaluate_test(args)
    elif args.command == "run":
        build(args)
        extract_features(args)
        validate(args)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
