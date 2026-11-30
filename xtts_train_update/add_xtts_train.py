#!/usr/bin/env python3
"""Add XTTS to an existing train without rebuilding any old examples.

Run from the folder containing this file and the updated build_dataset.py:
    python add_xtts_train.py
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import build_dataset as b


def snapshot(out):
    backup = out / "backup_before_xtts_train"
    ready = backup / "snapshot_ready.json"
    if not ready.exists():
        if not (out / "manifest.jsonl").is_file():
            raise FileNotFoundError(f"No existing dataset at {out}")
        backup.mkdir(exist_ok=True)
        # Only small metadata are copied. Old WAV/NPZ are never replaced.
        for pattern in ("*.json", "*.jsonl", "*.csv"):
            for path in out.glob(pattern):
                shutil.copy2(path, backup / path.name)
        if (out / "splits").exists():
            shutil.copytree(out / "splits", backup / "splits", dirs_exist_ok=True)
        for name in ("config.json", "sources.jsonl", "manifest.jsonl"):
            if not (backup / name).is_file():
                raise FileNotFoundError(name)
        b.dump_json(ready, {"backup_complete": True})
    return backup


def cached_row_is_intact(out, record):
    return ((out / record["audio_path"]).is_file()
            and (out / record["labels_path"]).is_file()
            and b.normalized_hash(b.load_audio(out / record["audio_path"])) == record["audio_hash"])


def make_xtts(args, anchor, source, donor, backend, stage):
    """Reuse the exact cut, text, voice reference and split of its Chatterbox sibling."""
    out, root = Path(args.out), Path(args.root)
    sid = source["source_id"]
    sample_id = f"{sid}_partial_fake_xtts"
    record_path = stage / "records" / f"{sid}.json"
    if record_path.exists():
        saved = b.read_json(record_path)
        if cached_row_is_intact(out, saved):
            return saved
        raise ValueError(f"Cached added example changed: {sample_id}")
    if (source["split"], source["fold"], source["speaker_id"]) != (
            donor["split"], donor["fold"], donor["speaker_id"]):
        raise ValueError("Reference/donor leakage")
    original = b.load_audio(root / source["source_path"])
    reference = b.load_audio(root / donor["source_path"])
    if b.normalized_hash(original) != source["audio_hash"] or b.normalized_hash(reference) != donor["audio_hash"]:
        raise ValueError("Original/reference changed since dataset preparation")
    start, end = anchor["source_cut_samples"]
    phrase = anchor["insert_text"]
    raw = stage / "tts" / f"{sid}.wav"
    raw.parent.mkdir(parents=True, exist_ok=True)
    if not raw.exists():
        temp = raw.with_name(raw.stem + ".tmp.wav")
        backend.synthesize(phrase, root / donor["source_path"], temp,
                           b.stable_seed(args.seed, sid + "xtts"), "xtts")
        temp.replace(raw)
    fake = b.load_audio(raw)
    words = backend.words(raw)
    recognized = " ".join(w["word"] for w in words)
    similarity = SequenceMatcher(None, b.text_key(phrase), b.text_key(recognized)).ratio()
    if similarity < args.asr_similarity:
        raise ValueError(f"XTTS ASR QC failed: similarity={similarity:.3f}")
    a = max(0, round((words[0]["start"] - 0.03) * b.SR))
    z = min(len(fake), round((words[-1]["end"] + 0.05) * b.SR))
    fake = fake[a:z]
    if not 0.5 <= len(fake) / (end - start) <= 1.8:
        raise ValueError("XTTS duration ratio outside [0.5, 1.8]")
    fake = b.match_gain(fake, original[start:end])
    audio, intervals, mixed, borders, gain = b.edit_audio(
        original, start, end, fake, round(args.crossfade_ms * b.SR / 1000), True)
    audio_rel, labels_rel = f"audio/{sample_id}.wav", f"labels/{sample_id}.npz"
    intent = stage / "pending" / f"{sid}.json"
    expected_intent = {"sample_id": sample_id, "audio_path": audio_rel, "labels_path": labels_rel}
    owned = intent.exists() and b.read_json(intent) == expected_intent
    # Refuse to overwrite an unexplained pre-existing file.
    for rel in (audio_rel, labels_rel):
        if (out / rel).exists() and not owned:
            raise ValueError(f"Untracked new file already exists: {rel}; inspect before retry")
    # If interrupted between WAV, labels and record writes, only our own new files
    # may be completed on retry. Existing dataset examples never get an intent.
    b.dump_json(intent, expected_intent)
    temp_audio = out / "audio" / f"{sample_id}.tmp.wav"
    b.save_audio(temp_audio, audio)
    temp_audio.replace(out / audio_rel)
    labels = b.label_frames(len(audio), intervals, mixed, borders)
    temp_labels = out / "labels" / f"{sample_id}.tmp.npz"
    np.savez_compressed(temp_labels, **labels)
    temp_labels.replace(out / labels_rel)
    result = dict(anchor, sample_id=sample_id, generator="xtts", audio_path=audio_rel,
                  labels_path=labels_rel, duration_s=len(audio) / b.SR, num_samples=len(audio),
                  audio_hash=b.normalized_hash(b.load_audio(out / audio_rel)),
                  fake_intervals_samples=[list(v) for v in intervals],
                  mixed_intervals_samples=[list(v) for v in mixed],
                  splice_borders_samples=borders, tts_asr_similarity=similarity,
                  export_gain=float(gain),
                  basic_path=f"features/basic/{sample_id}.npz",
                  wav2vec_path=f"features/wav2vec/{sample_id}.npz",
                  hubert_path=f"features/hubert/{sample_id}.npz")
    b.dump_json(record_path, result)
    return result


def add_xtts_train(dataset, root=None, backend=None, feature_runner=None):
    out = Path(dataset).resolve()
    backup = snapshot(out)
    stage = out / "xtts_train_extension"
    stage.mkdir(exist_ok=True)
    config = b.read_json(backup / "config.json")
    sources = b.read_jsonl(backup / "sources.jsonl")
    baseline = b.read_jsonl(backup / "manifest.jsonl")
    source_by_id = {r["source_id"]: r for r in sources}
    base_by_id = {r["sample_id"]: r for r in baseline}
    current = {r["sample_id"]: r for r in b.read_jsonl(out / "manifest.jsonl")}
    for sid, row in base_by_id.items():
        if current.get(sid) != row:
            raise ValueError("Existing manifest was changed outside this update; no data were replaced")
    targets = [r for r in baseline if r["split"] == "train" and r["generator"] == "chatterbox"]
    allowed_new = {f"{r['source_id']}_partial_fake_xtts" for r in targets}
    if set(current) - set(base_by_id) - allowed_new:
        raise ValueError("Unexpected examples added outside this update")
    args = b.parser().parse_args(["features", "--out", str(out)])
    for name in vars(args):
        if name in config:
            setattr(args, name, config[name])
    args.out = str(out)
    args.root = str(root) if root is not None else config["root"]
    args.train_generators = "chatterbox,xtts"
    args.test_generators = config["test_generators"]
    backend = backend or b.SpeechBackend(args, out)
    added, failures = [], []
    try:
        for i, anchor in enumerate(targets, 1):
            sample_id = f"{anchor['source_id']}_partial_fake_xtts"
            if sample_id in base_by_id:
                continue
            try:
                source = source_by_id[anchor["source_id"]]
                donor = source_by_id[anchor["reference_source_id"]]
                added.append(make_xtts(args, anchor, source, donor, backend, stage))
                print(f"XTTS train [{i}/{len(targets)}] OK {sample_id}", flush=True)
            except ImportError:
                raise
            except Exception as exc:
                if sample_id in current or (isinstance(backend, b.SpeechBackend) and backend.tts is None):
                    raise
                failures.append({"source_id": anchor["source_id"], "reason": repr(exc)})
                print(f"XTTS train [{i}/{len(targets)}] SKIP: {exc}", flush=True)
            b.write_jsonl(stage / "candidates.jsonl", added)
            b.write_jsonl(stage / "failures.jsonl", failures)
    finally:
        backend.release()
    # Only new rows are passed to extraction; all original NPZ stay untouched.
    if added:
        print("Extracting features ONLY for added XTTS train examples", flush=True)
        (feature_runner or b.extract_features)(args, samples=added)
    combined = baseline + added
    actual_generators = {}
    for row in combined:
        if row["generator"]:
            actual_generators.setdefault(row["source_id"], set()).add(row["generator"])
    updated_sources = [dict(s, generators=",".join(sorted(actual_generators[s["source_id"]])))
                       if s["source_id"] in actual_generators else
                       dict(s, generators=config[s["split"] + "_generators"]) for s in sources]
    b.assert_no_leakage(combined, updated_sources, args.folds, args.train_generators, args.test_generators)
    # Validate all new arrays and their timing before publishing updated lists.
    report = b.validate(args, rows=combined, sources=updated_sources, publish=False)
    # Preserve the old reports; their metrics describe the old training data.
    changed = set(current) != {r["sample_id"] for r in combined}
    if changed:
        for name in ("cv_results.json", "test_results.json"):
            path = out / name
            if path.exists():
                path.replace(backup / f"{path.stem}_{time.time_ns()}.json")
    new_config = dict(config, train_generators="chatterbox,xtts",
                      xtts_train_extension={"baseline_examples": len(baseline), "added_examples": len(added)})
    b.dump_json(out / "config.json", new_config)
    b.write_jsonl(out / "sources.jsonl", updated_sources)
    b.write_csv(out / "sources.csv", updated_sources)
    b.export_manifests(out, combined, args.folds)
    b.dump_json(out / "validation_report.json", report)
    summary = {"baseline_examples_preserved": len(baseline), "target_train_sources": len(targets),
               "added_xtts_train": len(added), "failed_xtts_train": len(failures),
               "total_examples": len(combined), "old_audio_and_features_rebuilt": False,
               "test_examples_preserved": sum(r["split"] == "test" for r in baseline),
               "by_split_generator": dict(Counter(f"{r['split']}:{r['generator']}" for r in combined if r["generator"])),
               "note": "All original examples retained. Some sources may have only Chatterbox if the new XTTS failed QC. XTTS is now a known training generator."}
    b.dump_json(out / "xtts_train_report.json", summary)
    if (backup / "build_report.json").exists():
        build_report = b.read_json(backup / "build_report.json")
        build_report.update(examples=len(combined), xtts_train_extension_report="xtts_train_report.json",
                            by_split_type_generator=dict(Counter(
                                f"{r['split']}:{r['sample_type']}:{r['generator']}" for r in combined)))
        b.dump_json(out / "build_report.json", build_report)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=r"C:\ulstu\maga\ML\partial_spoof_pilot_v2")
    parser.add_argument("--root", default=None, help="Override original corpus root only if it moved")
    args = parser.parse_args()
    add_xtts_train(args.dataset, args.root)


if __name__ == "__main__":
    main()
