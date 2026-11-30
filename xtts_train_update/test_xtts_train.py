"""Offline tests of an in-place extension; no real TTS/SSL quality claims."""
import contextlib
import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import build_dataset as b
import add_xtts_train as extension
from test_builder import FixtureSpeechWithQC


class Speech(FixtureSpeechWithQC):
    def words(self, path):
        # Production ASR is waveform-based; this filename-based fixture must
        # follow an atomic .tmp.wav -> .wav rename used by the extension.
        key = str(path)
        temp = str(Path(path).with_name(Path(path).stem + ".tmp.wav"))
        if key not in self.phrases and temp in self.phrases:
            self.phrases[key] = self.phrases[temp]
        return super().words(path)


class FailFirst(Speech):
    def __init__(self):
        super().__init__()
        self.failed = False

    def synthesize(self, *args):
        if not self.failed:
            self.failed = True
            raise ValueError("fixture failed generation")
        return super().synthesize(*args)


def old_hashes(out):
    return {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
            for folder in ("audio", "labels", "features")
            for p in (out / folder).rglob("*") if p.is_file()}


class ExtensionTests(unittest.TestCase):
    def make_old(self, temp):
        root, out = Path(temp) / "corpus", Path(temp) / "dataset"
        for split, speakers in (("train", range(3)), ("test", range(3, 4))):
            manifest = []
            for speaker in speakers:
                for clip in range(2):
                    rel = f"{split}/audio/{speaker}/book/{clip}.wav"
                    t = np.arange(4 * b.SR) / b.SR
                    b.save_audio(root / rel, 0.08 * np.sin(2 * np.pi * (120 + speaker * 17 + clip * 3) * t))
                    manifest.append({"audio_filepath": rel, "duration": 4,
                                     "text": "один два три четыре пять шесть"})
            b.write_jsonl(root / split / "manifest.json", manifest)
        args = b.parser().parse_args([
            "run", "--root", str(root), "--out", str(out), "--train-count", "6",
            "--test-count", "2", "--folds", "3", "--features", "basic",
            "--train-generators", "chatterbox"])
        rows = b.build(args, Speech())
        b.extract_features(args)
        b.validate(args)
        self.assertEqual(len(rows), 26)
        return args, rows

    def assert_old_preserved(self, out, rows, hashes, test_csv):
        by_id = {r["sample_id"]: r for r in b.read_jsonl(out / "manifest.jsonl")}
        for row in rows:
            self.assertEqual(by_id[row["sample_id"]], row)
        for rel, digest in hashes.items():
            self.assertEqual(hashlib.sha256((out / rel).read_bytes()).hexdigest(), digest, rel)
        self.assertEqual((out / "splits/test.csv").read_bytes(), test_csv)

    def test_add_preserve_resume_and_validate(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            args, rows = self.make_old(temp)
            out = Path(args.out)
            hashes = old_hashes(out)
            test_csv = (out / "splits/test.csv").read_bytes()
            b.dump_json(out / "cv_results.json", {"old": True})
            b.dump_json(out / "test_results.json", {"old": True})
            speech = Speech()
            report = extension.add_xtts_train(out, backend=speech)
            self.assertEqual(report["examples"], 32)
            self.assertEqual(speech.calls, ["xtts"] * 6)
            self.assert_old_preserved(out, rows, hashes, test_csv)
            self.assertTrue((out / "backup_before_xtts_train/manifest.jsonl").exists())
            self.assertFalse((out / "cv_results.json").exists())
            self.assertFalse((out / "test_results.json").exists())
            with self.assertRaisesRegex(ValueError, "extended in place"):
                b.prepare(args)
            again = Speech()
            second = extension.add_xtts_train(out, backend=again)
            self.assertEqual(second["examples"], 32)
            self.assertEqual(again.calls, [])
            self.assert_old_preserved(out, rows, hashes, test_csv)
            # The updated entry point can validate using saved generator choices.
            self.assertTrue(b.validate(args)["validation_passed"])

    def test_failure_keeps_all_old_examples_and_retry_adds_one(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            args, rows = self.make_old(temp)
            out = Path(args.out)
            hashes = old_hashes(out)
            test_csv = (out / "splits/test.csv").read_bytes()
            report = extension.add_xtts_train(out, backend=FailFirst())
            self.assertEqual(report["examples"], 31)
            self.assertEqual(b.read_json(out / "xtts_train_report.json")["failed_xtts_train"], 1)
            self.assert_old_preserved(out, rows, hashes, test_csv)
            retry = Speech()
            report = extension.add_xtts_train(out, backend=retry)
            self.assertEqual(report["examples"], 32)
            self.assertEqual(retry.calls, ["xtts"])
            self.assert_old_preserved(out, rows, hashes, test_csv)

    def test_interrupted_feature_extraction_can_resume(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            args, rows = self.make_old(temp)
            out = Path(args.out)
            before = (out / "manifest.jsonl").read_bytes()
            def interrupted(args, samples):
                b.extract_features(args, samples=samples[:2])
                raise KeyboardInterrupt()
            with self.assertRaises(KeyboardInterrupt):
                extension.add_xtts_train(out, backend=Speech(), feature_runner=interrupted)
            self.assertEqual((out / "manifest.jsonl").read_bytes(), before)
            retry = Speech()
            self.assertEqual(extension.add_xtts_train(out, backend=retry)["examples"], 32)
            self.assertEqual(retry.calls, [])

    def test_interrupted_record_write_can_resume_without_overwriting_old(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            args, rows = self.make_old(temp)
            out = Path(args.out)
            hashes, test_csv = old_hashes(out), (out / "splits/test.csv").read_bytes()
            real_dump = b.dump_json
            interrupted = False
            def crash_once(path, value):
                nonlocal interrupted
                if Path(path).parent.name == "records" and "xtts_train_extension" in str(path) and not interrupted:
                    interrupted = True
                    raise KeyboardInterrupt()
                return real_dump(path, value)
            speech = Speech()
            with patch.object(b, "dump_json", side_effect=crash_once), self.assertRaises(KeyboardInterrupt):
                extension.add_xtts_train(out, backend=speech)
            self.assertEqual(extension.add_xtts_train(out, backend=speech)["examples"], 32)
            self.assertEqual(speech.calls, ["xtts"] * 6)
            self.assert_old_preserved(out, rows, hashes, test_csv)

    def test_invalid_new_features_are_not_published(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            args, rows = self.make_old(temp)
            out = Path(args.out)
            before = (out / "manifest.jsonl").read_bytes()
            def bad_features(args, samples):
                b.extract_features(args, samples=samples)
                path = out / samples[0]["basic_path"]
                with np.load(path) as data:
                    times = data["time_s"]
                np.savez_compressed(path, X=np.zeros((len(times), 1)), time_s=times)
            with self.assertRaisesRegex(ValueError, "Bad features"):
                extension.add_xtts_train(out, backend=Speech(), feature_runner=bad_features)
            self.assertEqual((out / "manifest.jsonl").read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
