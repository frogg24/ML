"""Local correctness tests. The fixture synthesizer below is NOT a speech generator.
It is used only to test file construction, labels and leakage assertions.
Run: python -m unittest -v test_builder.py
"""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import build_dataset as b


class FailOneXTTS:
    """Wrap a fixture to test a recoverable per-source synthesis failure."""
    def __init__(self, base):
        self.base, self.failed = base, False

    def words(self, path):
        return self.base.words(path)

    def synthesize(self, text, reference, destination, seed, generator):
        if generator == "xtts" and not self.failed:
            self.failed = True
            raise ValueError("fixture synthesis failure")
        return self.base.synthesize(text, reference, destination, seed, generator)

    def release(self):
        self.base.release()


class FixtureSpeech:
    def words(self, path):
        return [{"word": w, "start": 0.5 + i * 0.4, "end": 0.9 + i * 0.4}
                for i, w in enumerate(["один", "два", "три", "четыре", "пять", "шесть"])]

    def synthesize(self, text, reference, destination, seed, generator):
        # A deterministic non-speech signal, sufficient for IO/annotation tests.
        t = np.arange(int(3.3 * b.SR)) / b.SR
        x = 0.1 * np.sin(2 * np.pi * (250 + seed % 100) * t)
        b.save_audio(destination, x)
        self.generated_text = text

    def release(self):
        pass


class FixtureSpeechWithQC(FixtureSpeech):
    def __init__(self):
        self.phrases = {}
        self.calls = []

    def synthesize(self, text, reference, destination, seed, generator):
        self.calls.append(generator)
        # Output words use the original selected phrase, so QC remains meaningful.
        words = text.split()
        duration = len(words) * 0.4 + 0.08
        t = np.arange(int(duration * b.SR)) / b.SR
        b.save_audio(destination, 0.1 * np.sin(2 * np.pi * (250 + seed % 100) * t))
        self.phrases[str(destination)] = words

    def words(self, path):
        if str(path) in self.phrases:
            return [{"word": w, "start": i * 0.4, "end": (i + 1) * 0.4}
                    for i, w in enumerate(self.phrases[str(path)])]
        return super().words(path)


class BuilderTests(unittest.TestCase):
    def test_crossfade_provenance_and_length(self):
        x, insert = np.ones(1600, np.float32) * 0.1, np.ones(500, np.float32) * 0.2
        result, fake, mixed, border, _ = b.edit_audio(x, 400, 1000, insert, 80, True)
        self.assertEqual(len(result), 1600 - 600 + 500 - 160)
        self.assertEqual(fake, [(320, 820)])
        self.assertEqual(mixed, [(320, 400), (740, 820)])
        self.assertEqual(border, [320, 820])
        real, intervals, _, _, _ = b.edit_audio(x, 400, 1000, insert, 80, False)
        self.assertEqual(intervals, [])
        self.assertEqual(len(real), len(result))

    def test_fraction_and_mixed_mask(self):
        labels = b.label_frames(641, [(160, 480)], [(320, 360)])
        np.testing.assert_allclose(labels["fake_fraction"], [0.5, 0.5, 0])
        np.testing.assert_array_equal(labels["y"], [1, 1, 0])
        np.testing.assert_array_equal(labels["label_valid"], [True, False, True])
        self.assertEqual(labels["end_sample"][-1], 641)

    def test_features_are_finite_and_named(self):
        for x in (np.zeros(1000, np.float32),
                  np.sin(np.arange(4000) * 2 * np.pi * 200 / b.SR).astype(np.float32)):
            result = b.basic_features(x)
            self.assertEqual(result["X"].shape, (len(b.frame_grid(len(x))[0]), 148))
            self.assertEqual(len(result["feature_names"]), 148)
            self.assertTrue(np.isfinite(result["X"]).all())
        # A 200 Hz tone should have its spectral centroid near 200 Hz.
        f = b.basic_features(np.sin(np.arange(16000) * 2 * np.pi * 200 / b.SR).astype(np.float32))
        self.assertAlmostEqual(float(np.median(f["X"][2:-2, 142])), 200, delta=8)

    def test_native_geometry_and_time_alignment(self):
        cfg = SimpleNamespace(conv_kernel=[10, 3, 3, 3, 3, 2, 2], conv_stride=[5, 2, 2, 2, 2, 2, 2])
        self.assertEqual(b.convolution_geometry(cfg), (320, 400))
        native_times = np.array([0.01246875, 0.03246875, 0.05246875])
        native = np.repeat(native_times[:, None], 1024, axis=1)
        target = np.array([0.01, 0.03, 0.05, 0.07])
        aligned = b.align_ssl(native, native_times, target)
        self.assertEqual(aligned.shape, (4, 1024))
        np.testing.assert_allclose(aligned[:, 0], np.clip(target, native_times[0], native_times[-1]), atol=1e-8)

    def test_no_single_speaker_fake_cv(self):
        rows = [{"source_id": str(i), "speaker_id": "only", "split": "train"} for i in range(10)]
        with self.assertRaisesRegex(ValueError, "speakers"):
            b.make_assignments(rows, 5)

    def test_corpus_roundtrip_and_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "corpus"
            out = Path(temp) / "result"
            for split, speakers in (("train", range(8)), ("test", range(8, 10))):
                manifest = []
                for speaker in speakers:
                    for clip in range(4):
                        rel = f"{split}/audio/{speaker}/book/{clip}.wav"
                        path = root / rel
                        t = np.arange(4 * b.SR) / b.SR
                        # Same filenames in different folders: test path resolution.
                        x = 0.08 * np.sin(2 * np.pi * (120 + speaker * 17 + clip * 3) * t)
                        b.save_audio(path, x)
                        manifest.append({"audio_filepath": rel, "duration": 4,
                                         "text": "один два три четыре пять шесть"})
                b.write_jsonl(root / split / "manifest.json", manifest)
            args = b.parser().parse_args(["run", "--root", str(root), "--out", str(out),
                                          "--train-generators", "chatterbox", "--train-count", "24", "--test-count", "8", "--features", "basic", "--folds", "3", "--epochs", "1"])
            with contextlib.redirect_stdout(io.StringIO()):
                speech = FixtureSpeechWithQC()
                rows = b.build(args, speech)
                self.assertEqual(len(rows), 104)
                self.assertEqual(speech.calls.count("chatterbox"), 32)
                self.assertEqual(speech.calls.count("xtts"), 8)
                self.assertFalse(any(r["generator"] == "xtts" for r in rows if r["split"] == "train"))
                self.assertTrue(all(r["source_path"].startswith(r["split"] + "/") for r in rows))
                again = FixtureSpeechWithQC()
                self.assertEqual(b.build(args, again), rows)
                self.assertEqual(again.calls, [])
                self.assertTrue((out / "splits/test_xtts.csv").exists())
                for r in rows:
                    if r["sample_type"] == "REAL_SPLICE":
                        with np.load(out / r["labels_path"]) as labels:
                            self.assertTrue(labels["label_valid"].all())
                            self.assertFalse(labels["y"].any())
                b.extract_features(args)
                report = b.validate(args)
                self.assertTrue(report["validation_passed"])
                b.cross_validate(args)
                self.assertFalse(b.read_json(out / "cv_results.json")["test_used_for_training_or_selection"])
                b.evaluate_test(args)
                self.assertTrue((out / "test_results.json").exists())
                self.assertEqual(b.read_json(out / "test_results.json")["unseen_generators"], ["xtts"])
                with self.assertRaisesRegex(ValueError, "already"):
                    b.evaluate_test(args)
                # Corrupt a reference assignment and verify leakage is rejected.
                sources = b.read_jsonl(out / "sources.jsonl")
                bad = [dict(r) for r in rows]
                first = next(r for r in bad if r["split"] == "train" and r["reference_source_id"])
                first["reference_source_id"] = next(s["source_id"] for s in sources if s["split"] == "test")
                with self.assertRaisesRegex(ValueError, "Reference/donor leakage"):
                    b.assert_no_leakage(bad, sources, 3)
                # Failed XTTS removes that source's whole set; retry restores it.
                args.out = str(Path(temp) / "partial-result")
                partial = b.build(args, FailOneXTTS(FixtureSpeechWithQC()))
                self.assertEqual(len(partial), 100)
                self.assertEqual(sum(r["split"] == "test" for r in partial), 28)
                self.assertEqual(len(b.read_json(Path(args.out) / "build_report.json")["omitted_sources"]), 1)
                retry = FixtureSpeechWithQC()
                recovered = b.build(args, retry)
                self.assertEqual(len(recovered), 104)
                self.assertEqual(retry.calls, ["xtts"])
                # Changing the fixed plan cannot silently reuse prior results.
                args.train_count += 1
                with self.assertRaisesRegex(ValueError, "different configuration"):
                    b.prepare(args)

    def test_same_train_speaker_across_folds_is_rejected(self):
        sources = [{"source_id": "a", "speaker_id": "s", "audio_hash": "a", "split": "train", "fold": 0},
                   {"source_id": "b", "speaker_id": "s", "audio_hash": "b", "split": "train", "fold": 1}]
        with self.assertRaisesRegex(ValueError, "Speaker leakage"):
            b.assert_no_leakage([], sources, 3)


if __name__ == "__main__":
    unittest.main()
