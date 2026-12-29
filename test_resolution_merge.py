"""Offline regression of three independently batched resolution workers."""

import json
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from resolution_pilot import FOCUS, IMAGE_SIZES, file_sha256, merge_workers, run
from run_loop import INITIAL_RULE, LABELS, write_json


class FixtureBackend:
    model = SimpleNamespace(dtype="torch.bfloat16")
    compute_dtype = "bfloat16"
    revision = "synthetic-test-revision"

    def __init__(self, model_id, batch_size, seed, *, image_size, load_in_4bit):
        self.image_size = image_size
        self.batch_size = batch_size

    def predict(self, rule, paths):
        assert rule == INITIAL_RULE and len(paths) <= self.batch_size
        out = []
        for path in paths:
            label, index = path.stem.split("-")
            if label == "EF0" and int(index) < {448: 9, 672: 3, 896: 3}[self.image_size]:
                label = "undamaged"
            out.append(label)
        return out


class ResolutionMergeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        rows = []
        for label in LABELS:
            for index in range(48 if label in FOCUS else 16):
                stem = f"{label}-{index}"
                path = cls.root / f"{stem}.png"
                Image.new("RGB", (8, 4), (index, 0, 0)).save(path)
                rows.append({"id": stem, "image": path.name, "label": label,
                             "event": f"event-{index % 3}", "tile": f"tile-{index % 17}"})
        (cls.root / "diagnosis.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
        base = dict(data=cls.root, seed=11, focus_per_class=48, other_per_class=16,
                    model="fixture", load_in_4bit=False)
        cls.workers = []
        with redirect_stdout(StringIO()):
            for size, batch in zip(IMAGE_SIZES, (12, 7, 3)):
                directory = cls.root / str(size)
                args = Namespace(**base, out=directory, sizes=[size], batch_size=batch)
                run(args, FixtureBackend, None)
                cls.workers.append(directory)
            cls.sequential = run(Namespace(**base, out=cls.root / "one", sizes=list(IMAGE_SIZES),
                                           batch_size=8), FixtureBackend, None)

    def test_matches_single_worker(self):
        target = self.root / "merged"
        multi = merge_workers(self.workers[::-1], target)
        self.assertEqual(multi["resolution_selection"], self.sequential["resolution_selection"])
        self.assertEqual(multi["resolution_selection"]["recommended_size"], 672)
        self.assertEqual(multi["paired_changes"], self.sequential["paired_changes"])
        for size, batch in zip(IMAGE_SIZES, (12, 7, 3)):
            self.assertEqual(multi["per_size"][size]["metrics"], self.sequential["per_size"][size]["metrics"])
            self.assertEqual(multi["per_size"][size]["batch_size"], batch)
            name = f"predictions_{size}.jsonl"
            self.assertEqual(file_sha256(target / name), file_sha256(self.root / "one" / name))
        with self.assertRaises(FileExistsError):
            merge_workers(self.workers, target)

    def test_mismatched_and_incomplete_runs_are_not_published(self):
        target = self.root / "inconsistent"
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            merge_workers([self.workers[0]] * 3, target)
        with self.assertRaisesRegex(ValueError, "exactly one"):
            merge_workers(self.workers[:2], target)
        config_path = self.workers[-1] / "config.json"
        source = config_path.read_bytes()
        self.addCleanup(config_path.write_bytes, source)
        for key, value in (("seed", 23), ("weight_precision_request", "NF4"),
                           ("model_revision", "different"), ("rule", "changed")):
            with self.subTest(field=key):
                config = json.loads(source)
                config[key] = value
                write_json(config_path, config)
                with self.assertRaisesRegex(ValueError, key):
                    merge_workers(self.workers, target)
                self.assertFalse(target.exists())

    def test_modified_predictions_are_not_published(self):
        path = self.workers[0] / "predictions_448.jsonl"
        source = path.read_bytes()
        self.addCleanup(path.write_bytes, source)
        path.write_bytes(b"\n".join(source.splitlines()[:-1]))
        target = self.root / "incomplete"
        with self.assertRaisesRegex(ValueError, "checksum"):
            merge_workers(self.workers, target)
        self.assertFalse(target.exists())


if __name__ == "__main__":
    unittest.main()
