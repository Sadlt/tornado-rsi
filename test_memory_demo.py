import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from make_memory_demo import COUNTS, compare_values, package, replay, sums
from memory_data import ROLES, lines_bytes
from memory_encode import DIM, write_cache
from memory_loop import LABELS


class TeacherPackageTest(unittest.TestCase):
    def test_float_drift_does_not_relax_discrete_decisions(self):
        compare_values([0.25], [0.25000001], "offsets")
        with self.assertRaisesRegex(ValueError, "offsets"):
            compare_values([0.25], [0.251], "offsets")
        with self.assertRaisesRegex(ValueError, "accepted"):
            compare_values({"accepted": False}, {"accepted": 0}, "round")

    def test_cpu_replay_from_authorized_crops(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cohort, features, demo = root / "cohort", root / "features", root / "demo"
            features.mkdir()
            metadata = {"gt_sha256": "test-fixture", "roles": {}}
            authorized = set()
            for j, role in enumerate(ROLES):
                folder = cohort / "images" / role
                folder.mkdir(parents=True)
                rows, paths, checksums = [], [], []
                for i in range((COUNTS[role] + 1) * len(LABELS)):
                    uid = f"{j * 100 + i:024x}"
                    path = folder / f"{uid}.png"
                    Image.new("RGB", (2, 2), (i, j, 0)).save(path)
                    rows.append(dict(id=uid, tile=uid, event=f"{j:024x}",
                                     label=LABELS[i % 5], image=path.relative_to(cohort).as_posix()))
                    paths.append((uid, path))
                    checksums.append(hashlib.sha256(path.read_bytes()).hexdigest())
                    if i < COUNTS[role] * len(LABELS):
                        authorized.add(uid)
                raw = lines_bytes(rows)
                (cohort / f"{role}.jsonl").write_bytes(raw)
                signature = hashlib.sha256(raw).hexdigest()
                metadata["roles"][role] = {"manifest_sha256": signature}
                x = np.random.default_rng(j).normal(size=(len(rows), DIM)).astype(np.float32)
                x /= np.linalg.norm(x, axis=1, keepdims=True)
                write_cache(features / f"{role}.npz", paths, x, checksums, signature, [])
            (cohort / "cohort.json").write_text(json.dumps(metadata), encoding="utf8")
            package(cohort, features, demo, allowed=authorized)
            crops = list((demo / "images").rglob("*.png"))
            self.assertEqual({p.stem for p in crops}, authorized)
            self.assertEqual((demo / "SHA256SUMS").read_text(encoding="utf8"), sums(demo))
            replay(demo, root / "independent")
            for folder in ("eval", "residual-eval"):
                self.assertEqual((demo / "reference" / folder / "predictions.csv").read_bytes(),
                                 (root / "independent" / folder / "predictions.csv").read_bytes())
            # A self-consistent package checksum alone cannot verify an incorrect reference.
            for name in ("eval/predictions.csv", "residual-eval/predictions.csv",
                         "fit/rounds.jsonl", "residual-fit/rounds.jsonl",
                         "fit/frozen.json", "residual-fit/frozen.json"):
                with self.subTest(file=name):
                    path = demo / "reference" / name
                    original = path.read_bytes()
                    if name.endswith(".csv"):
                        lines = original.splitlines()
                        fields = lines[1].split(b",")
                        fields[-1] = b"EF0" if fields[-1] != b"EF0" else b"EF1"
                        lines[1] = b",".join(fields)
                        path.write_bytes(b"\n".join(lines))
                    elif name.endswith(".jsonl"):
                        lines = original.splitlines()
                        row = json.loads(lines[0])
                        row["accepted"] = not row["accepted"]
                        lines[0] = json.dumps(row).encode()
                        path.write_bytes(b"\n".join(lines))
                    else:
                        frozen = json.loads(original)
                        state = frozen["states"]["11"]
                        bank = state["bank_ids"] if "bank_ids" in state else state["dynamic"][-1]
                        bank.reverse()
                        path.write_bytes(json.dumps(frozen).encode())
                    (demo / "SHA256SUMS").write_bytes(sums(demo).encode())
                    with self.assertRaisesRegex(ValueError, "Replay mismatch at " + name):
                        replay(demo, root / "mismatch")
                    self.assertFalse((root / "mismatch").exists())
                    path.write_bytes(original)
            (demo / "SHA256SUMS").write_bytes(sums(demo).encode())
            crops[0].write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "checksum"):
                replay(demo, root / "changed")


if __name__ == "__main__":
    unittest.main()
