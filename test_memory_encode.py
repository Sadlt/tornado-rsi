import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

import memory_encode as encoder


class FeatureCacheTests(unittest.TestCase):
    def test_whole_building_and_letterbox(self):
        image = Image.new("RGB", (4, 2), (10, 20, 30))
        stream = io.BytesIO()
        image.save(stream, format="PNG")
        actual = encoder.letterbox(stream.getvalue())
        self.assertEqual(actual.shape, (336, 336, 3))
        self.assertTrue(np.all(actual[:84] == 128))
        self.assertTrue(np.all(actual[84:252] == np.array([10, 20, 30])))
        self.assertTrue(np.all(actual[252:] == 128))

    def test_completed_cache_checks_images_manifest_and_order(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            images = [base / "a.png", base / "b.png"]
            for f in images:
                f.write_bytes(f.name.encode())
            manifest = base / "dataset.jsonl"
            manifest.write_text("\n".join(json.dumps({"id": f.stem, "image": f.name}) for f in images))
            rows, digest = encoder.read_manifest(manifest, base)
            features = np.eye(2, encoder.DIM, dtype=np.float32)
            path = base / "features.npz"
            encoder.write_cache(path, rows, features, [encoder.file_sha(f) for f in images], digest, [])
            restored, _, _ = encoder.read_cache(path, rows, digest, check_files=True)
            np.testing.assert_array_equal(restored, features)
            with self.assertRaisesRegex(ValueError, "fingerprint differs"):
                encoder.read_cache(path, rows, "different", check_files=False)
            with self.assertRaisesRegex(ValueError, "IDs differ"):
                encoder.read_cache(path, rows[::-1], digest, check_files=False)
            images[1].write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "crop bytes changed"):
                encoder.read_cache(path, rows, digest, check_files=True)

    def test_duplicate_crop_and_nonunit_vectors_fail(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            manifest = base / "set.jsonl"
            line = json.dumps({"id": "first", "image": "images/first.png"})
            manifest.write_text(line + "\n" + line)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                encoder.read_manifest(manifest, base)
            with self.assertRaisesRegex(ValueError, "non-unit"):
                encoder.validate_matrix(np.zeros((1, encoder.DIM), dtype=np.float32), 1)


if __name__ == "__main__":
    unittest.main()
