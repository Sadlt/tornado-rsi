"""CPU regressions for classification batching using simulated allocator counters."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from model_backend import QwenBackend


class FakeGpu:
    class OutOfMemoryError(RuntimeError):
        pass

    def __init__(self):
        self.external = 50
        self.reserved = 500
        self.oom_at = 9999
        self.batches = []

    def classify(self, rule, images):
        self.batches.append(tuple(images))
        if len(images) >= self.oom_at:
            raise self.OutOfMemoryError("CUDA out of memory")
        self.peak_alloc = 500 + 20 * len(images)
        self.reserved = max(self.reserved, self.peak_alloc + 30)
        self.peak_reserved = self.reserved
        return list(images)

    def mem_get_info(self, device):
        return max(0, 1000 - self.reserved - self.external), 1000

    def memory_allocated(self, device):
        return 500

    def memory_reserved(self, device):
        return self.reserved

    def max_memory_allocated(self, device):
        return self.peak_alloc

    def max_memory_reserved(self, device):
        return self.peak_reserved

    def reset_peak_memory_stats(self, device):
        self.peak_alloc = 500
        self.peak_reserved = self.reserved

    def empty_cache(self):
        self.reserved = 500

    def synchronize(self, device):
        pass


class MemoryBatchTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.gpu = FakeGpu()
        backend = self.backend = QwenBackend.__new__(QwenBackend)
        backend._torch = SimpleNamespace(cuda=self.gpu)
        backend.device = 0
        backend.batch_size = 64
        backend._initial_batch = None
        backend._memory_target = 0.92
        backend._memory_log = Path(self.temp.name) / "batches.jsonl"
        backend.image_size = 448
        backend._predict_batch = self.gpu.classify

    def log(self):
        return [json.loads(line) for line in self.backend._memory_log.read_text().splitlines()]

    def test_uses_actual_requests_preserves_tail_and_restarts_at_new_size(self):
        # Single-image calls do not cause artificial warm-ups or shrink the next full batch.
        self.assertEqual(self.backend.predict("", [99]), [99])
        ids = list(range(22))
        self.assertEqual(self.backend.predict("", ids), ids)
        self.assertEqual([len(b) for b in self.gpu.batches], [1, 8, 14])
        self.assertFalse(self.log()[-1]["full_batch"])
        self.assertEqual(self.log()[-1]["next_batch"], 16)
        ids = list(range(90))
        self.assertEqual(self.backend.predict("", ids), ids)
        records = self.log()
        self.assertEqual(records[3]["actual_batch"], 16)
        stable = [r for r in records if r["stable"]]
        self.assertTrue(stable)
        self.assertTrue(all(r["actual_batch"] == 17 for r in stable))
        self.assertTrue(all(r["estimated_device_peak_bytes"] <= 920 for r in stable))
        self.assertTrue(all(r["next_batch"] <= r["actual_batch"] * 2 for r in records if r["full_batch"]))
        self.assertEqual(self.backend.size_peak_reserved_bytes, 870)
        self.backend.image_size = 448
        self.assertEqual(self.backend._next_batch, 17)
        self.backend.image_size = 896
        self.assertEqual(self.backend.size_peak_reserved_bytes, 0)
        self.backend.predict("", list(range(2)))
        self.assertEqual(self.log()[-1]["actual_batch"], 2)

    def test_oom_retries_unfinished_only_and_remembers_fallback(self):
        self.gpu.oom_at = 12
        ids = list(range(75))
        self.assertEqual(self.backend.predict("", ids), ids)
        records = self.log()
        failed = next(i for i, r in enumerate(records) if r["status"] == "oom")
        self.assertEqual(sum(r["status"] == "oom" for r in records), 1)
        self.assertTrue(records[failed]["fallback"])
        self.assertEqual(self.gpu.batches[failed][:8], self.gpu.batches[failed + 1])
        successful = [item for r, b in zip(records, self.gpu.batches) if r["status"] == "ok" for item in b]
        self.assertEqual(successful, ids)
        self.assertTrue(any(r["stable"] and r["actual_batch"] == 8 for r in records[failed + 1:]))

    def test_external_memory_pressure_reduces_next_request(self):
        self.backend.predict("", list(range(60)))
        self.gpu.empty_cache()
        self.gpu.external = 250
        self.backend.predict("", list(range(5)))
        self.assertLessEqual(self.log()[-1]["suggested_batch"], 7)

    def test_batch_one_oom_escapes_and_fixed_batch_needs_no_gpu_counters(self):
        self.gpu.oom_at = 1
        with self.assertRaises(self.gpu.OutOfMemoryError):
            self.backend.predict("", [1])
        self.assertFalse(self.log()[-1]["fallback"])
        self.backend._memory_target = None
        self.backend.batch_size = 3
        self.backend._torch = None
        self.backend._predict_batch = lambda rule, chunk: list(chunk)
        self.assertEqual(self.backend.predict("", list(range(7))), list(range(7)))


if __name__ == "__main__":
    unittest.main()
