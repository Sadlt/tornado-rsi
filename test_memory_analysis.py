import csv
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

import memory_analysis as a
import memory_loop as m
from test_memory_loop import MemoryLoopTest as _Cohorts


class AnalysisTest(unittest.TestCase):
    cohort = _Cohorts.cohort

    def test_private_ids_strata_and_paired_intervals(self):
        with tempfile.TemporaryDirectory() as folder:
            self.root = Path(folder)
            pool = self.cohort("pool", 7, "train")
            target = self.cohort("eval", 6)
            params = SimpleNamespace(pool=pool, feedback=self.cohort("feedback", 5, "train"),
                                     gate=self.cohort("gate", 4), candidates=2, slots=2,
                                     rounds=2, margin=.01, seeds=[11, 22], out=self.root/"fit")
            m.fit(params)
            eval_dir = self.root / "evaluation"
            m.evaluate(SimpleNamespace(fit=params.out, pool=pool, eval=target, out=eval_dir, resamples=0))
            args = SimpleNamespace(primary_fit=params.out, secondary_fit=params.out, primary_eval=eval_dir,
                                   secondary_eval=eval_dir, pool=pool, eval=target, draws=80,
                                   out=self.root/"public", private=self.root/"private")
            doc = a.summarize(args)
            public = (args.out / "summary.json").read_text(encoding="utf-8")
            self.assertNotIn("eval-0-0", public)
            self.assertNotIn("eval-event-", public)
            self.assertNotIn("eval-tile", public)
            self.assertIn("eval-event-", (args.private/"review-examples.json").read_text(encoding="utf-8"))
            for method in doc["methods"].values():
                self.assertEqual(method["cohorts"]["overall"]["n_unique"], 30)
                self.assertEqual(method["cohorts"]["val_new"]["n_unique"], 25)
                self.assertEqual(method["cohorts"]["val_new_tile"]["n_unique"], 20)
                self.assertEqual(len(method["cohorts"]["overall"]["events"]), 2)
                pair = method["cohorts"]["overall"]["contrasts"]["initial"]
                self.assertEqual(len(pair["paired_event_95pct"]), 2)
                self.assertEqual(set(pair["by_seed"]), {"11", "22"})
            with (args.out/"scores.csv").open(encoding="utf-8-sig") as f:
                self.assertEqual(sum(1 for line in csv.DictReader(f)), 2 * 4 * 4 * 2)

    def test_zero_support_and_full_library_tiebreak(self):
        class Mock: pass
        pool, target = Mock(), Mock()
        pool.features = np.array([[1., 0.], [1., 0.], [0., 1.]])
        pool.labels = np.array([0, 1, 2])
        target.features = np.array([[1., 0.], [0., 1.]])
        target.rows = [None, None]
        pred = a.full_bank_nearest(pool, target)
        np.testing.assert_array_equal(pred, [0, 2])
        cm = m.matrix(np.array([0, 2]), pred)
        stats = a.describe(cm, cm.sum(1)>0)
        self.assertEqual(stats["macro5"], .4)
        self.assertEqual(stats["macro_supported"], 1.)


# Keep unittest discovery focused on the tests defined in this module.
del _Cohorts
