import csv
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

import memory_residual as r
import test_memory_loop as fixture


class ResidualTest(unittest.TestCase):
    cohort = fixture.MemoryLoopTest.cohort

    def test_exact_recalibration_and_ce(self):
        logits = np.array([[3., -2., 0., 1., 7.], [1., 1., 2., -2., 0.], [0., 1., 1., 0., 0.]])
        truth = np.array([0, 1, 3])
        areas = np.array([[True, True, False], [True, False, False], [True, True, False]])
        moves = r.propose(logits, areas, truth, {2, 1})
        p = r.probability(logits)
        d = np.clip(np.log((np.array([1., 0., 0., 1., 0.]) + 1.) / (p[[0, 2]].sum(0) + 1.)), -1.5, 1.5)
        np.testing.assert_allclose(moves[0]["offset"], .75 * (d - d.mean()))
        amended = r.apply(logits, areas, moves[0])
        np.testing.assert_array_equal(amended[1], logits[1])
        self.assertAlmostEqual(moves[0]["reference_feedback_ce_gain"],
                               (r.loss(logits, truth) - r.loss(amended, truth)).sum())
        self.assertEqual(moves[1]["reference_feedback_ce_gain"], 0.)
        np.testing.assert_array_equal(r.apply(logits, areas, moves[1]), logits)

    def test_disjoint_sealed_runs_and_equal_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.root = Path(tmp)
            args = SimpleNamespace(pool=self.cohort("pool", 8, "train"), feedback=self.cohort("feedback", 6, "train"),
                                   gate=self.cohort("gate", 6), seeds=[11, 22, 33], out=self.root / "fit")
            frozen = r.fit(args)
            records = [json.loads(line) for line in (args.out / "rounds.jsonl").read_bytes().splitlines()]
            self.assertEqual(len(records), 3 * len(r.ADAPTIVE) * 8)
            pool, fb = r.m.load_data(args.pool), r.m.load_data(args.feedback)
            for seed in args.seeds:
                bank, _ = r.m.make_plan(pool, seed, 4, 8, 16)
                ids = frozen["states"][str(seed)]["bank_ids"]
                self.assertEqual(ids, pool.ids[bank].tolist())
                logits, regions = r.initial_view(fb, pool, bank)
                np.testing.assert_array_equal(regions.sum(1), np.full(len(fb.ids), 4))
                np.testing.assert_array_equal(logits.argmax(1), r.m.classify(fb.features @ pool.features.T,
                                                                              pool.labels, bank))
                for arm in r.ADAPTIVE:
                    seen = []
                    previous = []
                    for step in (q for q in records if q["seed"] == seed and q["arm"] == arm):
                        self.assertEqual(len(step["proposals"]), 3)
                        self.assertEqual(previous, step["parent_actions"])
                        seen += [q["action"]["region"] for q in step["proposals"] if q["action"] is not None]
                        expected = previous.copy()
                        if step["accepted"]:
                            expected.append(r.compact(step["proposals"][step["winning_proposal"]]["action"]))
                        self.assertEqual(expected, step["next_actions"])
                        previous = step["next_actions"]
                    self.assertEqual(sorted(seen), list(range(21)))
            target = self.cohort("eval", 6)
            ev = SimpleNamespace(pool=args.pool, eval=target, fit=args.out, out=self.root / "eval")
            results = r.evaluate(ev)
            self.assertEqual(results["cohorts"]["overall"]["n"], 30)
            with (ev.out / "predictions.csv").open(encoding="utf-8") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 90)
            ev.eval = args.feedback
            with self.assertRaisesRegex(ValueError, "Overlapping"):
                r.evaluate(ev)
            ev.eval = target
            (args.out / "frozen.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                r.evaluate(ev)


if __name__ == "__main__":
    unittest.main()
