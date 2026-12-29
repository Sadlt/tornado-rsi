"""Validate case-library searches and held-out evaluation without an accelerator."""

import csv
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

import memory_loop as m


class MemoryLoopTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def cohort(self, role, per_class, group=None):
        rows, vectors = [], []
        rng = np.random.default_rng({"pool": 11, "feedback": 12, "gate": 13, "eval": 14}[role])
        for k, label in enumerate(m.LABELS):
            for j in range(per_class):
                rows.append({"id": f"{role}-{k}-{j}", "tile": f"{role}-tile-{j//2}",
                             "event": f"{group or role}-event-{j%2}", "label": label,
                             "historical_split": "val", "prior_trial_sample": j == 0})
                v = rng.normal(0, 1, 9)
                v[k] += 1.35
                vectors.append(v)
        manifest = self.root / (role + ".jsonl")
        manifest.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")
        npz = self.root / (role + ".npz")
        np.savez(npz, ids=np.array([r["id"] for r in rows][::-1]),
                 features=np.array(vectors[::-1]), manifest_sha256=m.digest(manifest),
                 encoder_id="synthetic", preprocess_id="test")
        return manifest, npz

    def test_marginal_scores_match_reclassification_including_ties(self):
        sims = np.array([[1., 1., 1., 0.], [.2, .4, .4, .6], [.4, .6, .6, .2]])
        labels, bank = np.array([0, 1, 1, 0]), np.array([0, 1])
        truth = np.array([0, 0, 1])
        for value, slot, incoming in m.swaps(sims, labels, bank, [2, 3], [0, 1], truth):
            altered = bank.copy()
            altered[slot] = incoming
            p = m.classify(sims, labels, altered)
            self.assertEqual(value, m.macro(m.matrix(truth, p)))

    def test_frozen_states_must_match_the_recorded_search(self):
        params = SimpleNamespace(pool=self.cohort("pool", 9), feedback=self.cohort("feedback", 7),
                                 gate=self.cohort("gate", 5), slots=2, candidates=3,
                                 rounds=4, seeds=[11], margin=.01, out=self.root/"fit")
        frozen = m.fit(params)
        source, target = m.load_data(params.pool), m.load_data(self.cohort("eval", 6))
        for arm, index in (("initial", 0), ("random", 0), ("frozen", 1), ("dynamic", -1)):
            with self.subTest(arm=arm):
                altered = deepcopy(frozen)
                # Legal IDs and correct grade allocation, but different tie-breaking slots.
                bank = altered["states"]["11"][arm][index]
                bank[0], bank[1] = bank[1], bank[0]
                m.save_json(params.out/"frozen.json", altered)
                with self.assertRaisesRegex(ValueError, "Frozen states"):
                    m.check_freeze(params.out, source, target)
        altered = dict(frozen, min_gate_gain=1.0)
        m.save_json(params.out/"frozen.json", altered)
        with self.assertRaisesRegex(ValueError, "gate winner or margin"):
            m.check_freeze(params.out, source, target)

    def test_inconsistent_journal_rejected_even_with_updated_checksum(self):
        params = SimpleNamespace(pool=self.cohort("pool", 4), feedback=self.cohort("feedback", 7),
                                 gate=self.cohort("gate", 5), slots=2, candidates=1,
                                 rounds=4, seeds=[11], margin=.01, out=self.root/"fit")
        frozen = m.fit(params)
        source, target = m.load_data(params.pool), m.load_data(self.cohort("eval", 6))
        log = params.out/"rounds.jsonl"
        rows = [json.loads(line) for line in log.read_bytes().splitlines()]
        self.assertTrue(all(p["slot"] is None for p in rows[-1]["proposals"]))
        m.check_freeze(params.out, source, target)
        edits = {
            "truncated": lambda r: r.pop(),
            "extra": lambda r: r.append(r[-1]),
            "misordered": lambda r: r.reverse(),
            "invalid slot": lambda r: r[0]["proposals"][0].update(slot=-1),
            "no-op swap": lambda r: r[-1]["proposals"][0].update(slot=0),
            "parent": lambda r: r[0]["parent_ids"].reverse(),
            "child": lambda r: r[0]["next_ids"].reverse(),
            "feedback": lambda r: r[0]["reference_ids"].reverse(),
            "decision": lambda r: r[0].update(accepted=not r[0]["accepted"]),
            "winner": lambda r: r[0].update(winning_proposal=99),
            "gain": lambda r: r[0]["proposals"][0].update(gate_gain=1.5),
        }
        for label, edit in edits.items():
            with self.subTest(label=label):
                altered = deepcopy(rows)
                edit(altered)
                log.write_text("".join(json.dumps(row) + "\n" for row in altered), encoding="utf8")
                m.save_json(params.out/"frozen.json", dict(frozen, rounds_sha256=m.digest(log)))
                with self.assertRaises(ValueError):
                    m.check_freeze(params.out, source, target)

    def test_holdout_roles_and_all_arm_budgets(self):
        source = self.cohort("pool", 9, "train")
        params = SimpleNamespace(pool=source, feedback=self.cohort("feedback", 7, "train"),
                                 gate=self.cohort("gate", 5), slots=2, candidates=3,
                                 rounds=4, seeds=[11, 22], margin=.01, out=self.root/"fit")
        frozen = m.fit(params)
        records = [json.loads(l) for l in (params.out/"rounds.jsonl").read_bytes().splitlines()]
        for seed in params.seeds:
            states = frozen["states"][str(seed)]
            inherited = list(zip(states["dynamic"], states["dynamic"][1:]))
            self.assertGreaterEqual(sum(parent != child for parent, child in inherited), 2)
            for arm in m.ARMS[1:]:
                self.assertEqual(states[arm][0], states["initial"][0])
                self.assertEqual(len(states[arm]), 5)
            for r in range(4):
                same = [t for t in records if t["seed"] == seed and t["round"] == r + 1]
                self.assertEqual(len(same), 3)
                self.assertEqual(same[0]["candidate_panel"], same[1]["candidate_panel"])
                self.assertEqual(same[1]["candidate_panel"], same[2]["candidate_panel"])
                for t in same:
                    self.assertEqual(t["parent_ids"], states[t["arm"]][r])
                    self.assertEqual(t["next_ids"], states[t["arm"]][r + 1])
                    self.assertEqual(t["reference_ids"], states["initial"][0] if t["arm"] == "frozen" else t["parent_ids"])
                    self.assertEqual(len(t["proposals"]), 5)
                    self.assertEqual(len(set(t["next_ids"])), 10)
                    self.assertEqual(t["accepted"], t["parent_ids"] != t["next_ids"])
                    for group, proposal in zip(t["candidate_panel"], t["proposals"]):
                        self.assertEqual(2 * len(group), proposal["n_feedback_actions"])
            panels = [t["candidate_panel"] for t in records if t["seed"] == seed and t["arm"] == "dynamic"]
            for cls in range(len(m.LABELS)):
                sizes = [len(panel[cls]) for panel in panels]
                offered = [case for panel in panels for case in panel[cls]]
                self.assertLessEqual(max(sizes)-min(sizes), 1)
                self.assertEqual(len(offered), len(set(offered)))
        external = self.cohort("eval", 6)
        eval_args = SimpleNamespace(pool=source, fit=params.out, eval=external, out=self.root/"eval-results", resamples=17)
        result = m.evaluate(eval_args)
        self.assertEqual(result["cohorts"]["overall"]["n"], 30)
        self.assertEqual(result["cohorts"]["historical_val_new_buildings"]["n"], 25)
        with (eval_args.out/"predictions.csv").open(encoding="utf8") as f:
            self.assertEqual(len(list(csv.DictReader(f))), 60)
        eval_args.eval = params.gate
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            m.evaluate(eval_args)
        eval_args.eval = external
        (params.out/"rounds.jsonl").write_text("tampered", encoding="utf8")
        with self.assertRaisesRegex(ValueError, "Frozen evidence"):
            m.evaluate(eval_args)


if __name__ == "__main__":
    unittest.main()
