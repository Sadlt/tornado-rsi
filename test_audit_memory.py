"""The public trace must be checkable without data files, NumPy or the encoder."""

import json
import unittest

from audit_memory import PUBLIC, audit


class PublicTraceTests(unittest.TestCase):
    def setUp(self):
        self.rows = list(map(json.loads, (PUBLIC / "swap_rounds.jsonl").read_bytes().splitlines()))
        self.summary = json.loads((PUBLIC / "summary.json").read_bytes())

    def test_recorded_experiment(self):
        self.assertEqual(audit(self.rows, self.summary), (14, 12, 2, 73))

    def test_missing_round_or_broken_chain(self):
        with self.assertRaisesRegex(ValueError, "ordered rounds"):
            audit(self.rows[:-1], self.summary)
        self.rows[1]["parent"] = self.rows[0]["parent"]
        with self.assertRaisesRegex(ValueError, "inherited state"):
            audit(self.rows, self.summary)

    def test_bad_nomination(self):
        p = self.rows[16]["proposals"][0]
        p["index"] = (p["index"] + 1) % 16
        with self.assertRaisesRegex(ValueError, "feedback ranking"):
            audit(self.rows, self.summary)

    def test_gate_score_or_decision_changed(self):
        p = self.rows[0]["proposals"][0]
        p["gate_gain"] += .01
        with self.assertRaisesRegex(ValueError, "gate gain"):
            audit(self.rows, self.summary)
        p["gate_gain"] -= .01
        self.rows[0]["accepted"] = False
        with self.assertRaisesRegex(ValueError, "gate decision"):
            audit(self.rows, self.summary)

    def test_heldout_prediction_change(self):
        cm = self.rows[0]["heldout_cm"]
        cm[0][0] -= 1
        cm[0][1] += 1
        with self.assertRaisesRegex(ValueError, "held-out score"):
            audit(self.rows, self.summary)


if __name__ == "__main__":
    unittest.main()
