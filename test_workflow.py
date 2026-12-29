"""CPU-only regression for inheritance, blind controls, and held-out evaluation."""

import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

from evaluate import evaluate
from run_loop import INITIAL_RULE, LABELS, run


class ScriptedBackend:
    def __init__(self, model_id, batch_size, seed, image_size=448, load_in_4bit=False):
        pass

    def predict(self, rule, images):
        if rule == "fixture-correct":
            return [LABELS[int(p.stem)] for p in images]
        return ["invalid"] * len(images)

    def propose(self, rule, cases, seed):
        return "fixture-correct" if cases else "fixture-unchanged-performance"


class WorkflowTest(unittest.TestCase):
    def test_paired_runs_and_heldout_scores(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for split, event in [("diagnosis", "A"), ("selection", "B"), ("test", "C")]:
                (root / split).mkdir()
                rows = []
                for i, label in enumerate(LABELS):
                    image = f"{split}/{i}.png"
                    (root / image).touch()  # This fixture backend never decodes image bytes.
                    rows.append({"id": f"{split}-{i}", "image": image, "label": label,
                                 "tile": f"{event}-{i}", "event": f"{event}-tornado"})
                contents = "\n".join(json.dumps(r) for r in rows)
                (root / f"{split}.jsonl").write_text(contents, encoding="utf-8")
            # Held-out records are unavailable until all rules are frozen.
            test_manifest = root / "test.jsonl"
            test_manifest.rename(root / "sealed")
            runs = {}
            for mode in ("feedback", "blind"):
                out = root / mode
                args = Namespace(data=root, out=out, mode=mode, seed=11, rounds=2,
                                 candidates=2, diag_size=5, batch_size=1, model="fixture",
                                 image_size=672, load_in_4bit=False)
                run(args, ScriptedBackend)
                runs[mode] = out
            def read(directory, name):
                return json.loads((directory / name).read_text(encoding="utf-8"))
            feedback, blind = runs["feedback"], runs["blind"]
            self.assertTrue(read(feedback, "round_01/round.json")["accepted"])
            self.assertFalse(read(feedback, "round_02/round.json")["accepted"])
            self.assertEqual((feedback / "final_rule.txt").read_text(encoding="utf-8").strip(), "fixture-correct")
            self.assertEqual((blind / "final_rule.txt").read_text(encoding="utf-8").strip(), INITIAL_RULE)
            for n in ("round_01", "round_02"):
                full, control = [read(d, n + "/round.json") for d in (feedback, blind)]
                self.assertEqual(full["diagnosis_ids"], control["diagnosis_ids"])
                self.assertEqual(control["feedback"], [])
                self.assertEqual([r["proposal_seed"] for r in full["candidates"]],
                                 [r["proposal_seed"] for r in control["candidates"]])
            (root / "sealed").rename(test_manifest)
            out = root / "evaluation"
            with patch("model_backend.QwenBackend", ScriptedBackend):
                evaluate(root, [feedback, blind], out, 1)
            scores = read(out, "results.json")
            self.assertEqual(scores["metrics"]["initial"]["macro_f1"], 0)
            self.assertEqual(scores["metrics"]["feedback-11"]["macro_f1"], 1)
            self.assertEqual(scores["paired_comparisons"]["feedback-11 minus blind-11"]
                             ["delta_macro_f1"], 1)


if __name__ == "__main__":
    unittest.main()
