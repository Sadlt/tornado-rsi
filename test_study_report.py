"""Audit six synthetic runs and their held-out predictions with the production readers."""

import json
import os
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from evaluate import evaluate
from resolution_pilot import attach_memory_trace
from run_loop import LABELS, run, write_json
from study_report import build_report
from test_workflow import ScriptedBackend


class StudyReportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        for split in ("diagnosis", "selection", "test"):
            (cls.root / split).mkdir()
            rows = []
            for index, label in enumerate(LABELS):
                path = Path(split) / f"{index}.png"
                (cls.root / path).touch()
                rows.append({"id": f"{split}-{index}", "label": label, "image": path.as_posix(),
                             "tile": f"{split}-{index}", "event": f"{split}-{index % 2}"})
            (cls.root / f"{split}.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
        cls.runs = []
        with redirect_stdout(StringIO()):
            for seed in (11, 22, 33):
                for mode in ("feedback", "blind"):
                    dest = cls.root / f"{mode}-{seed}"
                    args = Namespace(data=cls.root, out=dest, mode=mode, seed=seed, rounds=2,
                                     candidates=2, diag_size=5, batch_size=1, model="fixture",
                                     image_size=448, load_in_4bit=False)
                    run(args, ScriptedBackend)
                    cls.runs.append(dest)
        cls.evaluation = cls.root / "evaluation"
        with patch("model_backend.QwenBackend", ScriptedBackend):
            evaluate(cls.root, cls.runs, cls.evaluation, 1)

    def test_six_runs_and_paired_corrections(self):
        report = build_report(self.evaluation, self.runs[::-1])
        self.assertEqual(report["across_seeds"]["n_pairs"], 3)
        self.assertEqual(report["across_seeds"]["mean_paired_delta_macro_f1"], 1)
        self.assertEqual(report["held_out"]["initial"]["invalid"], 5)
        self.assertEqual(report["search"]["blind-11"]["rounds_with_changed_rule"], 0)
        self.assertEqual(report["search"]["feedback-11"]["rounds_with_changed_rule"], 1)
        paired = report["paired_by_seed"][11]["feedback-11 minus initial"]
        self.assertEqual(paired["changes"]["wrong_to_correct"], 5)
        self.assertEqual(len(paired["review_examples"]["wrong_to_correct"]), 5)
        self.assertEqual(report["held_out"]["initial"]["by_event"]["test-0"]["classes"]["EF0"]["recall"], None)

    def test_rejects_missing_rows_and_inconsistent_parentage(self):
        with self.assertRaisesRegex(ValueError, "exactly"):
            build_report(self.evaluation, self.runs[:-1])
        path = self.runs[0] / "round_02" / "round.json"
        raw = path.read_bytes()
        self.addCleanup(path.write_bytes, raw)
        record = json.loads(raw)
        record["parent_source"] = "initial"
        write_json(path, record)
        with self.assertRaisesRegex(ValueError, "lineage"):
            build_report(self.evaluation, self.runs)

    def test_optional_adaptive_memory_attachment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            trace = root / "driver-trace.jsonl"
            self.assertEqual(attach_memory_trace(trace, 0, 448, root, 7)["status"], "missing")
            rows = [{"pid": os.getpid(), "image_size": 672, "status": "ok", "actual_batch": 1},
                    {"pid": os.getpid(), "image_size": 448, "status": "ok", "actual_batch": 4},
                    {"pid": os.getpid(), "image_size": 448, "status": "oom", "actual_batch": 6},
                    {"pid": os.getpid(), "image_size": 448, "status": "ok", "actual_batch": 3},
                    {"pid": os.getpid() + 1, "image_size": 448, "status": "ok", "actual_batch": 8}]
            trace.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            attachment = attach_memory_trace(trace, 0, 448, root, 7)
            self.assertEqual(attachment["status"], "complete")
            self.assertEqual(attachment["batch_size_counts"], {3: 1, 4: 1})
            self.assertEqual(attachment["oom_retries"], 1)


if __name__ == "__main__":
    unittest.main()
