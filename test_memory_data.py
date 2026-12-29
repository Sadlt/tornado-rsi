import tempfile
import unittest
from pathlib import Path

from PIL import Image

from memory_data import build_plan, serialize, validate_roles, write_assets
from prepare_private import identifier


def fixture():
    rows = []
    for split, groups in (("train", 11), ("val", 3), ("test", 3)):
        for event in range(groups):
            for tile in range(15):
                source = f"{split}-{event}-{tile}"
                targets = [dict(cls=c, shape_index=i, bbox=[1, 1, 5, 5])
                           for i, c in enumerate((0, 2, 3, 4, 5))]
                rows.append(dict(source_id=source, source_image=f"{source}.png",
                                 site_group=f"{split}-{event}", split=split, width=6,
                                 height=6, targets=targets))
    return rows


class MemoryCohortTest(unittest.TestCase):
    def test_holdout_and_reproducible_roles(self):
        gt = fixture()
        by_role, _, gate = build_plan(gt, {})
        validate_roles(by_role)
        reordered, _, gate_again = build_plan(list(reversed(gt)), {})
        self.assertEqual(gate, gate_again)
        for role, cases in by_role.items():
            self.assertEqual(serialize(role, cases), serialize(role, reordered[role]))
            self.assertTrue(all(c["historical_split"] == "train" for c in cases) if
                            role != "eval" else all(c["historical_split"] != "train" for c in cases))
        self.assertEqual(len(by_role["eval"]), 2*3*15*5)
        self.assertEqual({c["event"] for c in by_role["gate"]}, set(gate))
        tampered = {**by_role, "eval": by_role["eval"] + [by_role["gate"][0]]}
        with self.assertRaisesRegex(ValueError, "Overlap"):
            validate_roles(tampered)

    def test_rejects_conflicting_old_truth_and_duplicate_target(self):
        gt = fixture()
        uid = identifier("building", gt[0]["source_id"], 0)
        with self.assertRaisesRegex(ValueError, "Prior label or source"):
            build_plan(gt, {uid: ("wrong", "wrong", "EF1", "test", None)})
        gt[0]["targets"].append(gt[0]["targets"][0])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            build_plan(gt, {})

    def test_reused_and_new_crop_align(self):
        cases, _, _ = build_plan(fixture(), {})
        row = cases["eval"][0]["row"]
        subset = [c for c in cases["eval"] if c["row"] is row]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new("RGB", (6, 6), "red").save(root / row["source_image"])
            original = root / "a"
            repeat = root / "b"
            checksum = write_assets("eval", subset, root, {}, original, 1)
            old = subset[0]
            prior = {old["id"]: (old["tile"], old["event"], old["label"], row["split"],
                                 original / f"images/eval/{old['id']}.png")}
            self.assertEqual(write_assets("eval", subset, root, prior, repeat, 2), checksum)


if __name__ == "__main__":
    unittest.main()
