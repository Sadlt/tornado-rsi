"""Compare one proposed rule with its inherited parent on the selection split."""

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

from run_loop import INVALID, LABELS, read_manifest, score


STATUSES = ("corrected", "regressed", "changed_between_wrong_labels",
            "unchanged_correct", "unchanged_wrong")


def predictions(path, manifest):
    results = {}
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            key = row["id"]
            if key in results or key not in manifest:
                raise ValueError(f"Unexpected or duplicate ID in {path.name}")
            if any(row[field] != manifest[key][field] for field in ("image", "tile", "event", "label")):
                raise ValueError(f"Selection metadata mismatch in {path.name} for {key}")
            if row["pred"] not in (*LABELS, INVALID):
                raise ValueError(f"Unknown prediction in {path.name} for {key}")
            results[key] = row["pred"]
    if results.keys() != manifest.keys():
        raise ValueError(f"Incomplete selection predictions in {path.name}")
    return results


def find_comparison(run, round_number, candidate_number):
    parent_source = "initial"
    parent_predictions = run / "initial_selection_predictions.jsonl"
    for number in range(1, round_number + 1):
        directory = run / f"round_{number:02d}"
        record = json.loads((directory / "round.json").read_text(encoding="utf-8"))
        if record["round"] != number or record["parent_source"] != parent_source:
            raise ValueError(f"Inconsistent parent in {directory.name}")
        if number == round_number:
            stem = f"candidate_{candidate_number:02d}"
            source = f"{directory.name}/{stem}"
            matches = [c for c in record["candidates"] if c["source"] == source]
            if len(matches) != 1:
                raise ValueError(f"Expected exactly one candidate {source}")
            return record, matches[0], parent_predictions, directory / f"{stem}_selection_predictions.jsonl"
        accepted = [c for c in record["candidates"] if c["decision"] == "accepted"]
        if len(accepted) != int(record["accepted"]):
            raise ValueError(f"Inconsistent acceptance log in {directory.name}")
        if accepted:
            parent_source = accepted[0]["source"]
            if not re.fullmatch(rf"{directory.name}/candidate_[0-9]+", parent_source):
                raise ValueError(f"Invalid accepted source in {directory.name}")
            parent_predictions = run / (parent_source + "_selection_predictions.jsonl")
        if record["next_source"] != parent_source:
            raise ValueError(f"Inconsistent inherited rule in {directory.name}")


def audit(run, data, round_number=1, candidate_number=1):
    if round_number < 1 or candidate_number < 1:
        raise ValueError("Round and candidate numbers start at one")
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    rows, digest = read_manifest(data, "selection.jsonl")
    if digest != config["manifest_sha256"]["selection.jsonl"]:
        raise ValueError("Selection manifest SHA-256 differs from the run configuration")
    if not all(re.fullmatch(r"[a-f0-9]{24}", row["id"]) for row in rows):
        raise ValueError("Expected the anonymous 24-character IDs from prepare_private.py")
    manifest = {r["id"]: r for r in rows}
    record, candidate, parent_path, candidate_path = find_comparison(run, round_number, candidate_number)
    before = predictions(parent_path, manifest)
    after = predictions(candidate_path, manifest)
    truth = [row["label"] for row in rows]
    for preds, logged in ((before, record["parent_selection"]), (after, candidate["selection"])):
        measured = score(truth, [preds[r["id"]] for r in rows])
        if measured["confusion"] != logged["confusion"] or not math.isclose(
                measured["macro_f1"], logged["macro_f1"], rel_tol=0, abs_tol=1e-12):
            raise ValueError("Recomputed counts or scores disagree with the round log")
    gain = candidate["selection"]["macro_f1"] - record["parent_selection"]["macro_f1"]
    if not math.isclose(gain, candidate["gain"], rel_tol=0, abs_tol=1e-12):
        raise ValueError("Recomputed candidate gain disagrees with the round log")

    counts = {label: dict.fromkeys(STATUSES, 0) for label in LABELS}
    transitions = Counter()
    examples = {}
    first_by_status = {}
    for key in sorted(manifest):
        true, old, new = manifest[key]["label"], before[key], after[key]
        if old == new:
            status = "unchanged_correct" if new == true else "unchanged_wrong"
        else:
            if new == true:
                status = "corrected"
            elif old == true:
                status = "regressed"
            else:
                status = "changed_between_wrong_labels"
            transition = (true, old, new)
            transitions[transition] += 1
            examples.setdefault(transition, key)
            first_by_status.setdefault(status, {"id": key, "true": true, "parent": old, "candidate": new})
        counts[true][status] += 1
    return {
        "split": "selection", "selection_sha256": digest, "n": len(rows),
        "mode": config["mode"], "seed": config["seed"], "round": round_number,
        "parent_source": record["parent_source"], "candidate_source": candidate["source"],
        "decision": candidate["decision"], "parent_macro_f1": record["parent_selection"]["macro_f1"],
        "candidate_macro_f1": candidate["selection"]["macro_f1"], "delta_macro_f1": gain,
        "totals": {status: sum(bucket[status] for bucket in counts.values()) for status in STATUSES},
        "by_true_label": counts,
        "example_policy": "Lowest anonymous selection ID in lexicographic order for each observed change.",
        "examples_by_status": first_by_status,
        "changed_transitions": [
            {"true": true, "parent": old, "candidate": new, "count": n,
             "first_id": examples[(true, old, new)]}
            for (true, old, new), n in sorted(transitions.items())
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/feedback-11"))
    parser.add_argument("--data", type=Path, default=Path("data_private"))
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("--candidate", type=int, default=1)
    parser.add_argument("--out", type=Path, help="Write a new JSON file; default is stdout")
    args = parser.parse_args()
    output = json.dumps(audit(args.run, args.data, args.round, args.candidate),
                        ensure_ascii=False, indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as stream:
            stream.write(output + "\n")
    else:
        print(output)
