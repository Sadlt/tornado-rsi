"""Optimize observation guidance on private post-tornado building crops."""

import argparse
import hashlib
import json
import os
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic

from model_backend import EXPERT_RUBRIC, IMAGE_SIZES, LABELS as CODE_LABELS, MODEL_ID

PROFILE = "private-tornado-five-class-v1"
LABELS = tuple(CODE_LABELS.values())
INVALID = "invalid"
MIN_GAIN = 0.01
INITIAL_RULE = "观察目标建筑的屋面和主体轮廓，根据实际可见的结构损伤作判断。"


def score(y_true, y_pred):
    """Five-class macro F1, assigning invalid outputs to a separate prediction column."""
    if len(y_true) != len(y_pred) or not len(y_true):
        raise ValueError("Expected equally sized, non-empty lists of true and predicted labels")
    confusion = {label: dict.fromkeys((*LABELS, INVALID), 0) for label in LABELS}
    for actual, prediction in zip(y_true, y_pred):
        if actual not in LABELS:
            raise ValueError(f"Unknown ground truth: {actual!r}")
        confusion[actual][prediction if prediction in LABELS else INVALID] += 1
    recall = {}
    f1 = {}
    for label in LABELS:
        true_positive = confusion[label][label]
        support = sum(confusion[label].values())
        predicted_count = sum(row[label] for row in confusion.values())
        recall[label] = true_positive / support if support else 0.0
        denominator = support + predicted_count
        f1[label] = 2 * true_positive / denominator if denominator else 0.0
    return {
        "n": len(y_true),
        "macro_f1": sum(f1.values()) / len(LABELS),
        "per_class_f1": f1,
        "per_class_recall": recall,
        "confusion": confusion,
    }


def read_manifest(data, name):
    contents = (data / name).read_bytes()
    rows = []
    ids = set()
    image_paths = set()
    for line_no, line in enumerate(contents.decode("utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        required = {"id", "image", "label", "tile", "event"}
        if (not isinstance(row, dict) or not required.issubset(row)
                or any(not isinstance(row[k], str) or not row[k].strip() for k in required)
                or row["label"] not in LABELS):
            raise ValueError(f"{name}:{line_no}: expected id, image, tile, event and a five-class private label")
        if row["id"] in ids:
            raise ValueError(f"{name}:{line_no}: duplicate id {row['id']!r}")
        image = Path(row["image"])
        if image.is_absolute() or ".." in image.parts:
            raise ValueError(f"{name}:{line_no}: expected an image path relative to the data directory")
        if not (data / image).is_file():
            raise FileNotFoundError(data / image)
        resolved = (data / image).resolve()
        if not resolved.is_relative_to(data.resolve()) or resolved in image_paths:
            raise ValueError(f"{name}:{line_no}: image escapes the dataset or duplicates another sample")
        image_paths.add(resolved)
        ids.add(row["id"])
        rows.append(row)
    if not rows:
        raise ValueError(f"Empty split: {name}")
    return rows, hashlib.sha256(contents).hexdigest()


def diagnosis_window(rows, size, seed, round_no):
    """Sample balanced windows without replacement within a round, using a private RNG."""
    rng = random.Random(f"{seed}/window/{round_no}")
    pools = {label: [] for label in LABELS}
    for row in rows:
        pools[row["label"]].append(row)
    for pool in pools.values():
        rng.shuffle(pool)
    label_order = list(LABELS)
    rng.shuffle(label_order)
    window = []
    target = min(size, len(rows))
    while len(window) < target:
        for label in label_order:
            if pools[label]:
                window.append(pools[label].pop())
                if len(window) == target:
                    break
    return window


def feedback_examples(rows, predictions):
    """Cover the most frequent confusion pairs before reusing any one pair."""
    groups = defaultdict(list)
    for row, prediction in zip(rows, predictions):
        if row["label"] != prediction:
            groups[(row["label"], prediction)].append((row, prediction))
    ranked = sorted(groups.values(), key=len, reverse=True)
    examples = []
    for i in range(4):
        for group in ranked:
            if i < len(group):
                examples.append(group[i])
                if len(examples) == 4:
                    return examples
    return examples


def write_text(path, content):
    """Publish each artifact atomically inside this run's exclusively created directory."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, path)


def write_json(path, payload):
    write_text(path, json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def evaluate(backend, data, rule, rows, target):
    predictions = list(backend.predict(rule, [data / row["image"] for row in rows]))
    if len(predictions) != len(rows):
        raise ValueError(f"Got {len(predictions)} predictions for {len(rows)} images")
    predictions = [value if value in LABELS else INVALID for value in predictions]
    records = [
        {**{key: row[key] for key in ("id", "image", "tile", "event", "label")}, "pred": pred}
        for row, pred in zip(rows, predictions)
    ]
    write_text(target, "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records))
    return score([row["label"] for row in rows], predictions), predictions


def run_round(args, backend, data, diagnosis, selection, state, round_no):
    started = monotonic()
    path = args.out / f"round_{round_no:02d}"
    path.mkdir()
    parent_rule, parent_score, parent_source = state
    write_text(path / "parent_rule.txt", parent_rule + "\n")
    window = diagnosis_window(diagnosis, args.diag_size, args.seed, round_no)
    diag_score, predictions = evaluate(
        backend, data, parent_rule, window, path / "diagnosis_predictions.jsonl"
    )
    examples = feedback_examples(window, predictions) if args.mode == "feedback" else []
    log_cases = [
        {"id": row["id"], "image": row["image"], "true": row["label"], "pred": pred}
        for row, pred in examples
    ]
    write_json(path / "feedback.json", log_cases)
    cases = [{key: entry[key] for key in ("true", "pred")} | {"image": data / entry["image"]}
             for entry in log_cases]
    candidates = []
    for number in range(1, args.candidates + 1):
        candidate = f"candidate_{number:02d}"
        candidate_started = monotonic()
        child_seed = random.Random(f"{args.seed}/proposal/{round_no}/{number}").randrange(2**32)
        rule = backend.propose(parent_rule, cases, child_seed)
        if not isinstance(rule, str) or not rule.strip():
            raise ValueError(f"Empty candidate rule at round {round_no}, candidate {number}")
        rule = rule.strip()
        write_text(path / f"{candidate}_rule.txt", rule + "\n")
        metrics, _ = evaluate(
            backend, data, rule, selection, path / f"{candidate}_selection_predictions.jsonl"
        )
        record = {
            "source": f"{path.name}/{candidate}",
            "image_size": args.image_size,
            "proposal_seed": child_seed,
            "editor_response": getattr(backend, "last_proposal", None),
            "rule": rule,
            "selection": metrics,
            "gain": metrics["macro_f1"] - parent_score["macro_f1"],
            "elapsed_seconds": monotonic() - candidate_started,
        }
        write_json(path / f"{candidate}_score.json", record)
        candidates.append(record)
    best = max(candidates, key=lambda entry: entry["gain"])
    accepted = best["gain"] >= MIN_GAIN - 1e-12
    for record in candidates:
        if record is best and accepted:
            record["decision"] = "accepted"
        elif record["gain"] < MIN_GAIN - 1e-12:
            record["decision"] = "rejected_below_min_gain"
        else:
            record["decision"] = "rejected_higher_ranked_candidate"
    next_state = (best["rule"], best["selection"], best["source"]) if accepted else state
    report = {
        "round": round_no,
        "image_size": args.image_size,
        "scoring_budget": {"diagnosis_images": len(window), "candidate_selection_images": len(selection) * len(candidates)},
        "editor_images_per_candidate": len(cases),
        "parent_source": parent_source,
        "parent_rule": parent_rule,
        "parent_selection": parent_score,
        "diagnosis": diag_score,
        "diagnosis_ids": [row["id"] for row in window],
        "feedback": log_cases,
        "candidates": candidates,
        "accepted": accepted,
        "next_source": next_state[2],
        "next_rule": next_state[0],
        "elapsed_seconds": monotonic() - started,
    }
    write_json(path / "round.json", report)
    return next_state, report


def run(args, backend_factory):
    if min(args.rounds, args.candidates, args.diag_size, args.batch_size) < 1:
        raise ValueError("rounds, candidates, diag-size and batch-size must be positive")
    data = args.data.resolve()
    if args.image_size not in IMAGE_SIZES:
        raise ValueError(f"image_size must be one of {IMAGE_SIZES}")
    diagnosis, diag_hash = read_manifest(data, "diagnosis.jsonl")
    selection, selection_hash = read_manifest(data, "selection.jsonl")
    for field in ("id", "image", "tile", "event"):
        if {row[field] for row in diagnosis}.intersection(row[field] for row in selection):
            raise ValueError(f"Diagnosis and selection splits overlap by {field!r}")
    if {(data / row["image"]).resolve() for row in diagnosis}.intersection(
            (data / row["image"]).resolve() for row in selection):
        raise ValueError("Diagnosis and selection share an image file")
    args.out.mkdir(parents=True, exist_ok=False)
    started = monotonic()
    config = {
        "profile": PROFILE, "image_size": args.image_size,
        "load_in_4bit": args.load_in_4bit, "precision": "nf4" if args.load_in_4bit else "native",
        "expert_rubric_sha256": hashlib.sha256(EXPERT_RUBRIC.encode()).hexdigest(),
        "mode": args.mode, "seed": args.seed, "model": args.model, "rounds": args.rounds,
        "candidates": args.candidates, "diag_size": args.diag_size, "batch_size": args.batch_size,
        "data": str(data), "started_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_sha256": {"diagnosis.jsonl": diag_hash, "selection.jsonl": selection_hash},
        "labels": LABELS, "min_gain": MIN_GAIN, "initial_rule": INITIAL_RULE,
        "diagnosis_events": sorted({row["event"] for row in diagnosis}),
        "selection_events": sorted({row["event"] for row in selection}),
        "diagnosis_count": len(diagnosis), "selection_count": len(selection),
    }
    write_json(args.out / "config.json", config)
    write_text(args.out / "initial_rule.txt", INITIAL_RULE + "\n")
    try:
        backend = backend_factory(args.model, args.batch_size, args.seed, image_size=args.image_size,
                                  load_in_4bit=args.load_in_4bit)
        config["compute_dtype"] = getattr(backend, "compute_dtype", None)
        config["model_revision"] = getattr(backend, "revision", None)
        write_json(args.out / "config.json", config)
        initial, _ = evaluate(
            backend, data, INITIAL_RULE, selection, args.out / "initial_selection_predictions.jsonl"
        )
        write_json(args.out / "initial_score.json", initial)
        state = (INITIAL_RULE, initial, "initial")
        history = []
        for round_no in range(1, args.rounds + 1):
            state, report = run_round(args, backend, data, diagnosis, selection, state, round_no)
            history.append({
                "round": round_no, "accepted": report["accepted"], "next_source": state[2],
                "selection_macro_f1": state[1]["macro_f1"],
                "report": f"round_{round_no:02d}/round.json",
            })
            print(f"Round {round_no}: {state[2]}, selection macro-F1 {state[1]['macro_f1']:.4f}",
                  flush=True)
        write_text(args.out / "final_rule.txt", state[0] + "\n")
        write_json(args.out / "summary.json", {
            "profile": PROFILE, "image_size": args.image_size, "load_in_4bit": args.load_in_4bit,
            "initial_selection": initial, "history": history, "final_source": state[2],
            "final_selection": state[1], "elapsed_seconds": monotonic() - started,
        })
    except (Exception, KeyboardInterrupt) as error:
        write_json(args.out / "interrupted.json", {
            "error_type": type(error).__name__, "error": str(error),
            "elapsed_seconds": monotonic() - started,
        })
        raise


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="New run directory")
    parser.add_argument("--mode", required=True, choices=("feedback", "blind"))
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--candidates", type=int, default=2)
    parser.add_argument("--diag-size", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--image-size", type=int, choices=IMAGE_SIZES, default=448)
    parser.add_argument("--load-in-4bit", action="store_true", help="Use NF4 for a separately reported pilot.")
    return parser


def main():
    args = build_parser().parse_args()
    from model_backend import QwenBackend

    run(args, QwenBackend)


if __name__ == "__main__":
    main()
