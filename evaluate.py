"""Evaluate frozen five-grade building rules on held-out sources."""

import argparse
import csv
import hashlib
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from model_backend import EXPERT_RUBRIC
from run_loop import INITIAL_RULE, LABELS, score


def digest(content):
    return hashlib.sha256(content).hexdigest()


def load_rules(run_dirs):
    rules = {"initial": INITIAL_RULE}
    configs = {}
    model_ids = set()
    protocol = None
    for directory in run_dirs:
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        settings = {key: config[key] for key in (
            "manifest_sha256", "initial_rule", "rounds", "candidates",
            "diag_size", "min_gain", "batch_size", "image_size", "load_in_4bit",
            "profile", "precision", "compute_dtype", "expert_rubric_sha256", "model_revision",
        )}
        if settings["initial_rule"] != INITIAL_RULE or (protocol and protocol != settings):
            raise ValueError("Run configurations differ; paired comparisons need the same protocol.")
        if settings["expert_rubric_sha256"] != digest(EXPERT_RUBRIC.encode("utf-8")):
            raise ValueError("The expert rubric has changed since the rules were frozen.")
        protocol = settings
        name = f"{config['mode']}-{config['seed']}"
        if name in rules:
            raise ValueError(f"Duplicate run: {name}")
        model_ids.add(config["model"])
        rules[name] = (directory / "final_rule.txt").read_text(encoding="utf-8").strip()
        configs[name] = config
    if len(model_ids) != 1:
        raise ValueError("Use one recognition model for all paired comparisons.")
    return rules, configs, model_ids.pop()


def tile_matrices(rows, predictions):
    """Accumulate one confusion matrix per source tile (last column invalid)."""
    tiles, indices = np.unique([r["tile"] for r in rows], return_inverse=True)
    matrices = np.zeros((len(tiles), len(LABELS), len(LABELS) + 1), dtype=np.int64)
    lookup = {label: i for i, label in enumerate(LABELS)}
    truth = [lookup[r["label"]] for r in rows]
    predicted = [lookup.get(label, len(LABELS)) for label in predictions]
    np.add.at(matrices, (indices, truth, predicted), 1)
    return matrices


def macro_f1(matrices):
    diag = np.diagonal(matrices[..., :len(LABELS)], axis1=-2, axis2=-1)
    denom = matrices.sum(axis=-1) + matrices.sum(axis=-2)[..., :len(LABELS)]
    return np.divide(2 * diag, denom, out=np.zeros_like(diag, dtype=float),
                     where=denom > 0).mean(axis=-1)


def paired_interval(candidate, reference, resamples=1000):
    rng = np.random.default_rng(12345)
    n = len(candidate)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=resamples)
    first = macro_f1(np.einsum("bt,tij->bij", weights, candidate))
    second = macro_f1(np.einsum("bt,tij->bij", weights, reference))
    return np.quantile(first - second, [0.025, 0.975]).tolist()


def predict_chunk(model_id, batch_size, rules, paths, image_size, load_in_4bit, device=None):
    if device is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = device
    from model_backend import QwenBackend

    model = QwenBackend(model_id=model_id, batch_size=batch_size, seed=0,
                        image_size=image_size, load_in_4bit=load_in_4bit)
    return {rule: model.predict(rule, paths) for rule in rules}


def predict_rules(model_id, batch_size, rules, paths, devices, image_size, load_in_4bit):
    if not devices:
        return predict_chunk(model_id, batch_size, rules, paths, image_size, load_in_4bit)
    if len(set(devices)) != len(devices):
        raise ValueError("Each GPU should appear once in --devices.")
    # Partition images in source order, so every worker evaluates every frozen rule.
    n = min(len(paths), len(devices))
    with ProcessPoolExecutor(max_workers=n, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = []
        for i in range(n):
            chunk = paths[len(paths) * i // n : len(paths) * (i + 1) // n]
            jobs.append(pool.submit(predict_chunk, model_id, batch_size, rules, chunk,
                                    image_size, load_in_4bit, devices[i]))
        parts = [job.result() for job in jobs]
    return {rule: [label for part in parts for label in part[rule]] for rule in rules}


def evaluate(data, run_dirs, out, batch_size, devices=None):
    rules, configs, model_id = load_rules(run_dirs)
    raw = (data / "test.jsonl").read_bytes()
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    if not rows or any(row["label"] not in LABELS for row in rows):
        raise ValueError("Expected private five-grade building labels in test.jsonl.")
    first_config = next(iter(configs.values()))
    for field in ("id", "image"):
        if len({row[field] for row in rows}) != len(rows):
            raise ValueError(f"Duplicate test {field}.")
    for split in ("diagnosis.jsonl", "selection.jsonl"):
        dev = (data / split).read_bytes()
        if digest(dev) != first_config["manifest_sha256"][split]:
            raise ValueError(f"{split} differs from the frozen run configuration.")
        dev_rows = [json.loads(line) for line in dev.decode("utf-8-sig").splitlines() if line.strip()]
        for field in ("id", "tile", "event", "image"):
            if {r[field] for r in rows} & {r[field] for r in dev_rows}:
                raise ValueError(f"Test overlaps {split} by {field}.")
    paths = [data / row["image"] for row in rows]
    if any(not p.is_file() for p in paths):
        raise FileNotFoundError("One or more test images are missing.")

    out.mkdir(parents=True, exist_ok=False)
    freeze = {"test_sha256": digest(raw), "model": model_id, "configs": configs,
              "devices": devices, "batch_size": batch_size,
              "rule_sha256": {k: digest(v.encode("utf-8")) for k, v in rules.items()}}
    (out / "frozen.json").write_text(json.dumps(freeze, indent=2), encoding="utf-8")
    truth = [row["label"] for row in rows]
    event_indices = {}
    for index, row in enumerate(rows):
        event_indices.setdefault(row["event"], []).append(index)
    cache = predict_rules(model_id, batch_size, list(dict.fromkeys(rules.values())), paths, devices,
                          first_config["image_size"], first_config["load_in_4bit"])
    matrices = {}
    metrics = {}
    with (out / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["run", "id", "tile", "truth", "prediction"])
        for name, rule in rules.items():
            pred = cache[rule]
            if len(pred) != len(rows):
                raise ValueError(f"{name}: wrong prediction count")
            writer.writerows((name, row["id"], row["tile"], row["label"], p)
                             for row, p in zip(rows, pred))
            metrics[name] = score(truth, pred)
            metrics[name]["by_event"] = {
                event: score([truth[i] for i in indices], [pred[i] for i in indices])
                for event, indices in event_indices.items()
            }
            matrices[name] = tile_matrices(rows, pred)

    comparisons = {}
    for name in configs:
        refs = ["initial"]
        blind = f"blind-{configs[name]['seed']}"
        if configs[name]["mode"] == "feedback" and blind in configs:
            refs.append(blind)
        for ref in refs:
            comparisons[f"{name} minus {ref}"] = {
                "delta_macro_f1": metrics[name]["macro_f1"] - metrics[ref]["macro_f1"],
                "tile_bootstrap_95pct": paired_interval(matrices[name], matrices[ref]),
            }
    report = {"metrics": metrics, "paired_comparisons": comparisons}
    (out / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--devices", nargs="+", help="Physical CUDA IDs for parallel evaluation")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    evaluate(args.data, args.runs, args.out, args.batch_size, args.devices)
