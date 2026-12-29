"""Audit frozen rules and summarize paired held-out predictions without loading a model."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from math import isclose
from pathlib import Path
from statistics import mean

from run_loop import INVALID, LABELS, score, write_json


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def checked_runs(directories, frozen):
    runs = {}
    for directory in directories:
        config = read_json(directory / "config.json")
        name = f"{config['mode']}-{config['seed']}"
        if name in runs or config != frozen["configs"].get(name):
            raise ValueError(f"Duplicate run or different frozen configuration: {name}")
        runs[name] = (directory, config)
    if set(runs) != set(frozen["configs"]):
        raise ValueError("Supply exactly the run directories listed in evaluation/frozen.json")
    return runs


def read_predictions(path, names):
    """Align by sample ID. CSV row ordering may differ between rules."""
    predictions = {name: {} for name in names}
    samples = {}
    with path.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            name, item = row["run"], row["id"]
            label, pred = row["truth"], row["prediction"]
            if name not in predictions or label not in LABELS or pred not in (*LABELS, INVALID):
                raise ValueError(f"Unknown run or grade in predictions.csv for {item}")
            if item in predictions[name]:
                raise ValueError(f"Duplicate prediction for {name}/{item}")
            sample = label, row["tile"]
            if samples.setdefault(item, sample) != sample:
                raise ValueError(f"Conflicting truth or source tile for {item}")
            predictions[name][item] = pred
    if not samples or any(rows.keys() != samples.keys() for rows in predictions.values()):
        raise ValueError("Missing predictions for one or more run/sample pairs")
    return samples, predictions


def class_summary(metrics):
    classes = {}
    for label, row in metrics["confusion"].items():
        n = sum(row.values())
        classes[label] = {"n": n, "correct": row[label], "recall": row[label] / n if n else None,
                          "invalid": row[INVALID], "f1": metrics["per_class_f1"][label]}
    return classes


def test_result(samples, predictions, reported):
    metrics = score([v[0] for v in samples.values()], [predictions[i] for i in samples])
    if any(metrics[key] != reported.get(key) for key in metrics):
        raise ValueError("results.json disagrees with held-out predictions.csv")
    events = reported["by_event"]
    for label in LABELS:
        for predicted in (*LABELS, INVALID):
            if sum(m["confusion"][label][predicted] for m in events.values()) != metrics["confusion"][label][predicted]:
                raise ValueError("Event confusion counts do not sum to the held-out predictions")
    return {
        "n": metrics["n"], "macro_f1": metrics["macro_f1"], "classes": class_summary(metrics),
        "invalid": sum(c[INVALID] for c in metrics["confusion"].values()),
        "confusion": metrics["confusion"],
        "by_event": {event: {"n": m["n"], "macro_f1": m["macro_f1"], "classes": class_summary(m),
                             "confusion": m["confusion"]} for event, m in events.items()},
    }


def paired_test(samples, earlier, later, first_metrics, second_metrics, uncertainty):
    changes = {label: Counter() for label in LABELS}
    examples = {"wrong_to_correct": [], "correct_to_wrong": []}
    for item in sorted(samples):
        label, tile = samples[item]
        first, second = earlier[item], later[item]
        if first != label and second == label:
            change = "wrong_to_correct"
        elif first == label and second != label:
            change = "correct_to_wrong"
        elif first != second:
            change = "changed_but_both_wrong"
        else:
            change = "stayed_correct" if second == label else "stayed_wrong"
        changes[label][change] += 1
        if change in examples and len(examples[change]) < 5:
            examples[change].append({"id": item, "tile": tile, "truth": label, "before": first, "after": second})
    delta = second_metrics["macro_f1"] - first_metrics["macro_f1"]
    if not isclose(delta, uncertainty["delta_macro_f1"], abs_tol=1e-12):
        raise ValueError("Saved paired difference disagrees with per-run macro F1")
    focus = {}
    for label, other in (("undamaged", "EF0"), ("EF0", "undamaged"), ("EF2", "EF3"), ("EF3", "EF2")):
        focus[f"{label}_to_{other}"] = {
            "n_true": second_metrics["classes"][label]["n"],
            "before": first_metrics["confusion"][label][other],
            "after": second_metrics["confusion"][label][other],
        }
    transition_names = ("wrong_to_correct", "correct_to_wrong", "changed_but_both_wrong",
                        "stayed_correct", "stayed_wrong")
    return {
        "delta_macro_f1": delta, "tile_bootstrap_95pct": uncertainty["tile_bootstrap_95pct"],
        "changes": {k: sum(row[k] for row in changes.values()) for k in transition_names},
        "changes_by_class": {label: {k: row[k] for k in transition_names} for label, row in changes.items()},
        "review_examples": examples, "focus_confusions": focus,
        "delta_macro_f1_by_event": {
            event: m["macro_f1"] - first_metrics["by_event"][event]["macro_f1"]
            for event, m in second_metrics["by_event"].items()
        },
    }


def audit_run(directory, config, rule_hash):
    summary = read_json(directory / "summary.json")
    final_rule = (directory / "final_rule.txt").read_text(encoding="utf-8-sig").strip()
    if sha(final_rule) != rule_hash:
        raise ValueError(f"Frozen test rule differs from final_rule.txt in {directory.name}")
    source, rule = "initial", config["initial_rule"]
    f1 = summary["initial_selection"]["macro_f1"]
    initial_f1 = f1
    rounds, budgets = [], []
    if len(summary["history"]) != config["rounds"]:
        raise ValueError(f"Missing round history in {directory.name}")
    for n, entry in enumerate(summary["history"], 1):
        record = read_json(directory / f"round_{n:02d}" / "round.json")
        if (entry["round"] != n or record["round"] != n or record["parent_rule"] != rule
                or record["parent_source"] != source
                or not isclose(f1, record["parent_selection"]["macro_f1"], abs_tol=1e-12)):
            raise ValueError(f"Broken parent lineage in {directory.name}, round {n}")
        candidates = record["candidates"]
        if len(candidates) != config["candidates"]:
            raise ValueError(f"Missing candidates in {directory.name}, round {n}")
        best = max(candidates, key=lambda c: c["gain"])
        accept = best["gain"] >= config["min_gain"] - 1e-12
        chosen = [c["source"] for c in candidates if c["decision"] == "accepted"]
        if record["accepted"] != accept or chosen != ([best["source"]] if accept else []):
            raise ValueError(f"Inconsistent acceptance in {directory.name}, round {n}")
        if any(not isclose(c["gain"], c["selection"]["macro_f1"] - f1, abs_tol=1e-12) for c in candidates):
            raise ValueError(f"Incorrect selection gain in {directory.name}, round {n}")
        trace = [{"source": c["source"], "selection_macro_f1": c["selection"]["macro_f1"],
                  "gain": c["gain"], "decision": c["decision"], "rule": c["rule"],
                  "format_valid": (c.get("editor_response") or {}).get("format_valid")}
                 for c in candidates]
        errors = record["feedback"]
        if any(x["true"] == x["pred"] for x in errors) or (config["mode"] == "blind" and errors):
            raise ValueError(f"Invalid editor feedback in {directory.name}, round {n}")
        fallback = sum(c["format_valid"] is False for c in trace)
        unknown = sum(c["format_valid"] is None for c in trace)
        next_rule = best["rule"] if accept else rule
        rounds.append({"round": n, "parent": source, "parent_rule": rule, "accepted": accept,
                       "rule_text_changed": next_rule != rule, "feedback_count": len(errors),
                       "format_fallback_count": fallback, "format_unrecorded_count": unknown, "candidates": trace,
                       "selection_before": f1, "selection_after": best["selection"]["macro_f1"] if accept else f1,
                       "diagnosis_macro_f1": record["diagnosis"]["macro_f1"]})
        budgets.append((record["diagnosis_ids"], [c["proposal_seed"] for c in candidates],
                        record["scoring_budget"]))
        if accept:
            source, rule, f1 = best["source"], next_rule, best["selection"]["macro_f1"]
        if (record["next_source"] != source or record["next_rule"] != rule
                or entry["next_source"] != source or entry["accepted"] != accept
                or not isclose(entry["selection_macro_f1"], f1, abs_tol=1e-12)):
            raise ValueError(f"Inconsistent inheritance in {directory.name}, round {n}")
    if (summary["final_source"] != source or final_rule != rule
            or not isclose(summary["final_selection"]["macro_f1"], f1, abs_tol=1e-12)):
        raise ValueError(f"Inconsistent final state in {directory.name}")
    return {"initial_selection_macro_f1": initial_f1, "final_selection_macro_f1": f1,
            "accepted_rounds": sum(r["accepted"] for r in rounds),
            "rounds_with_changed_rule": sum(r["rule_text_changed"] for r in rounds),
            "format_fallbacks": sum(r["format_fallback_count"] for r in rounds),
            "format_status_unrecorded": sum(r["format_unrecorded_count"] for r in rounds),
            "final_source": source, "final_rule": rule, "rounds": rounds}, budgets


def build_report(evaluation, directories):
    frozen = read_json(evaluation / "frozen.json")
    results = read_json(evaluation / "results.json")
    runs = checked_runs(directories, frozen)
    if not runs:
        raise ValueError("No completed evaluated runs")
    configs = frozen["configs"]
    config = next(iter(configs.values()))
    if sha(config["initial_rule"]) != frozen["rule_sha256"]["initial"]:
        raise ValueError("Initial rule does not match its frozen checksum")
    samples, predictions = read_predictions(evaluation / "predictions.csv", ("initial", *runs))
    metrics = {name: test_result(samples, rows, results["metrics"][name]) for name, rows in predictions.items()}
    event_supports = [
        {event: {label: item["n"] for label, item in values["classes"].items()}
         for event, values in by_run["by_event"].items()} for by_run in metrics.values()
    ]
    if any(supports != event_supports[0] for supports in event_supports):
        raise ValueError("Test event/class support differs between runs")
    rounds, budgets = {}, {}
    for name, (directory, cfg) in runs.items():
        rounds[name], budgets[name] = audit_run(directory, cfg, frozen["rule_sha256"][name])
    seed_results = {}
    for seed in sorted({c["seed"] for c in configs.values()}):
        feedback, blind = f"feedback-{seed}", f"blind-{seed}"
        if feedback not in runs or blind not in runs or budgets[feedback] != budgets[blind]:
            raise ValueError(f"Seed {seed} needs matched diagnostic windows, candidate seeds and scoring budgets")
        comparisons = {}
        for name, ref in ((feedback, blind), (feedback, "initial"), (blind, "initial")):
            key = f"{name} minus {ref}"
            comparisons[key] = paired_test(samples, predictions[ref], predictions[name], metrics[ref],
                                           metrics[name], results["paired_comparisons"][key])
        seed_results[seed] = comparisons
    deltas = [comparisons[f"feedback-{s} minus blind-{s}"]["delta_macro_f1"]
              for s, comparisons in seed_results.items()]
    return {
        "profile": config["profile"], "model": frozen["model"], "model_revision": config["model_revision"],
        "image_size": config["image_size"], "compute_dtype": config["compute_dtype"],
        "load_in_4bit": config["load_in_4bit"], "test_manifest_sha256": frozen["test_sha256"],
        "seeds": sorted(seed_results), "initial_rule": config["initial_rule"],
        "search": rounds, "held_out": metrics, "paired_by_seed": seed_results,
        "across_seeds": {"n_pairs": len(deltas), "mean_paired_delta_macro_f1": mean(deltas),
                         "positive": sum(d > 1e-12 for d in deltas),
                         "negative": sum(d < -1e-12 for d in deltas),
                         "tied": sum(abs(d) <= 1e-12 for d in deltas)},
        "metric_notes": {
            "event_macro_f1": "Five fixed classes; absent classes with no predictions contribute zero. Recall with zero support is null.",
            "uncertainty": "Each paired interval resamples source tiles on the same test cohort. The across-seed mean is descriptive.",
            "review_examples": "First five anonymous IDs per transition in sorted order, for image review.",
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", required=True, type=Path)
    parser.add_argument("--runs", required=True, nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path, help="Destination JSON file")
    args = parser.parse_args()
    report = build_report(args.evaluation, args.runs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, report)
    print(json.dumps(report["across_seeds"], ensure_ascii=False))


if __name__ == "__main__":
    main()
