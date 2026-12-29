"""Learn bounded class-score corrections on overlapping visual neighborhoods.

Use 'fit' only with development roles, then 'evaluate' with a separate cohort.
The 20 reference images stay fixed for the entire run, in every arm.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import memory_loop as m


ARMS = ("initial", "global_only", "blind", "frozen", "dynamic")
ADAPTIVE = ("blind", "frozen", "dynamic")
SLOTS, ROUNDS, OFFERS = 4, 8, 3
CLASSES = len(m.LABELS)
PROTOCOL = "fixed-visual-neighborhood-score-corrections-v1"
SETTINGS = dict(rounds=ROUNDS, slots_per_class=SLOTS, top_neighbors=3, logit_scale=16.,
                step=.75, ratio_clip=1.5, pseudocount=1., offers_per_round=OFFERS,
                min_gate_gain=.01)


def initial_view(dataset, pool, bank):
    sim = dataset.features @ pool.features[bank].T
    labels = pool.labels[bank]
    if not np.array_equal(labels, np.repeat(np.arange(CLASSES), SLOTS)):
        raise ValueError("Expected four reference slots for each class, in label order")
    logits = np.stack([sim[:, labels == k].max(axis=1) for k in range(CLASSES)], axis=1)
    # Stable sorting matches the first slot selected by the original 1NN on ties.
    top = np.argsort(-sim, axis=1, kind="stable")[:, :SETTINGS["top_neighbors"]]
    regions = np.zeros((len(logits), len(bank) + 1), dtype=bool)
    regions[:, 0] = True
    regions[np.arange(len(top))[:, None], top + 1] = True
    logits = SETTINGS["logit_scale"] * logits.astype(np.float64)
    if not np.array_equal(logits.argmax(1), labels[sim.argmax(1)]):
        raise ValueError("Origin classifier does not match the frozen reference 1NN")
    return logits, regions


def probability(logits):
    values = np.exp(logits - logits.max(axis=1, keepdims=True))
    return values / values.sum(axis=1, keepdims=True)


def loss(logits, truth):
    return np.logaddexp.reduce(logits, axis=1) - logits[np.arange(len(truth)), truth]


def propose(reference, regions, y, available):
    p = probability(reference)
    old_loss = loss(reference, y)
    proposals = []
    for region in sorted(available):
        indices = regions[:, region]
        true_count = np.bincount(y[indices], minlength=CLASSES)
        p_count = p[indices].sum(axis=0)
        pseudo = SETTINGS["pseudocount"]
        clip = SETTINGS["ratio_clip"]
        d = np.clip(np.log((true_count + pseudo) / (p_count + pseudo)), -clip, clip)
        delta = SETTINGS["step"] * (d - d.mean())
        gain = float(old_loss[indices].sum() - loss(reference[indices] + delta, y[indices]).sum())
        proposals.append({"region": region, "offset": delta.tolist(), "reference_feedback_ce_gain": gain,
                          "n_feedback_in_region": int(indices.sum()), "true_class_counts": true_count.tolist(),
                          "predicted_probability_mass": p_count.tolist()})
    return proposals


def apply(logits, regions, action):
    result = logits.copy()
    if action is not None:
        result[regions[:, action["region"]]] += np.asarray(action["offset"])
    return result


def decision_summary(data, before_logits, after_logits):
    old = before_logits.argmax(axis=1)
    new = after_logits.argmax(axis=1)
    return {**m.stats(data.labels, new), **m.transitions(data.labels, old, new, data.ids),
            "ce_gain": float((loss(before_logits, data.labels) - loss(after_logits, data.labels)).sum())}


def compact(action):
    return {"region": action["region"], "offset": action["offset"]}


def fit_seed(pool, feedback, gate, seed):
    bank, _ = m.make_plan(pool, seed, SLOTS, ROUNDS, 16)
    base, areas = initial_view(feedback, pool, bank)
    gate_base, gate_areas = initial_view(gate, pool, bank)
    all_regions = set(range(areas.shape[1]))
    initial_proposals = propose(base, areas, feedback.labels, all_regions)
    global_action = compact(initial_proposals[0])
    histories = {"initial": [[]], "global_only": [[], [global_action]]}
    evidence = []
    for arm in ADAPTIVE:
        fb_logits, gate_logits = base.copy(), gate_base.copy()
        actions, history = [], [[]]
        available = all_regions.copy()
        for round_no in range(1, ROUNDS + 1):
            if arm == "frozen":
                choices = [v for v in initial_proposals if v["region"] in available]
            else:
                choices = propose(fb_logits, areas, feedback.labels, available)
            if arm == "blind":
                # Random routing alone: calibration within each chosen area still uses feedback.
                rng = np.random.default_rng([seed, round_no, 8127])
                choices = [choices[i] for i in rng.permutation(len(choices))]
            else:
                choices.sort(key=lambda v: (-v["reference_feedback_ce_gain"], v["region"]))
            offered = choices[:OFFERS]
            available.difference_update(v["region"] for v in offered)
            offers = []
            for candidate in [*offered, *([None] * (OFFERS - len(offered)))]:
                fb_trial = apply(fb_logits, areas, candidate)
                gate_trial = apply(gate_logits, gate_areas, candidate)
                offers.append({"action": candidate, "feedback": decision_summary(feedback, fb_logits, fb_trial),
                               "gate": decision_summary(gate, gate_logits, gate_trial)})
            parent_score = m.stats(gate.labels, gate_logits.argmax(axis=1))["macro_f1"]
            winner = max(range(OFFERS), key=lambda i: offers[i]["gate"]["macro_f1"])
            best = offers[winner]
            accepted = (best["action"] is not None and
                        best["gate"]["macro_f1"] - parent_score >= SETTINGS["min_gate_gain"] - 1e-12)
            before = actions.copy()
            if accepted:
                move = compact(best["action"])
                actions.append(move)
                fb_logits = apply(fb_logits, areas, move)
                gate_logits = apply(gate_logits, gate_areas, move)
            history.append(actions.copy())
            evidence.append({"seed": seed, "arm": arm, "round": round_no, "parent_actions": before,
                             "next_actions": actions.copy(), "proposals": offers, "accepted": accepted,
                             "winning_proposal": winner if accepted else None,
                             "parent_gate_macro_f1": parent_score})
        histories[arm] = history
    return {"bank_ids": pool.ids[bank].tolist(), "histories": histories,
            "global_only_feedback": initial_proposals[0]}, evidence


def fit(args):
    datasets = {key: m.load_data(getattr(args, key)) for key in ("pool", "feedback", "gate")}
    pool, feedback, gate = (datasets[key] for key in ("pool", "feedback", "gate"))
    if not pool.encoder == feedback.encoder == gate.encoder:
        raise ValueError("Encoder mismatch across development roles")
    if len(set(args.seeds)) != len(args.seeds) or not args.seeds or min(args.seeds) < 0:
        raise ValueError("Expected distinct nonnegative seeds")
    rosters = {name: m.roles(data) for name, data in datasets.items()}
    if any(len(set(data.labels)) != CLASSES for data in datasets.values()):
        raise ValueError("Every development role must contain all five grades")
    m.disjoint(rosters["pool"], rosters["feedback"], separate_events=False)
    for dev in ("pool", "feedback"):
        m.disjoint(rosters[dev], rosters["gate"])
    with m.new_directory(args.out) as stage:
        frozen = {"protocol": PROTOCOL, "labels": m.LABELS, "encoder": pool.encoder, "settings": SETTINGS,
                  "seeds": args.seeds, "signatures": {k: d.signature for k, d in datasets.items()},
                  "script_sha256": m.digest(Path(__file__)), "helper_sha256": m.digest(Path(m.__file__)),
                  "states": {}}
        with (stage / "rounds.jsonl").open("w", encoding="utf-8") as f:
            for seed in args.seeds:
                state, log = fit_seed(pool, feedback, gate, seed)
                frozen["states"][str(seed)] = state
                for record in log:
                    f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        m.save_json(stage / "development_rosters.json", rosters)
        m.save_json(stage / "frozen.json", frozen)
        m.save_json(stage / "seal.json", {name: m.digest(stage / name) for name in
                                         ("frozen.json", "rounds.jsonl", "development_rosters.json")})
    return frozen


def check_freeze(directory, pool, external):
    names = {"frozen.json", "rounds.jsonl", "development_rosters.json"}
    seal = json.loads((directory / "seal.json").read_bytes())
    if set(seal) != names or any(m.digest(directory / k) != v for k, v in seal.items()):
        raise ValueError("Frozen evidence checksum mismatch")
    frozen = json.loads((directory / "frozen.json").read_bytes())
    if frozen["protocol"] != PROTOCOL or frozen["labels"] != list(m.LABELS) or frozen["settings"] != SETTINGS:
        raise ValueError("Unexpected residual routing protocol")
    if frozen["signatures"]["pool"] != pool.signature or not pool.encoder == external.encoder == frozen["encoder"]:
        raise ValueError("Frozen pool or feature encoder mismatch")
    target_roster = m.roles(external)
    for roster in json.loads((directory / "development_rosters.json").read_bytes()).values():
        m.disjoint(roster, target_roster)
    return frozen


def replay(external, pool, state):
    position = {item: i for i, item in enumerate(pool.ids)}
    bank = np.array([position[item] for item in state["bank_ids"]])
    if len(set(bank)) != SLOTS * CLASSES:
        raise ValueError("Invalid frozen reference slots")
    base, areas = initial_view(external, pool, bank)
    predictions, curves, changes = {}, {}, {}
    for arm in ARMS:
        curve, changed = [], []
        prev = base.argmax(axis=1)
        for actions in state["histories"][arm]:
            logits = base.copy()
            for action in actions:
                logits = apply(logits, areas, action)
            pred = logits.argmax(axis=1)
            curve.append(float(m.macro(m.matrix(external.labels, pred))))
            changed.append(m.transitions(external.labels, prev, pred, external.ids))
            prev = pred
        predictions[arm], curves[arm], changes[arm] = pred, curve, changed
    return predictions, curves, changes


def summarize(target, mask, outputs):
    y = target.labels[mask]
    per_seed = {seed: {arm: m.stats(y, pred[arm][mask]) for arm in ARMS}
                for seed, pred in outputs.items()}
    mean = {a: float(np.mean([s[a]["macro_f1"] for s in per_seed.values()])) for a in ARMS}
    comparisons = {}
    for arm in ARMS[:-1]:
        deltas = [s["dynamic"]["macro_f1"] - s[arm]["macro_f1"] for s in per_seed.values()]
        comparisons[arm] = {"dynamic_minus_arm": mean["dynamic"] - mean[arm],
                            "positive_seeds": int(sum(d > 1e-12 for d in deltas)), "total_seeds": len(deltas)}
    return {"n": int(mask.sum()), "mean_macro_f1": mean, "by_seed": per_seed, "paired": comparisons}


def evaluate(args):
    pool, target = m.load_data(args.pool), m.load_data(args.eval)
    frozen = check_freeze(args.fit, pool, target)
    outputs, curves, transitions = {}, {}, {}
    for seed, state in frozen["states"].items():
        outputs[seed], curves[seed], transitions[seed] = replay(target, pool, state)
    masks = {"overall": np.ones(len(target.ids), dtype=bool)}
    if all("historical_split" in r for r in target.rows):
        split = np.array([r["historical_split"] for r in target.rows])
        for s in sorted(set(split)):
            masks["historical_" + s] = split == s
        if all(type(r.get("prior_trial_sample")) is bool for r in target.rows):
            masks["historical_val_new_buildings"] = ((split == "val") &
                                                     ~np.array([r["prior_trial_sample"] for r in target.rows]))
    with m.new_directory(args.out) as stage:
        with (stage / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["seed", "id", "tile", "event", "historical_split", "prior_trial_sample", "truth", *ARMS])
            for seed, pred in outputs.items():
                for i, row in enumerate(target.rows):
                    writer.writerow([seed, row["id"], row["tile"], row["event"], row.get("historical_split", ""),
                                     row.get("prior_trial_sample", ""), row["label"], *[m.LABELS[pred[a][i]] for a in ARMS]])
        result = {"labels": m.LABELS, "frozen_sha256": m.digest(args.fit / "frozen.json"),
                  "target_signature": target.signature,
                  "all_frozen_rounds_overall_macro_f1": curves, "round_changes": transitions,
                  "cohorts": {k: summarize(target, mask, outputs) for k, mask in masks.items() if mask.any()}}
        m.save_json(stage / "results.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="command", required=True)
    fit_cmd = cmd.add_parser("fit")
    eval_cmd = cmd.add_parser("evaluate")
    for sub, roles in ((fit_cmd, ("pool", "feedback", "gate")), (eval_cmd, ("pool", "eval"))):
        for role in roles:
            sub.add_argument("--" + role, nargs=2, type=Path, required=True, metavar=("MANIFEST", "FEATURES"))
        sub.add_argument("--out", type=Path, required=True)
    fit_cmd.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33])
    eval_cmd.add_argument("--fit", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "fit":
        fit(args)
    else:
        evaluate(args)
