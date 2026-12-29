"""Fit an error-driven visual case library and evaluate its frozen versions."""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

from run_loop import LABELS


ARMS = ("initial", "random", "frozen", "dynamic")
ENCODER_KEYS = ("encoder_id", "weight_sha256", "preprocess_id")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


@contextmanager
def new_directory(out):
    if out.exists():
        raise FileExistsError(f"Use a new output directory: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".memory-stage-") as temp:
        stage = Path(temp) / "complete"
        stage.mkdir()
        yield stage
        stage.rename(out)


@dataclass
class Dataset:
    rows: list
    ids: np.ndarray
    labels: np.ndarray
    features: np.ndarray
    signature: dict
    encoder: dict


def load_data(inputs):
    manifest, feature_path = map(Path, inputs)
    rows = sorted((json.loads(line) for line in manifest.read_bytes().splitlines() if line.strip()),
                  key=lambda r: r["id"])
    ids = [r["id"] for r in rows]
    if not ids or len(set(ids)) != len(ids) or any(not r.get(k) for r in rows for k in ("id", "tile", "event")):
        raise ValueError(f"Empty, duplicate or incomplete manifest: {manifest}")
    y = np.array([LABELS.index(r["label"]) for r in rows], dtype=np.int64)
    signature = {"manifest_sha256": digest(manifest), "features_sha256": digest(feature_path)}
    with np.load(feature_path, allow_pickle=False) as z:
        keys = [i.decode() if isinstance(i, bytes) else str(i) for i in z["ids"]]
        features = np.asarray(z["features"], dtype=np.float32)
        if len(set(keys)) != len(keys) or set(keys) != set(ids):
            raise ValueError("Feature IDs must match the manifest one-to-one")
        if features.ndim != 2 or features.shape[0] != len(ids) or features.shape[1] < 1:
            raise ValueError("Expected one feature vector per ID")
        if "manifest_sha256" in z and str(z["manifest_sha256"].item()) != signature["manifest_sha256"]:
            raise ValueError("Feature file was built from a different manifest")
        encoder = {k: str(z[k].item()) for k in ENCODER_KEYS if k in z}
    positions = {key: i for i, key in enumerate(keys)}
    features = features[[positions[k] for k in ids]]
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms <= 0):
        raise ValueError("Non-finite or zero feature norm")
    features /= norms
    encoder["dimensions"] = features.shape[1]
    return Dataset(rows, np.array(ids), y, features, signature, encoder)


def roles(dataset):
    return {field: sorted({r[field] for r in dataset.rows}) for field in ("id", "tile", "event")}


def disjoint(left, right, *, separate_events=True):
    for field in ("id", "tile", "event") if separate_events else ("id", "tile"):
        if set(left[field]).intersection(right[field]):
            raise ValueError(f"Overlapping {field} between split roles")


def matrix(y, p):
    n = len(LABELS)
    return np.bincount(n * y + p, minlength=n * n).reshape(n, n)


def macro(cm):
    denom = cm.sum(-2) + cm.sum(-1)
    return np.divide(2 * np.diagonal(cm, axis1=-2, axis2=-1), denom,
                     out=np.zeros(denom.shape, dtype=float), where=denom > 0).mean(-1)


def stats(y, p):
    cm = matrix(y, p)
    return {"macro_f1": float(macro(cm)), "n": int(len(y)), "confusion": cm.tolist(),
            "correct": cm.diagonal().tolist(), "support": cm.sum(1).tolist()}


def make_plan(pool, seed, slots, rounds, max_candidates):
    """Tile-diversify cases; distribute small classes evenly over all rounds."""
    start = []
    schedule = [[[] for _ in LABELS] for _ in range(rounds)]
    for label in range(len(LABELS)):
        grouped = defaultdict(list)
        for i in np.flatnonzero(pool.labels == label):
            grouped[pool.rows[i]["tile"]].append(int(i))
        rng = np.random.default_rng([seed, label])
        tiles = sorted(grouped)
        rng.shuffle(tiles)
        for bucket in grouped.values():
            rng.shuffle(bucket)
        ordered = []
        while tiles:
            ordered.extend(grouped[t].pop() for t in tiles)
            tiles = [t for t in tiles if grouped[t]]
        if len(ordered) < slots:
            raise ValueError(f"Fewer than {slots} cases of {LABELS[label]} in library pool")
        start.extend(ordered[:slots])
        counts = [Counter() for _ in range(rounds)]
        for i in ordered[slots:slots + rounds * max_candidates]:
            tile = pool.rows[i]["tile"]
            r = min(range(rounds), key=lambda j: (len(schedule[j][label]), counts[j][tile], j))
            schedule[r][label].append(i)
            counts[r][tile] += 1
    return np.array(start, dtype=np.int64), schedule


def classify(similarities, labels, bank):
    # Permanent slot index breaks ties across all arms, even after a replacement.
    return labels[bank[similarities[:, bank].argmax(axis=1)]]


def swaps(similarities, labels, bank, candidates, slots, truth):
    """Score the exact 1NN effect of each candidate-slot swap on feedback data."""
    if not len(candidates):
        return []
    parent_scores = similarities[:, bank]
    actions = []
    for slot in slots:
        others = parent_scores.copy()
        others[:, slot] = -np.inf
        top = others.argmax(axis=1)
        best = others[np.arange(len(top)), top]
        old_predictions = labels[bank[top]]
        for incoming in candidates:
            value = similarities[:, incoming]
            wins = (value > best) | ((value == best) & (slot < top))
            predictions = np.where(wins, labels[incoming], old_predictions)
            actions.append((float(macro(matrix(truth, predictions))), int(slot), incoming))
    return actions


def transitions(truth, before, after, ids):
    rescued = (truth != before) & (truth == after)
    regressions = (truth == before) & (truth != after)
    return {"corrected": int(rescued.sum()), "regressed": int(regressions.sum()),
            "example_corrected_ids": ids[rescued][:4].tolist(),
            "example_regressed_ids": ids[regressions][:4].tolist()}


def select_proposal(proposals, margin):
    winner = max(range(len(LABELS)), key=lambda c: proposals[c]["gate_gain"])
    accepted = proposals[winner]["gate_gain"] >= margin - 1e-12 and proposals[winner]["incoming"] is not None
    return winner, accepted


def run_seed(pool, feedback, gate, seed, slots, rounds, candidates, margin):
    origin, schedule = make_plan(pool, seed, slots, rounds, candidates)
    active = np.array(sorted(set(origin) | {i for r in schedule for cl in r for i in cl}))
    index = {v: i for i, v in enumerate(active)}
    initial = np.array([index[i] for i in origin])
    ids, labels = pool.ids[active], pool.labels[active]
    sim_feedback = feedback.features @ pool.features[active].T
    sim_gate = gate.features @ pool.features[active].T
    histories, records = {}, []
    for arm in ARMS:
        bank = initial.copy()
        histories[arm] = [ids[bank].tolist()]
        if arm == "initial":
            continue
        for ri, panel in enumerate(schedule):
            reference = initial if arm == "frozen" else bank
            old_fb = classify(sim_feedback, labels, reference)
            old_gate = classify(sim_gate, labels, bank)
            base_feedback = float(macro(matrix(feedback.labels, old_fb)))
            base_gate = float(macro(matrix(gate.labels, old_gate)))
            proposals, trial_banks = [], []
            for cls, pool_candidates in enumerate(panel):
                incoming = [index[i] for i in pool_candidates]
                available_slots = range(cls * slots, (cls + 1) * slots)
                actions = swaps(sim_feedback, labels, reference, incoming, available_slots, feedback.labels)
                trial, ref_trial = bank.copy(), reference.copy()
                details = {"label": LABELS[cls], "incoming": None, "slot": None, "outgoing": None}
                if actions:
                    if arm == "random":
                        rng = np.random.default_rng([seed, ri, cls, 3773])
                        best = actions[int(rng.integers(len(actions)))]
                    else:
                        best = max(actions, key=lambda x: x[0])
                    _, slot, candidate = best
                    details.update(incoming=str(ids[candidate]), slot=slot, outgoing=str(ids[bank[slot]]))
                    trial[slot] = ref_trial[slot] = candidate
                fb_predictions = classify(sim_feedback, labels, ref_trial)
                gate_predictions = classify(sim_gate, labels, trial)
                f1 = float(macro(matrix(feedback.labels, fb_predictions)))
                gate_f1 = float(macro(matrix(gate.labels, gate_predictions)))
                details.update(n_feedback_actions=len(actions), reference_feedback_gain=f1 - base_feedback,
                               feedback_changes=transitions(feedback.labels, old_fb, fb_predictions, feedback.ids),
                               gate_macro_f1=gate_f1, gate_gain=gate_f1 - base_gate,
                               gate_changes=transitions(gate.labels, old_gate, gate_predictions, gate.ids))
                proposals.append(details)
                trial_banks.append(trial)
            winner, accepted = select_proposal(proposals, margin)
            before = ids[bank].tolist()
            if accepted:
                bank = trial_banks[winner]
            after = ids[bank].tolist()
            histories[arm].append(after)
            records.append({"seed": seed, "arm": arm, "round": ri + 1, "parent_ids": before, "next_ids": after,
                            "accepted": accepted, "winning_proposal": winner if accepted else None,
                            "reference_ids": ids[reference].tolist(), "feedback_used_for_ranking": arm != "random",
                            "parent_gate_macro_f1": base_gate, "reference_feedback_macro_f1": base_feedback,
                            "candidate_panel": [[str(pool.ids[i]) for i in group] for group in panel],
                            "proposals": proposals})
    return histories, records


def fit(args):
    pool, feedback, gate = (load_data(getattr(args, n)) for n in ("pool", "feedback", "gate"))
    if not pool.encoder == feedback.encoder == gate.encoder:
        raise ValueError("Encoder mismatch across development roles")
    if min(args.rounds, args.slots, args.candidates) < 1 or not 0 < args.margin <= 1:
        raise ValueError("Invalid search budget or minimum gain")
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Duplicate seeds")
    if any(set(d.labels) != set(range(len(LABELS))) for d in (pool, feedback, gate)):
        raise ValueError("Every development role must contain all five grades")
    rosters = {n: roles(d) for n, d in (("pool", pool), ("feedback", feedback), ("gate", gate))}
    disjoint(rosters["pool"], rosters["feedback"], separate_events=False)
    for n in ("pool", "feedback"):
        disjoint(rosters[n], rosters["gate"])
    with new_directory(args.out) as stage:
        signatures = {n: d.signature for n, d in (("pool", pool), ("feedback", feedback), ("gate", gate))}
        frozen = {"protocol": "fixed-capacity-memory-v1", "seeds": args.seeds, "rounds": args.rounds,
                  "slots_per_class": args.slots, "panel_per_class_round": args.candidates,
                  "min_gate_gain": args.margin, "labels": LABELS, "encoder": pool.encoder,
                  "signatures": signatures, "script_sha256": digest(Path(__file__)), "states": {}}
        with (stage / "rounds.jsonl").open("w", encoding="utf-8") as log:
            for seed in args.seeds:
                states, trace = run_seed(pool, feedback, gate, seed, args.slots,
                                         args.rounds, args.candidates, args.margin)
                frozen["states"][str(seed)] = states
                for row in trace:
                    log.write(json.dumps(row, ensure_ascii=False) + "\n")
        save_json(stage / "development_rosters.json", rosters)
        frozen["rosters_sha256"] = digest(stage / "development_rosters.json")
        frozen["rounds_sha256"] = digest(stage / "rounds.jsonl")
        save_json(stage / "frozen.json", frozen)
    return frozen


def check_round(row, parent, panel, slots, margin, gate):
    """Replay the logged decision without reading any held-out scores."""
    proposals = row["proposals"]
    if (row["parent_ids"] != parent or row["candidate_panel"] != panel or len(proposals) != len(LABELS)
            or row["parent_gate_macro_f1"] != gate or not 0 <= gate <= 1):
        raise ValueError("Frozen parent, gate score or panel differs from the search plan")
    for cls, (proposal, group) in enumerate(zip(proposals, panel)):
        slot, incoming, outgoing = (proposal[k] for k in ("slot", "incoming", "outgoing"))
        score = proposal["gate_macro_f1"]
        if (proposal["label"] != LABELS[cls] or proposal["n_feedback_actions"] != slots * len(group)
                or not 0 <= score <= 1 or proposal["gate_gain"] != score - gate):
            raise ValueError("Frozen proposal grade, budget or gate gain is inconsistent")
        if group:
            if (type(slot) is not int or slot // slots != cls or incoming not in group
                    or outgoing != parent[slot]):
                raise ValueError("Frozen proposal uses an invalid slot or case")
        elif any(x is not None for x in (slot, incoming, outgoing)) or score != gate:
            raise ValueError("Empty candidate group must keep the parent unchanged")
    winner, accepted = select_proposal(proposals, margin)
    if row["accepted"] is not accepted or row["winning_proposal"] != (winner if accepted else None):
        raise ValueError("Frozen decision differs from the gate winner or margin")
    result = parent.copy()
    if accepted:
        action = proposals[winner]
        result[action["slot"]] = action["incoming"]
        gate = action["gate_macro_f1"]
    if row["next_ids"] != result:
        raise ValueError("Frozen child differs from the winning action")
    return result, gate


def check_histories(frozen, pool, records):
    """Derive every bank from the seeded schedule and the ordered fit journal."""
    seeds, states = frozen["seeds"], frozen["states"]
    slots, rounds = frozen["slots_per_class"], frozen["rounds"]
    candidates, margin = frozen["panel_per_class_round"], frozen["min_gate_gain"]
    if (not seeds or len(set(seeds)) != len(seeds) or set(states) != set(map(str, seeds))
            or min(slots, rounds, candidates) < 1 or not 0 < margin <= 1):
        raise ValueError("Invalid frozen seeds, budget or margin")
    for seed in seeds:
        start, schedule = make_plan(pool, seed, slots, rounds, candidates)
        initial = pool.ids[start].tolist()
        histories = {"initial": [initial]}
        initial_gate = None
        for arm in ARMS[1:]:
            history = [initial]
            gate = initial_gate
            for ri, groups in enumerate(schedule, 1):
                row = next(records, None)
                if row is None or (row["seed"], row["arm"], row["round"]) != (seed, arm, ri):
                    raise ValueError(f"Missing or misordered frozen round: {seed}/{arm}/{ri}")
                reference = initial if arm == "frozen" else history[-1]
                if row["reference_ids"] != reference or row["feedback_used_for_ranking"] is not (arm != "random"):
                    raise ValueError("Frozen feedback reference differs from the assigned arm")
                if initial_gate is None:
                    initial_gate = gate = row["parent_gate_macro_f1"]
                panel = [[str(pool.ids[i]) for i in group] for group in groups]
                child, gate = check_round(row, history[-1], panel, slots, margin, gate)
                history.append(child)
            histories[arm] = history
        if states[str(seed)] != histories:
            raise ValueError(f"Frozen states differ from the replayed journal for seed {seed}")
    if any(True for _ in records):
        raise ValueError("Unexpected extra frozen rounds")


def check_freeze(fit_dir, pool, target):
    frozen = json.loads((fit_dir / "frozen.json").read_bytes())
    if frozen["protocol"] != "fixed-capacity-memory-v1" or frozen["labels"] != list(LABELS):
        raise ValueError("Unexpected protocol or grade order")
    if frozen["signatures"]["pool"] != pool.signature or not frozen["encoder"] == pool.encoder == target.encoder:
        raise ValueError("Library pool or encoder differs from the frozen study")
    for name, key in (("rounds.jsonl", "rounds_sha256"), ("development_rosters.json", "rosters_sha256")):
        if digest(fit_dir / name) != frozen[key]:
            raise ValueError(f"Frozen evidence differs: {name}")
    with (fit_dir / "rounds.jsonl").open(encoding="utf-8") as log:
        try:
            check_histories(frozen, pool, map(json.loads, log))
        except (KeyError, TypeError, IndexError) as exc:
            raise ValueError("Incomplete frozen states or fit journal") from exc
    roster = roles(target)
    for development in json.loads((fit_dir / "development_rosters.json").read_bytes()).values():
        disjoint(development, roster)
    return frozen


def paired_bootstrap(y, predictions, groups, draws):
    """Pair arms and seeds within each resampled spatial unit."""
    unique, position = np.unique(groups, return_inverse=True)
    if len(unique) < 2 or not draws:
        return {}
    matrices = np.zeros((len(unique), len(predictions), len(ARMS), len(LABELS), len(LABELS)), dtype=np.int64)
    for si, pred in enumerate(predictions):
        for ai, arm in enumerate(ARMS):
            np.add.at(matrices[:, si, ai], (position, y, pred[arm]), 1)
    rng = np.random.default_rng(20261211)
    samples = []
    flat = matrices.reshape(len(unique), -1)
    for start in range(0, draws, 100):
        weights = rng.multinomial(len(unique), np.full(len(unique), 1 / len(unique)), min(100, draws - start))
        cm = (weights @ flat).reshape((-1, *matrices.shape[1:]))
        samples.append(macro(cm).mean(1))
    sampled = np.concatenate(samples)
    return {arm: np.quantile(sampled[:, -1] - sampled[:, j], [.025, .975]).tolist()
            for j, arm in enumerate(ARMS[:-1])}


def summarize(target, mask, outputs, draws):
    y = target.labels[mask]
    preds = [{a: p[a][mask] for a in ARMS} for p in outputs.values()]
    per_seed = {s: {a: stats(y, p[a][mask]) for a in ARMS} for s, p in outputs.items()}
    mean = {a: float(np.mean([r[a]["macro_f1"] for r in per_seed.values()])) for a in ARMS}
    comparisons = {}
    for a in ARMS[:-1]:
        d = [r["dynamic"]["macro_f1"] - r[a]["macro_f1"] for r in per_seed.values()]
        comparisons[a] = {"dynamic_minus_arm": mean["dynamic"] - mean[a],
                          "positive_seeds": sum(v > 1e-12 for v in d), "total_seeds": len(d)}
    summary = {"n": int(mask.sum()), "mean_macro_f1": mean, "paired": comparisons, "by_seed": per_seed}
    for key in ("event", "tile"):
        groups = np.array([r[key] for r in target.rows])[mask]
        ci = paired_bootstrap(y, preds, groups, draws)
        summary[f"{key}_count"] = len(np.unique(groups))
        for a in ci:
            comparisons[a][f"{key}_paired_95pct"] = ci[a]
        if key == "event":
            summary["mean_macro_f1_by_event"] = {
                e: {a: float(np.mean([macro(matrix(y[groups == e], p[a][groups == e])) for p in preds]))
                    for a in ARMS} for e in np.unique(groups)
            }
    return summary


def evaluate(args):
    pool, target = load_data(args.pool), load_data(args.eval)
    frozen = check_freeze(args.fit, pool, target)
    ids = sorted({i for arms in frozen["states"].values() for history in arms.values() for bank in history for i in bank})
    pool_index = {v: i for i, v in enumerate(pool.ids)}
    idx = [pool_index[i] for i in ids]
    active = {v: i for i, v in enumerate(ids)}
    sim = target.features @ pool.features[idx].T
    labels = pool.labels[idx]
    outputs, curves, cache = {}, {}, {}
    for seed, arms in frozen["states"].items():
        outputs[seed], curves[seed] = {}, {}
        for arm in ARMS:
            curve = []
            for bank in arms[arm]:
                key = tuple(bank)
                if key not in cache:
                    slots = np.array([active[i] for i in bank])
                    if len(set(bank)) != len(bank) or not np.array_equal(
                            labels[slots], np.repeat(np.arange(len(LABELS)), frozen["slots_per_class"])):
                        raise ValueError("Incorrect frozen grade-slot allocation")
                    cache[key] = classify(sim, labels, slots)
                pred = cache[key]
                curve.append(float(macro(matrix(target.labels, pred))))
            outputs[seed][arm] = pred
            curves[seed][arm] = curve
    masks = {"overall": np.ones(len(target.ids), dtype=bool)}
    if all("historical_split" in r for r in target.rows):
        parts = np.array([r["historical_split"] for r in target.rows])
        for split in sorted(set(parts)):
            masks[f"historical_{split}"] = parts == split
        if all(type(r.get("prior_trial_sample")) is bool for r in target.rows):
            masks["historical_val_new_buildings"] = ((parts == "val")
                                                   & ~np.array([r["prior_trial_sample"] for r in target.rows]))
    with new_directory(args.out) as stage:
        with (stage / "predictions.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["seed", "id", "tile", "event", "historical_split", "prior_trial_sample", "truth", *ARMS])
            for seed, predictions in outputs.items():
                for i, row in enumerate(target.rows):
                    writer.writerow([seed, row["id"], row["tile"], row["event"], row.get("historical_split", ""),
                                     row.get("prior_trial_sample", ""), row["label"],
                                     *[LABELS[predictions[a][i]] for a in ARMS]])
        report = {"labels": LABELS, "frozen_sha256": digest(args.fit / "frozen.json"), "target_signature": target.signature,
                  "resamples": args.resamples, "all_frozen_rounds_overall_macro_f1": curves,
                  "cohorts": {k: summarize(target, m, outputs, args.resamples) for k, m in masks.items() if m.any()}}
        save_json(stage / "results.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit_cmd = commands.add_parser("fit")
    eval_cmd = commands.add_parser("evaluate")
    for cmd, roles_to_add in ((fit_cmd, ("pool", "feedback", "gate")), (eval_cmd, ("pool", "eval"))):
        for role in roles_to_add:
            cmd.add_argument("--" + role, type=Path, nargs=2, metavar=("MANIFEST", "FEATURES"), required=True)
        cmd.add_argument("--out", type=Path, required=True)
    fit_cmd.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33])
    fit_cmd.add_argument("--rounds", type=int, default=8)
    fit_cmd.add_argument("--slots", type=int, default=4)
    fit_cmd.add_argument("--candidates", type=int, default=16)
    fit_cmd.add_argument("--margin", type=float, default=.01)
    eval_cmd.add_argument("--fit", type=Path, required=True)
    eval_cmd.add_argument("--resamples", type=int, default=2000)
    args = parser.parse_args()
    if args.command == "fit":
        fit(args)
    else:
        if args.resamples < 0:
            parser.error("resamples must be nonnegative")
        evaluate(args)


if __name__ == "__main__":
    main()
