"""Audit both frozen case-memory experiments and export public group statistics."""

import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from memory_loop import LABELS, digest, disjoint, load_data, matrix, new_directory, roles, save_json


META = {"seed", "id", "tile", "event", "truth", "historical_split", "prior_trial_sample"}


def f1_per_class(cm):
    den = cm.sum(-2) + cm.sum(-1)
    return np.divide(2 * np.diagonal(cm, axis1=-2, axis2=-1), den,
                     out=np.zeros_like(den, dtype=float), where=den > 0)


def cohort_masks(rows):
    split = np.array([r["historical_split"] for r in rows])
    seen = np.array([r["prior_trial_sample"] for r in rows])
    if seen.dtype != bool:
        raise ValueError("Manifest must identify prior samples with boolean values")
    old_tiles = {r["tile"] for r in rows if r["prior_trial_sample"]}
    return {"overall": np.ones(len(rows), dtype=bool), "val": split == "val", "test": split == "test",
            "val_new": (split == "val") & ~seen,
            "val_new_tile": (split == "val") & np.array([r["tile"] not in old_tiles for r in rows])}


def read_arm_outputs(folder, target, seeds):
    ids = {key: i for i, key in enumerate(target.ids)}
    lookup = {label: i for i, label in enumerate(LABELS)}
    si = {int(seed): j for j, seed in enumerate(seeds)}
    with (folder / "predictions.csv").open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        arms = [name for name in reader.fieldnames if name not in META]
        if not {"dynamic", "initial"}.issubset(arms):
            raise ValueError("Expected dynamic and initial predictions")
        values = np.full((len(seeds), len(arms), len(ids)), -1, dtype=np.int8)
        for line in reader:
            i, j = ids[line["id"]], si[int(line["seed"])]
            row = target.rows[i]
            if (line["truth"], line["tile"], line["event"]) != (row["label"], row["tile"], row["event"]):
                raise ValueError("Prediction and manifest disagree on truth or source")
            if values[j, 0, i] >= 0:
                raise ValueError("Duplicate seed/sample prediction")
            values[j, :, i] = [lookup[line[arm]] for arm in arms]
    if (values < 0).any():
        raise ValueError("Incomplete held-out prediction table")
    return arms, values


def grouped_matrices(y, pred, groups):
    unique, pos = np.unique(groups, return_inverse=True)
    n = len(LABELS)
    blocks = np.zeros((len(unique), *pred.shape[:2], n, n), dtype=np.int32)
    for s in range(pred.shape[0]):
        for a in range(pred.shape[1]):
            np.add.at(blocks[:, s, a], (pos, y, pred[s, a]), 1)
    return unique, blocks


def intervals(blocks, dynamic, supported, draws):
    """Pair arms/seeds on each event or tile sampled from the fixed OOF outputs."""
    if len(blocks) < 2 or not draws:
        return None
    rng = np.random.default_rng(20261211)
    flat = blocks.reshape(len(blocks), -1).astype(np.float64)
    all_draws, supported_draws = [], []
    for start in range(0, draws, 100):
        count = min(100, draws - start)
        w = rng.multinomial(len(blocks), np.full(len(blocks), 1 / len(blocks)), size=count)
        cm = (w.astype(np.float64) @ flat).reshape((count, *blocks.shape[1:]))
        per_class = f1_per_class(cm)
        all_draws.append(per_class.mean(-1).mean(1))
        supported_draws.append(per_class[..., supported].mean(-1).mean(1))
    def paired(parts):
        scores = np.concatenate(parts)
        return np.quantile(scores[:, dynamic, None] - scores, [.025, .975], axis=0).T
    return paired(all_draws), paired(supported_draws)


def full_bank_nearest(pool, target):
    predictions = []
    for start in range(0, len(target.rows), 256):
        sims = target.features[start:start + 256] @ pool.features.T
        # Pool rows are in anonymous-ID order, providing a deterministic tie break.
        predictions.append(pool.labels[sims.argmax(axis=1)])
    return np.concatenate(predictions)


def describe(cm, supported):
    per_class_f1 = f1_per_class(cm)
    support = cm.sum(1)
    return {"macro5": float(per_class_f1.mean()), "macro_supported": float(per_class_f1[supported].mean()),
            "confusion": cm.tolist(), "f1": per_class_f1.tolist(),
            "recall": [float(c / n) if n else None for c, n in zip(cm.diagonal(), support)]}


def check_frozen(fit_dir, eval_dir, pool, target):
    frozen = json.loads((fit_dir / "frozen.json").read_bytes())
    evaluation = json.loads((eval_dir / "results.json").read_bytes())
    if digest(fit_dir / "frozen.json") != evaluation["frozen_sha256"]:
        raise ValueError("Evaluation and frozen file checksums disagree")
    if evaluation["target_signature"] != target.signature or frozen["signatures"]["pool"] != pool.signature:
        raise ValueError("Wrong pool or evaluation feature set")
    return frozen, evaluation


def update_counts(fit_dir):
    counts = defaultdict(lambda: defaultdict(lambda: {"rounds": 0, "accepted": 0}))
    with (fit_dir / "rounds.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            record = counts[row["arm"]][str(row["seed"])]
            record["rounds"] += 1
            record["accepted"] += int(row["accepted"])
    return dict(counts)


def cohort_result(target, mask, seeds, arms, predictions, full, draws, aliases, private):
    y = target.labels[mask]
    pred = predictions[:, :, mask]
    events = np.array([r["event"] for r in target.rows])[mask]
    tiles = np.array([r["tile"] for r in target.rows])[mask]
    event_values, eb = grouped_matrices(y, pred, events)
    _, tb = grouped_matrices(y, pred, tiles)
    cms = eb.sum(0)
    support = np.bincount(y, minlength=len(LABELS))
    supported = support > 0
    dyn = arms.index("dynamic")
    cis = {k: intervals(blocks, dyn, supported, draws) for k, blocks in (("event", eb), ("tile", tb))}
    rows = [r for i, r in enumerate(target.rows) if mask[i]]
    subset = {"n_unique": int(len(y)), "n_events": len(eb), "n_tiles": len(tb), "support": support.tolist(),
              "supported_labels": [l for l, ok in zip(LABELS, supported) if ok],
              "all_pool_1nn": describe(matrix(y, full[mask]), supported), "arms": {}, "contrasts": {}, "events": {}}
    estimates = f1_per_class(cms)
    means = estimates.mean(-1)
    supported_means = estimates[..., supported].mean(-1)
    for ai, arm in enumerate(arms):
        subset["arms"][arm] = {"mean_macro5": float(means[:, ai].mean()),
                               "mean_macro_supported": float(supported_means[:, ai].mean()),
                               "by_seed": {str(s): describe(cms[i, ai], supported) for i, s in enumerate(seeds)}}
        if ai == dyn:
            continue
        delta = means[:, dyn] - means[:, ai]
        supported_delta = supported_means[:, dyn] - supported_means[:, ai]
        result = {"mean_macro5_difference": float(delta.mean()), "mean_supported_difference": float(supported_delta.mean()),
                  "positive_seeds": int((delta > 1e-12).sum()), "by_seed": {}}
        for typ, ci in cis.items():
            result[f"paired_{typ}_95pct"] = ci[0][ai].tolist() if ci is not None else None
            result[f"supported_{typ}_95pct"] = ci[1][ai].tolist() if ci is not None else None
        for i, s in enumerate(seeds):
            old, new = pred[i, ai], pred[i, dyn]
            changes = {"corrected": (old != y) & (new == y), "regressed": (old == y) & (new != y)}
            result["by_seed"][str(s)] = {"macro5_difference": float(delta[i]),
                                         "supported_difference": float(supported_delta[i]),
                                         **{k: int(v.sum()) for k, v in changes.items()}}
            for direction, cases in changes.items():
                indices = np.flatnonzero(cases)
                if not len(indices):
                    continue
                j = indices[0]  # Manifest already sorted by anonymous ID.
                private.append({"control": arm, "seed": s, "direction": direction, "id": rows[j]["id"],
                                "image": rows[j].get("image"), "event": rows[j]["event"], "tile": rows[j]["tile"],
                                "truth": LABELS[y[j]], "before": LABELS[old[j]], "after": LABELS[new[j]]})
        subset["contrasts"][arm] = result
    for e, ecms in zip(event_values, eb):
        event_support = ecms[0, 0].sum(1)
        event_mean = f1_per_class(ecms).mean(-1).mean(0)
        subset["events"][aliases[e]] = {"n_unique": int(event_support.sum()), "support": event_support.tolist(),
                                        "mean_macro5": dict(zip(arms, event_mean.tolist())),
                                        "dynamic_minus": {a: float(event_mean[dyn] - event_mean[i])
                                                          for i, a in enumerate(arms) if i != dyn}}
    return subset


def summarize(args):
    pool, target = load_data(args.pool), load_data(args.eval)
    disjoint(roles(pool), roles(target))
    if pool.encoder != target.encoder or args.draws < 0:
        raise ValueError("Encoder mismatch or invalid bootstrap budget")
    if args.out.resolve() == args.private.resolve() or args.out.resolve() in args.private.resolve().parents:
        raise ValueError("Keep private records outside the public export")
    masks = cohort_masks(target.rows)
    aliases = {ev: f"Region {i+1}" for i, ev in enumerate(sorted({r["event"] for r in target.rows}))}
    full = full_bank_nearest(pool, target)
    documents = {"labels": list(LABELS), "draws": args.draws, "full_pool_size": len(pool.rows), "methods": {}}
    private = {"event_aliases": {v: k for k, v in aliases.items()}, "example_rule": "first anonymous ID in each direction", "examples": []}
    for method, fit_dir, eval_dir in (("swap", args.primary_fit, args.primary_eval),
                                      ("vote", args.secondary_fit, args.secondary_eval)):
        frozen, eval_result = check_frozen(fit_dir, eval_dir, pool, target)
        seeds = list(map(int, frozen["seeds"]))
        arms, predictions = read_arm_outputs(eval_dir, target, seeds)
        if method == "swap":
            reference_seeds, reference_initial = seeds, predictions[:, arms.index("initial")].copy()
        elif seeds != reference_seeds or not np.array_equal(reference_initial, predictions[:, arms.index("initial")]):
            raise ValueError("The experiments do not share the same seed-paired initial predictions")
        result = {"seeds": seeds, "arm_names": arms, "accepted": update_counts(fit_dir), "cohorts": {},
                  "overall_rounds": eval_result.get("all_frozen_rounds_overall_macro_f1", {})}
        for name, mask in masks.items():
            if not mask.any():
                continue
            examples = []
            result["cohorts"][name] = cohort_result(target, mask, seeds, arms, predictions, full, args.draws, aliases, examples)
            private["examples"].extend({"method": method, "cohort": name, **x} for x in examples)
        documents["methods"][method] = result
    with new_directory(args.out) as stage, new_directory(args.private) as confidential:
        save_json(stage / "summary.json", documents)
        save_json(confidential / "review-examples.json", private)
        with (stage / "scores.csv").open("w", newline="", encoding="utf-8-sig") as f:
            cols = ["method", "cohort", "unique_buildings", "arm", "seed", "macro5", "macro_supported",
                    "dynamic_minus_arm_macro5", "corrected_by_dynamic", "regressed_by_dynamic"]
            writer = csv.writer(f)
            writer.writerow(cols)
            for method, md in documents["methods"].items():
                for cohort, cr in md["cohorts"].items():
                    for arm, ab in cr["arms"].items():
                        for seed, z in ab["by_seed"].items():
                            pair = cr["contrasts"].get(arm, {}).get("by_seed", {}).get(seed, {})
                            writer.writerow([method, cohort, cr["n_unique"], arm, seed, z["macro5"], z["macro_supported"],
                                             pair.get("macro5_difference"), pair.get("corrected"), pair.get("regressed")])
    return documents


def plot(args):
    from plot_study import set_style, BLUE, ORANGE, GRAY
    from matplotlib import pyplot as plt
    tr = set_style()
    doc = json.loads(args.summary.read_bytes())
    labels = {"initial": tr("固定初始库", "Initial library"), "random": tr("随机提名", "Random proposal"),
              "blind": tr("随机提名", "Random proposal"),
              "frozen": tr("冻结首轮反馈", "Frozen feedback"), "dynamic": tr("逐轮反馈", "Current feedback"),
              "global_only": tr("一次全局修正", "Global only")}
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.6), layout="constrained", sharey=False)
    for axis, (method, title) in zip(axes, (("swap", tr("替换视觉参照", "Replace references")),
                                           ("vote", tr("修正参照投票", "Correct local votes")))):
        md = doc["methods"][method]
        for ci, cohort in enumerate(("overall", "val", "test")):
            cr = md["cohorts"].get(cohort)
            if not cr:
                continue
            names = md["arm_names"]
            positions = np.arange(len(names)) + (ci - 1) * .19
            vals = [cr["arms"][a]["mean_macro5"] for a in names]
            axis.scatter(vals, positions, color=(BLUE, ORANGE, GRAY)[ci], marker=("o", "s", "^")[ci],
                         label=(tr("六地区合计", "Overall"), tr("原验证", "Historical val"), tr("原测试", "Historical test"))[ci])
        axis.set_yticks(np.arange(len(names)), [labels.get(n, n) for n in names])
        axis.invert_yaxis()
        axis.grid(axis="x", alpha=.25)
        axis.set_title(title)
        axis.set_xlabel(tr("三个种子的平均五类宏 F1", "Five-class macro F1, mean over seeds"))
    axes[0].legend(loc="upper center", bbox_to_anchor=(.5, -.19), ncol=3, fontsize=8)
    args.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out / "memory_comparisons.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.8), layout="constrained", sharex=True)
    for axis, (method, title) in zip(axes, (("swap", tr("替换视觉参照", "Replace references")),
                                           ("vote", tr("修正参照投票", "Correct local votes")))):
        contrasts = doc["methods"][method]["cohorts"]["overall"]["contrasts"]
        names = list(contrasts)
        for i, a in enumerate(names):
            item = contrasts[a]
            ci = item["paired_event_95pct"]
            if ci:
                axis.plot(ci, [i, i], color=GRAY, lw=1.6, marker="|")
            axis.scatter(item["mean_macro5_difference"], i, color=BLUE, s=36, zorder=3)
        axis.axvline(0, color=ORANGE, lw=1, ls="--")
        axis.set_yticks(np.arange(len(names)), [labels.get(n, n) for n in names])
        axis.set_ylim(len(names)-.5, -.5)
        axis.set_title(title)
        axis.set_xlabel(tr("逐轮反馈减对照 · 宏 F1 差值", "Dynamic minus control, macro F1"))
        axis.grid(axis="x", alpha=.25)
    fig.suptitle(tr("六个来源组配对重采样的 95% 区间", "95% intervals from paired resampling of six source groups"))
    fig.savefig(args.out / "memory_paired.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    commands = ap.add_subparsers(dest="mode", required=True)
    summ = commands.add_parser("summarize")
    for name in ("primary-fit", "primary-eval", "secondary-fit", "secondary-eval", "out", "private"):
        summ.add_argument("--" + name, type=Path, required=True)
    for name in ("pool", "eval"):
        summ.add_argument("--" + name, nargs=2, type=Path, required=True, metavar=("MANIFEST", "FEATURES"))
    summ.add_argument("--draws", type=int, default=2000)
    pl = commands.add_parser("plot")
    pl.add_argument("--summary", type=Path, required=True)
    pl.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.mode == "plot":
        plot(args)
    else:
        summarize(args)


if __name__ == "__main__":
    main()
