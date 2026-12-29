"""Replay the 428-building, leave-one-source-out development experiment on CPU.

Use the original diagnosis feature cache or encode the frozen diagnosis.jsonl
with memory_encode.py. No validation or historical test records are used.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from memory_encode import DIM, ENCODER_ID, PREPROCESS_ID, WEIGHT_SHA
from memory_loop import LABELS, digest, macro, matrix, new_directory


DIAGNOSIS_SHA = "59a69c53ac6cbec256f1ded6105e221fed5b8cb4d4f04d25726654a4a2c890f1"
SEEDS = (11, 22, 33)
ARMS = ("random", "frozen_errors", "dynamic_errors")
SLOTS, ROUNDS, MARGIN = 4, 4, 0.01


def load_inputs(manifest, feature_file):
    if digest(manifest) != DIAGNOSIS_SHA:
        raise ValueError("Expected the frozen 428-building diagnosis manifest")
    rows = sorted((json.loads(line) for line in manifest.read_bytes().splitlines()), key=lambda r: r["id"])
    ids = np.array([r["id"] for r in rows])
    event = np.array([r["event"] for r in rows])
    if len(set(ids)) != len(rows) or len(rows) != 428 or len(set(event)) != 11:
        raise ValueError("Expected 428 distinct diagnosis IDs and 11 source groups")
    with np.load(feature_file, allow_pickle=False) as cache:
        cached_ids = [i.decode() if isinstance(i, bytes) else str(i) for i in cache["ids"]]
        if len(cached_ids) != len(rows) or set(cached_ids) != set(ids):
            raise ValueError("Feature IDs must correspond one-to-one with the diagnosis set")
        image_vectors = cache["features"]
        if image_vectors.shape != (len(rows), DIM):
            raise ValueError("Expected one 768-dimensional vector per diagnosis crop")
        if "manifest_sha256" in cache:
            expected = dict(manifest_sha256=DIAGNOSIS_SHA, encoder_id=ENCODER_ID,
                            preprocess_id=PREPROCESS_ID, weight_sha256=WEIGHT_SHA,
                            feature_sha256=hashlib.sha256(image_vectors).hexdigest())
            if any(str(cache[k]) != value for k, value in expected.items()):
                raise ValueError("Cached encoder, crop manifest or vector checksum differs")
        index = {uid: i for i, uid in enumerate(cached_ids)}
        features = np.asarray(image_vectors, dtype=np.float64)[[index[uid] for uid in ids]]
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms <= 0):
        raise ValueError("Expected finite, nonzero feature vectors")
    features /= norms
    y = np.array([LABELS.index(r["label"]) for r in rows])
    tile = np.array([r["tile"] for r in rows])
    return ids, y, tile, event, features @ features.T


def partition(event, y, hold):
    groups = sorted(set(event))
    start = groups.index(hold)
    order = [groups[(start + i) % len(groups)] for i in range(1, len(groups))]
    for count in (2, 1):
        for i in range(len(order)):
            gate_groups = [order[(i + k) % len(order)] for k in range(count)]
            gate = np.flatnonzero(np.isin(event, gate_groups))
            source = np.flatnonzero((event != hold) & ~np.isin(event, gate_groups))
            if len(set(y[gate])) == len(set(y[source])) == len(LABELS):
                return gate, source, gate_groups
    raise ValueError("Original diagnosis cohort must have a class-complete gate and source in each fold")


def predictions(sim, bank, query, y, tile, hide_same_tile=False):
    ordered = np.sort(bank)
    scores = sim[np.ix_(query, ordered)].copy()
    if hide_same_tile:
        scores[tile[query, None] == tile[ordered][None, :]] = -np.inf
        if not np.isfinite(scores).any(axis=1).all():
            raise ValueError("A diagnosis crop has no reference from another source image")
    return y[ordered[scores.argmax(axis=1)]]


def replace(bank, incoming, label, sim, y):
    current = bank[y[bank] == label]
    pairwise = sim[np.ix_(current, current)].copy()
    np.fill_diagonal(pairwise, -np.inf)
    redundant = current[pairwise.max(axis=1).argmax()]
    return np.sort(np.append(bank[bank != redundant], incoming))


def run_arm(mode, bank, source, gate, held, y, sim, tile, ids, seed, fold):
    initial = predictions(sim, bank, source, y, tile, hide_same_tile=True)
    frozen_errors = source[initial != y[source]]
    def gate_score(candidate):
        return float(macro(matrix(y[gate], predictions(sim, candidate, gate, y, tile))))
    incumbent = gate_score(bank)
    trace = []
    for round_no in range(1, ROUNDS + 1):
        eligible = frozen_errors
        if mode == "dynamic_errors":
            current = predictions(sim, bank, source, y, tile, hide_same_tile=True)
            eligible = source[current != y[source]]
        elif mode == "random":
            eligible = source
        choices, proposals = [], []
        for label, name in enumerate(LABELS):
            pool = np.setdiff1d(eligible[y[eligible] == label], bank)
            candidate = bank
            if len(pool):
                if mode == "random":
                    rng = np.random.default_rng([seed, fold, round_no, label, 1])
                    incoming = rng.choice(pool)
                else:
                    # Choose the actual crop most similar to the other eligible errors of its grade.
                    incoming = pool[sim[np.ix_(pool, pool)].mean(axis=1).argmax()]
                candidate = replace(bank, incoming, label, sim, y)
            f1 = gate_score(candidate)
            choices.append(candidate)
            proposals.append(dict(label=name, gate=f1, added=ids[np.setdiff1d(candidate, bank)].tolist(),
                                  removed=ids[np.setdiff1d(bank, candidate)].tolist()))
        winner = int(np.argmax([p["gate"] for p in proposals]))
        best = proposals[winner]["gate"]
        accepted = best - incumbent >= MARGIN - 1e-12
        trace.append(dict(round=round_no, parent_ids=ids[bank].tolist(), parent_gate=incumbent,
                          proposals=proposals, accepted=accepted, winner_label=LABELS[winner] if accepted else None))
        if accepted:
            bank, incumbent = choices[winner], best
    return predictions(sim, bank, held, y, tile), trace


def replay(manifest, feature_file, out):
    ids, y, tile, event, sim = load_inputs(manifest, feature_file)
    journal, scores, rows = [], {}, []
    for seed in SEEDS:
        preds = {name: np.full(len(y), -1, dtype=int) for name in ("r0", *ARMS)}
        counts = {name: [0] * ROUNDS for name in ARMS}
        for fold, hold in enumerate(sorted(set(event))):
            held = np.flatnonzero(event == hold)
            gate, source, gate_groups = partition(event, y, hold)
            for left, right in ((source, gate), (source, held), (gate, held)):
                if set(tile[left]) & set(tile[right]):
                    raise ValueError("Source image crosses fold roles")
            origin = []
            for label in range(len(LABELS)):
                pool = source[y[source] == label]
                rng = np.random.default_rng([seed, fold, label, 0])
                origin.extend(rng.choice(pool, size=min(SLOTS, len(pool)), replace=False).tolist())
            origin = np.array(sorted(origin))
            preds["r0"][held] = predictions(sim, origin, held, y, tile)
            for arm in ARMS:
                preds[arm][held], trace = run_arm(arm, origin, source, gate, held, y, sim, tile, ids, seed, fold)
                journal.append(dict(seed=seed, held_out=hold, gate_groups=gate_groups, mode=arm,
                                    test_n=len(held), source_n=len(source), gate_n=len(gate), trace=trace))
                for i, r in enumerate(trace):
                    counts[arm][i] += r["accepted"]
        if any((vector < 0).any() for vector in preds.values()):
            raise ValueError("Incomplete out-of-fold predictions")
        scores[str(seed)] = dict(n=len(y), f1={k: float(macro(matrix(y, v))) for k, v in preds.items()},
                                 accepted_by_round=counts)
        for i, uid in enumerate(ids):
            rows.append(dict(seed=seed, id=uid, event=event[i], truth=LABELS[y[i]],
                             **{name: LABELS[values[i]] for name, values in preds.items()}))
    report = dict(manifest_sha256=digest(manifest), feature_file_sha256=digest(feature_file),
                  script_sha256=digest(Path(__file__)), scores=scores)
    with new_directory(out) as stage:
        (stage / "scores.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        (stage / "trace.json").write_text(json.dumps(journal), encoding="utf8")
        with (stage / "predictions.csv").open("w", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = replay(args.manifest, args.features, args.out)
    print(json.dumps(result["scores"], indent=2))
