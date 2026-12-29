"""Build the anonymized audit from the private fixed-capacity study, after evaluation."""

import argparse
import json
from pathlib import Path

import numpy as np

from audit_memory import START, audit, close, fingerprint, require
import memory_loop as m


def export(data, features, fit, evaluation, summary, out):
    pool, feedback, gate, target = [
        m.load_data((data / f"{role}.jsonl", features / f"{role}.npz"))
        for role in ("pool", "feedback", "gate", "eval")]
    frozen = m.check_freeze(fit, pool, target)
    result = json.loads((evaluation / "results.json").read_bytes())
    require(result["frozen_sha256"] == m.digest(fit / "frozen.json") and
            result["target_signature"] == target.signature and
            result["all_frozen_rounds_overall_macro_f1"] == summary["methods"]["swap"]["overall_rounds"],
            "evaluation does not match the frozen model, target or public curves")
    require(feedback.signature == frozen["signatures"]["feedback"] and
            gate.signature == frozen["signatures"]["gate"], "development features differ")
    records = [json.loads(line) for line in (fit / "rounds.jsonl").read_bytes().splitlines()]
    positions = {s: i for i, s in enumerate(pool.ids)}
    sim_gate = gate.features @ pool.features.T
    sim_feedback = feedback.features @ pool.features.T
    sim_holdout = target.features @ pool.features.T

    def predictions(sim, bank):
        return m.classify(sim, pool.labels, np.array([positions[x] for x in bank]))

    rows = []
    for r in records:
        seed, arm, n = r["seed"], r["arm"], r["round"]
        if n == 1:
            aliases = dict(zip(r["parent_ids"], START, strict=True))
        for grade, panel in enumerate(r["candidate_panel"]):
            for index, item in enumerate(panel):
                aliases[item] = f"R{n}-{grade}-{index}"

        def state(field):
            return fingerprint([aliases[x] for x in r[field]])

        parent = r["parent_ids"]
        ref = np.array([positions[x] for x in r["reference_ids"]])
        old_gate = predictions(sim_gate, parent)
        base = m.matrix(gate.labels, old_gate)
        require(close(m.macro(base), r["parent_gate_macro_f1"]), "unexpected gate parent score")
        proposed = []
        for grade, p in enumerate(r["proposals"]):
            panel = r["candidate_panel"][grade]
            idx = panel.index(p["incoming"])
            actions = m.swaps(sim_feedback, pool.labels, ref, [positions[x] for x in panel],
                              range(4 * grade, 4 * grade + 4), feedback.labels)
            gains = [score - r["reference_feedback_macro_f1"] for score, _, _ in actions]
            require(close(gains[(p["slot"] % 4) * len(panel) + idx], p["reference_feedback_gain"]),
                    "recomputed feedback disagrees with the logged nomination")
            trial = parent.copy()
            trial[p["slot"]] = p["incoming"]
            pred = predictions(sim_gate, trial)
            cm = m.matrix(gate.labels, pred)
            changes = m.transitions(gate.labels, old_gate, pred, gate.ids)
            require(close(m.macro(cm), p["gate_macro_f1"]) and changes == p["gate_changes"],
                    "recomputed gate disagrees with the logged decision")
            # Strict allowlist. Never serialize a source row, a case ID, or an example ID.
            proposed.append(dict(slot=p["slot"], index=idx, feedback_gains=gains, gate_cm=cm.tolist(),
                                 gate_gain=p["gate_gain"], corrected=changes["corrected"],
                                 regressed=changes["regressed"]))
        heldout = m.matrix(target.labels, predictions(sim_holdout, r["next_ids"]))
        best = max(range(5), key=lambda i: proposed[i]["gate_gain"])
        rows.append(dict(seed=seed, arm=arm, round=n, parent=state("parent_ids"),
                         reference=state("reference_ids"), child=state("next_ids"),
                         parent_gate_cm=base.tolist(), proposals=proposed, best=best,
                         accepted=r["accepted"], heldout_cm=heldout.tolist()))
    audit(rows, summary)
    with out.open("x", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "features", "fit", "evaluation", "summary", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    export(args.data, args.features, args.fit, args.evaluation,
           json.loads(args.summary.read_bytes()), args.out)
