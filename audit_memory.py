"""Audit the published swap decisions and aggregate scores with only Python's stdlib."""

import argparse
import hashlib
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean


PUBLIC = Path(__file__).resolve().parent / "docs" / "memory_results"
GRADES = ["undamaged", "EF0", "EF1", "EF2", "EF3"]
GATE = [160, 160, 160, 112, 14]
HOLDOUT = [7681, 2821, 397, 146, 29]
SEEDS = (11, 22, 33)
ARMS = ("random", "frozen", "dynamic")
START = [f"R0-{i}" for i in range(20)]


def fingerprint(bank):
    return hashlib.sha256(",".join(bank).encode("ascii")).hexdigest()


def require(ok, what):
    if not ok:
        raise ValueError(what)


def close(a, b):
    return isclose(a, b, rel_tol=0, abs_tol=1e-12)


def score(cm, support):
    """Rows = true labels, columns = predictions. All five grades have support here."""
    require(len(cm) == 5 and all(len(row) == 5 and all(type(x) is int and x >= 0 for x in row)
                                 for row in cm), "invalid confusion matrix")
    require(list(map(sum, cm)) == support, "wrong grade counts")
    return mean(2 * cm[i][i] / (support[i] + sum(col)) for i, col in enumerate(zip(*cm)))


def audit(rows, summary, details=False):
    require(summary["labels"] == GRADES, "unexpected grade order")
    study = summary["methods"]["swap"]
    expected = [(seed, arm, n) for seed in SEEDS for arm in ARMS for n in range(1, 9)]
    require([(r["seed"], r["arm"], r["round"]) for r in rows] == expected,
            "expected 72 ordered rounds: 3 seeds x 3 arms x 8 rounds")
    total, better, worse, different = 0, 0, 0, 0
    panels, frozen_moves, gates, outcomes = {}, {}, {}, {}
    feedback, trial_scores = {}, {}
    for row in rows:
        seed, arm, n = row["seed"], row["arm"], row["round"]
        key = f"{seed} {arm} R{n}"
        curve = study["overall_rounds"][str(seed)][arm]
        metrics = study["cohorts"]["overall"]["arms"]
        if n == 1:
            bank = START.copy()
            count = 0
            origin = metrics["initial"]["by_seed"][str(seed)]["confusion"]
            require(close(score(origin, HOLDOUT), curve[0]), key + " initial score")
            outcomes[seed, fingerprint(bank)] = origin
        parent = fingerprint(bank)
        ref = fingerprint(START) if arm == "frozen" else parent
        require(row["parent"] == parent and row["reference"] == ref, key + " inherited state")
        base = row["parent_gate_cm"]
        require(base == gates.setdefault((seed, parent), base), key + " parent gate matrix")
        base_f1 = score(base, GATE)
        candidates = row["proposals"]
        require(len(candidates) == 5, key + " proposal count")
        values = []
        for grade, proposal in enumerate(candidates):
            gains = proposal["feedback_gains"]
            width, rem = divmod(len(gains), 4)
            require(not rem and 1 <= width <= 16 and all(isfinite(x) and abs(x) <= 1 for x in gains),
                    key + " feedback panel")
            panel = (seed, n, grade)
            require(panels.setdefault(panel, width) == width, key + " unequal budgets")
            require(feedback.setdefault((panel, ref), gains) == gains, key + " feedback for same reference")
            slot, index = proposal["slot"], proposal["index"]
            require(type(slot) is int and type(index) is int and slot // 4 == grade and 0 <= index < width,
                    key + " slot or candidate")
            action = (slot % 4) * width + index
            if arm != "random":
                require(action == gains.index(max(gains)), key + " feedback ranking")
            if arm == "frozen":
                frozen_moves[panel] = (slot, index)
            elif arm == "dynamic":
                different += (slot, index) != frozen_moves[panel]
            gate = proposal["gate_cm"]
            trial = (panel, parent, slot, index)
            require(trial_scores.setdefault(trial, gate) == gate, key + " same trial, different scores")
            values.append(score(gate, GATE) - base_f1)
            require(all(type(proposal[k]) is int and 0 <= proposal[k] <= sum(GATE)
                        for k in ("corrected", "regressed")), key + " invalid transition count")
            require(sum(gate[i][i] - base[i][i] for i in range(5)) ==
                    proposal["corrected"] - proposal["regressed"], key + " gate transitions")
        # Use logged double-precision gains for exact ties after checking each against counts.
        gains = [p["gate_gain"] for p in candidates]
        require(all(close(a, b) for a, b in zip(gains, values)), key + " gate gain")
        winner = gains.index(max(gains))
        chosen = candidates[winner]
        accepted = gains[winner] >= .01 - 1e-12
        require(row["accepted"] is accepted and row["best"] == winner, key + " gate decision")
        if accepted:
            bank[chosen["slot"]] = f"R{n}-{winner}-{chosen['index']}"
            count += 1
        child = fingerprint(bank)
        require(child == row["child"], key + " child state")
        after = chosen["gate_cm"] if accepted else base
        require(gates.setdefault((seed, child), after) == after, key + " gate inheritance")
        # Never consult held-out results until after the decision.
        cm = row["heldout_cm"]
        require(outcomes.setdefault((seed, child), cm) == cm, key + " held-out inheritance")
        f1 = score(cm, HOLDOUT)
        require(close(f1, curve[n]), key + " held-out score")
        if n == 8:
            require(cm == metrics[arm]["by_seed"][str(seed)]["confusion"], key + " final matrix")
            require(count == study["accepted"][arm][str(seed)]["accepted"], key + " accepted count")
        if arm == "dynamic" and accepted:
            total += 1
            better += f1 > curve[n-1] + 1e-12
            worse += f1 < curve[n-1] - 1e-12
        if details:
            print(f"{key:14} {parent[:8]} -> {child[:8]} {GRADES[winner]:9} "
                  f"gate {gains[winner]:+.5f} {'accept' if accepted else 'reject'}  held-out {f1:.5f}")
    for name, metrics in study["cohorts"]["overall"]["arms"].items():
        scores = [score(metrics["by_seed"][str(seed)]["confusion"], HOLDOUT) for seed in SEEDS]
        require(close(mean(scores), metrics["mean_macro5"]), name + " average")
    return total, better, worse, different


def example(rows):
    """The paired EF1 nominations in the paper. Display one-based case numbers."""
    pair = {r["arm"]: r for r in rows if r["seed"] == 33 and r["round"] == 4}
    a, b = pair["frozen"], pair["dynamic"]
    require(a["parent"] == b["parent"] and a["best"] == b["best"] == 2, "example parent or grade")
    p, q = a["proposals"][2], b["proposals"][2]
    width = len(p["feedback_gains"]) // 4
    for item in (p, q):
        offset = (item["slot"] % 4) * width + item["index"]
        print(f"33 R4 EF1 slot {item['slot'] % 4 + 1}, case {item['index'] + 1}: "
              f"feedback R0 {p['feedback_gains'][offset]:+.4f}, R3 {q['feedback_gains'][offset]:+.4f}, "
              f"gate {item['gate_gain']:+.4f}, corrected {item['corrected']}, regressed {item['regressed']}")


def report(summary):
    for method, arm in [("swap", "initial"), ("swap", "random"), ("swap", "frozen"),
                        ("swap", "dynamic"), ("vote", "global_only"), ("vote", "dynamic")]:
        metrics = summary["methods"][method]["cohorts"]["overall"]["arms"][arm]
        cms = [metrics["by_seed"][str(s)]["confusion"] for s in SEEDS]
        avg = mean(score(cm, HOLDOUT) for cm in cms)
        require(close(avg, metrics["mean_macro5"]), arm + " mean")
        hits = sum(sum(row[3:]) for cm in cms for row in cm[3:])
        flagged = sum(sum(row[3:]) for cm in cms for row in cm)
        print(f"{method}/{arm:12} macro-F1 {avg:.5f}  EF3 correct {[cm[4][4] for cm in cms]}"
              f"  EF2+ hits {hits}/525  flagged {flagged}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--details", action="store_true", help="show all five-grade gate decisions")
    args = parser.parse_args()
    data = json.loads((PUBLIC / "summary.json").read_bytes())
    trace = [json.loads(line) for line in (PUBLIC / "swap_rounds.jsonl").read_bytes().splitlines()]
    accepted, up, down, changed = audit(trace, data, args.details)
    print(f"Verified 72 rounds, 360 proposals. Dynamic vs frozen nominations differ in {changed}/120.")
    print(f"Dynamic accepted {accepted}/24. Held-out macro-F1 rose {up} times and fell {down} times.")
    if args.details:
        example(trace)
    report(data)
