"""Prepare the source-separated visual-memory study from the verified December GT."""
import argparse
import hashlib
import itertools
import json
import os
import shutil
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from prepare_private import CLASS, CURRENT_GT, checked_bytes, crop_tile, digest, identifier, lines_bytes


LABELS = tuple(CLASS.values())
CAP = {"pool": 480, "feedback": 240, "gate": 160}
ROLES = (*CAP, "eval")
VERSION = "tornado-visual-memory-cohort-v1"


def rank(*values):
    return identifier(VERSION, *values)


def build_plan(gt, prior):
    """Role selection uses only GT labels and pre-existing source identifiers."""
    cases, by_event, owner = [], defaultdict(Counter), {}
    seen_ids, seen_tiles = set(), set()
    for row in gt:
        part = row["split"]
        if part not in {"train", "val", "test"}:
            raise ValueError("Unknown historical split")
        tile, event = identifier("tile", row["source_id"]), identifier("event", row["site_group"])
        if tile in seen_tiles or owner.setdefault(event, part) != part:
            raise ValueError("Repeated source image or cross-partition source group")
        seen_tiles.add(tile)
        for target in row["targets"]:
            if target["cls"] not in CLASS:
                continue
            uid = identifier("building", row["source_id"], target["shape_index"])
            if uid in seen_ids:
                raise ValueError("Duplicate annotated building ID")
            seen_ids.add(uid)
            label = CLASS[target["cls"]]
            if uid in prior and (tile, event, label, part) != prior[uid][:4]:
                raise ValueError("Prior label or source identity differs from December GT")
            by_event[event][label] += 1
            cases.append(dict(id=uid, tile=tile, event=event, label=label, historical_split=part,
                              prior_trial_sample=uid in prior, row=row, target=target))
    if seen_ids.intersection(prior) != set(prior):
        raise ValueError("An original experiment ID is absent from verified GT")

    train = sorted(e for e in by_event if owner[e] == "train")
    if len(train) != 11 or Counter(owner[e] for e in by_event) != {"train": 11, "val": 3, "test": 3}:
        raise ValueError("Unexpected original geographic partition")
    pairs = sorted(itertools.combinations(train, 2), key=lambda p: rank("gate-pair", *p))
    for gate in pairs:
        gate_n = sum((by_event[e] for e in gate), Counter())
        rest_n = sum((by_event[e] for e in train if e not in gate), Counter())
        if all(gate_n[label] >= 8 and rest_n[label] >= 15 for label in LABELS):
            break
    else:
        raise ValueError("No predeclared pair meets five-class support")

    event_tiles = defaultdict(set)
    for case in cases:
        if case["historical_split"] == "train" and case["event"] not in gate:
            event_tiles[case["event"]].add(case["tile"])
    feedback_tiles = set()
    for event, tiles in event_tiles.items():
        ordered = sorted(tiles, key=lambda t: rank("tile-role", event, t))
        feedback_tiles.update(ordered[2::3])
    by_role = {r: [] for r in ROLES}
    for case in cases:
        if case["historical_split"] != "train":
            role = "eval"
        elif case["event"] in gate:
            role = "gate"
        else:
            role = "feedback" if case["tile"] in feedback_tiles else "pool"
        by_role[role].append(case)
    available = {r: dict(Counter(c["label"] for c in cs)) for r, cs in by_role.items()}
    for role, cap in CAP.items():
        # Cycle through source images before taking a second building of the same class.
        chosen = []
        for label in LABELS:
            by_tile = defaultdict(list)
            for case in by_role[role]:
                if case["label"] == label:
                    by_tile[case["tile"]].append(case)
            tiles = sorted(by_tile, key=lambda t: rank("cap-tile", role, label, t))
            for tile in tiles:
                by_tile[tile].sort(key=lambda c: rank("cap-id", role, label, c["id"]), reverse=True)
            count = 0
            while tiles and count < cap:
                more = []
                for tile in tiles:
                    chosen.append(by_tile[tile].pop())
                    count += 1
                    if count == cap:
                        break
                    if by_tile[tile]:
                        more.append(tile)
                tiles = more
            if count < 4:
                raise ValueError(f"Insufficient samples after source split: {role}/{label}")
        by_role[role] = chosen
    for role in ROLES:
        by_role[role].sort(key=lambda c: c["id"])
    validate_roles(by_role)
    return by_role, available, gate


def validate_roles(by_role):
    for a, b in itertools.combinations(ROLES, 2):
        for key in ("id", "tile", "event"):
            if key == "event" and {a, b} == {"pool", "feedback"}:
                continue
            if {c[key] for c in by_role[a]} & {c[key] for c in by_role[b]}:
                raise ValueError(f"Overlap by {key} in {a} and {b}")


def baseline(path):
    metadata = json.loads((path / "dataset.json").read_bytes())
    if metadata["gt_sha256"] != CURRENT_GT or metadata["status"] != "complete":
        raise ValueError("Incomplete or incompatible prior dataset")
    prior = {}
    for name, part in (("diagnosis", "train"), ("selection", "val"), ("test", "test")):
        blob = checked_bytes(path / f"{name}.jsonl", metadata["splits"][name]["manifest_sha256"])
        for line in blob.splitlines():
            record = json.loads(line)
            uid = record["id"]
            if uid in prior or record["image"] != f"images/{name}/{uid}.png":
                raise ValueError("Invalid prior crop reference")
            prior[uid] = (record["tile"], record["event"], record["label"], part, path / record["image"])
    return prior


def write_assets(role, cases, source_root, prior, stage, workers):
    folder = stage / "images" / role
    folder.mkdir(parents=True)
    groups = defaultdict(list)
    for case in cases:
        groups[case["tile"]].append(case)

    def render(group):
        fresh, hashes = [], []
        for case in group:
            uid = case["id"]
            if uid not in prior:
                fresh.append(case)
                continue
            src = prior[uid][4]
            dst = folder / f"{uid}.png"
            if not src.is_file():
                raise FileNotFoundError(src)
            try:
                os.link(src, dst)
            except OSError:
                shutil.copyfile(src, dst)
            with dst.open("rb") as f:
                hashes.append((uid, hashlib.file_digest(f, "sha256").hexdigest()))
        if fresh:
            rendered = crop_tile(fresh[0]["row"], [c["target"] for c in fresh], source_root, folder, None)
            hashes.extend((r["id"], h) for r, h, _, _ in rendered)
        return hashes

    hashes = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for group in pool.map(render, groups.values()):
            hashes.update(group)
    if hashes.keys() != {c["id"] for c in cases}:
        raise ValueError("Rendered crop IDs differ from the plan")
    return digest(lines_bytes(sorted(hashes.items())))


def serialize(role, cases):
    return [{k: c[k] for k in ("id", "label", "tile", "event", "historical_split", "prior_trial_sample")}
            | {"image": f"images/{role}/{c['id']}.png"} for c in cases]


def describe(cases):
    return dict(n=len(cases), by_label=dict(Counter(c["label"] for c in cases)),
                tiles=len({c["tile"] for c in cases}), events=sorted({c["event"] for c in cases}),
                previously_sampled=sum(c["prior_trial_sample"] for c in cases))


def prepare(gt_file, source_root, previous, out, workers, plan_only=False):
    rows = [json.loads(s) for s in checked_bytes(gt_file, CURRENT_GT).splitlines()]
    prior = baseline(previous)
    by_role, available, gate = build_plan(rows, prior)
    report = dict(version=VERSION, gt_sha256=CURRENT_GT, gate_events=gate, available=available,
                  roles={r: describe(v) for r,v in by_role.items()}, evaluation_strata={},
                  policy=dict(gate_min_per_label=8, other_train_min_per_label=15,
                              feedback_tile_fraction="one per three within each event", cap_per_class=CAP))
    for part in ("val", "test"):
        sub = [c for c in by_role["eval"] if c["historical_split"] == part]
        report["evaluation_strata"][part] = describe(sub)
        report["evaluation_strata"][f"{part}_previously_unsampled"] = describe([c for c in sub if not c["prior_trial_sample"]])
    for role, cases in by_role.items():
        report["roles"][role]["manifest_sha256"] = digest(lines_bytes(serialize(role, cases)))
    if plan_only:
        print(json.dumps(report, indent=2))
        return
    if out.exists():
        raise FileExistsError(f"Use a new cohort directory: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".memory-data-") as tmp:
        stage = Path(tmp) / "cohort"
        for role, cases in by_role.items():
            signature = write_assets(role, cases, source_root, prior, stage, workers)
            (stage / f"{role}.jsonl").write_bytes(lines_bytes(serialize(role, cases)))
            report["roles"][role]["png_list_sha256"] = signature
            print(f"{role}: {len(cases)} buildings ready", flush=True)
        (stage / "cohort.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        stage.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--baseline-data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    prepare(args.gt, args.source_root, args.baseline_data, args.out, args.workers, args.plan_only)
