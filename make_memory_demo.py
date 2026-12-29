"""Build an owner-reviewable four-role sample, or replay its study on a CPU."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from math import isclose
from pathlib import Path

import numpy as np
from PIL import Image

from make_teacher_demo import ANONYMOUS_ID, read_allowed
from memory_data import ROLES, lines_bytes
from memory_encode import ENCODER_ID, PREPROCESS_ID, WEIGHT_SHA, validate_matrix
from memory_loop import LABELS, digest, evaluate, fit, new_directory
import memory_residual


COUNTS = {"pool": 6, "feedback": 3, "gate": 3, "eval": 3}
INSTRUCTIONS = """# 视觉案例库教师复现候选包

本包为数据持有人在本地核对和决定可分享范围而生成。含真实原生建筑裁片与由裁片导出的特征，授权范围应同时覆盖两者。

四份材料继承正式实验的地理划分。pool 每个损伤等级 6 个案例，feedback、gate、eval 各为每类 3 个。75 个案例来自不同原图。清单仅含匿名标识、损伤等级及包内路径。两种机制都从同一组 20 张初始参考图开始，每级 4 张，种子 11。案例替换运行 2 轮，每级每轮最多 1 个换入候选，涵盖每级余下的两张图片。邻域分数校正沿用正式配置运行 8 轮，参考图固定，仅修改分类分数的校正量。

在课程代码仓库根目录、安装了 NumPy 和 Pillow 的 Python 3.11 或以上环境中，可以运行：

```bash
python make_memory_demo.py --replay /path/to/package --out /path/to/new-reference
```

该命令核对包内 SHA-256 校验清单，在 CPU 上独立运行案例替换及投票校正。程序检查两种方法的初始库与初始预测，再与 reference/ 逐项比较候选、接纳决定、继承状态、逐图预测和指标。通过后写入 fit/、eval/、residual-fit/ 和 residual-eval/。若复现不一致，程序报出首个差异的位置。逐图预测和决定须完全相同，浮点量允许 1e-6 的绝对或相对误差。复用包内 CLIP 特征即可核验，无需 GPU 或权重。每级 3 个评估样本，仅用于复核机制。
"""


def pick(records, allowed, count, role):
    eligible = [r for r in records if allowed is None or r["id"] in allowed]
    def key(row):
        return hashlib.sha256(f"visual-teacher-v1/{role}/{row['id']}".encode()).hexdigest()
    pools = {label: sorted((r for r in eligible if r["label"] == label), key=key) for label in LABELS}
    # Assign rare grades first, retaining a separate source image for every crop.
    slots = [label for label in sorted(LABELS, key=lambda c: len({r["tile"] for r in pools[c]}))
             for _ in range(count)]
    owners, selected, sources = {}, {}, Counter()
    def match(i, visited):
        options = sorted(pools[slots[i]], key=lambda r: (r["tile"] in owners, sources[r["event"]]))
        for row in options:
            tile = row["tile"]
            if tile in visited:
                continue
            visited.add(tile)
            if tile not in owners or match(owners[tile], visited):
                if i in selected:
                    sources[selected[i]["event"]] -= 1
                owners[tile], selected[i] = i, row
                sources[row["event"]] += 1
                return True
        return False
    for i in range(len(slots)):
        if not match(i, set()):
            raise ValueError(f"{role}: insufficient eligible crops on distinct source images for five grades")
    return sorted(selected.values(), key=lambda r: r["id"])


def compare_values(expected, actual, location):
    """Compare recorded decisions exactly, allowing small numerical drift in scores."""
    if type(expected) is type(actual):
        if isinstance(expected, dict) and expected.keys() == actual.keys():
            for key, value in expected.items():
                compare_values(value, actual[key], f"{location}.{key}")
            return
        if isinstance(expected, list) and len(expected) == len(actual):
            for i, value in enumerate(expected):
                compare_values(value, actual[i], f"{location}[{i}]")
            return
        if isinstance(expected, float) and isclose(expected, actual, rel_tol=1e-6, abs_tol=1e-6):
            return
        if expected == actual:
            return
    raise ValueError(f"Replay mismatch at {location}: expected {str(expected)[:80]}, got {str(actual)[:80]}")


def compare_reference(expected, actual):
    # File hashes can change with line endings or CPU rounding. Compare the underlying
    # records and input signatures; package-level SHA256SUMS is checked separately.
    provenance = {"script_sha256", "helper_sha256", "rosters_sha256", "rounds_sha256", "frozen_sha256"}
    for fit_folder, eval_folder in (("fit", "eval"), ("residual-fit", "residual-eval")):
        rounds_path = Path(fit_folder) / "rounds.jsonl"
        logs = [[json.loads(line) for line in (base / rounds_path).read_bytes().splitlines()]
                for base in (expected, actual)]
        compare_values(*logs, rounds_path.as_posix())
        for folder, name in ((fit_folder, "development_rosters.json"), (fit_folder, "frozen.json"),
                             (eval_folder, "results.json")):
            path = Path(folder) / name
            records = [json.loads((base / path).read_bytes()) for base in (expected, actual)]
            for record in records:
                for key in provenance:
                    record.pop(key, None)
            compare_values(*records, path.as_posix())
        path = Path(eval_folder) / "predictions.csv"
        rows = []
        for base in (expected, actual):
            with (base / path).open(encoding="utf-8-sig", newline="") as file:
                rows.append(sorted(csv.DictReader(file), key=lambda r: (r["seed"], r["id"])))
        compare_values(*rows, path.as_posix())


def reference(package, out, *, verify_against=None):
    def inputs(role):
        return [package / f"{role}.jsonl", package / f"{role}.npz"]
    with new_directory(out) as stage:
        dev = dict(pool=inputs("pool"), feedback=inputs("feedback"), gate=inputs("gate"), seeds=[11])
        states = fit(argparse.Namespace(**dev, out=stage / "fit", rounds=2, slots=4, candidates=1, margin=.01))
        evaluate(argparse.Namespace(pool=inputs("pool"), eval=inputs("eval"), fit=stage / "fit",
                                    out=stage / "eval", resamples=0))
        corrections = memory_residual.fit(argparse.Namespace(**dev, out=stage / "residual-fit"))
        memory_residual.evaluate(argparse.Namespace(pool=inputs("pool"), eval=inputs("eval"),
                                                  fit=stage / "residual-fit", out=stage / "residual-eval"))
        bank = states["states"]["11"]["initial"][0]
        if bank != corrections["states"]["11"]["bank_ids"]:
            raise ValueError("Two mechanisms have different initial reference images")
        predictions = []
        for folder in ("eval", "residual-eval"):
            with (stage / folder / "predictions.csv").open(encoding="utf8", newline="") as f:
                predictions.append({r["id"]: r["initial"] for r in csv.DictReader(f)})
        if predictions[0] != predictions[1] or len(predictions[0]) != 15:
            raise ValueError("Two mechanisms have different initial predictions")
        if verify_against is not None:
            compare_reference(verify_against, stage)


def export_role(data, features, stage, role, selected, manifest_hash):
    with np.load(features / f"{role}.npz", allow_pickle=False) as z:
        if (str(z["manifest_sha256"]) != manifest_hash or str(z["weight_sha256"]) != WEIGHT_SHA
                or str(z["encoder_id"]) != ENCODER_ID or str(z["preprocess_id"]) != PREPROCESS_ID):
            raise ValueError(f"Unmatched manifest or encoder in {role}")
        ids = [str(x) for x in z["ids"]]
        index = {uid: i for i, uid in enumerate(ids)}
        matrix = z["features"]
        validate_matrix(matrix, len(ids))
        if len(index) != len(ids) or hashlib.sha256(matrix).hexdigest() != str(z["feature_sha256"]):
            raise ValueError(f"Invalid feature signature or duplicate ID in {role}")
        meta = {k: z[k] for k in ("encoder_id", "weight_sha256", "preprocess_id", "pillow_version")}
        subset = np.ascontiguousarray(matrix[[index[r["id"]] for r in selected]])
        hashes = [str(z_hash) for z_hash in z["image_sha256"][[index[r["id"]] for r in selected]]]
    (stage / "images" / role).mkdir(parents=True)
    output = []
    for row, sha in zip(selected, hashes):
        uid = row["id"]
        if not all(ANONYMOUS_ID.fullmatch(row[k]) for k in ("id", "tile", "event")):
            raise ValueError("Expected anonymous identifiers")
        rel = f"images/{role}/{uid}.png"
        if row["image"] != rel:
            raise ValueError("Unexpected crop path")
        blob = (data / rel).read_bytes()
        if hashlib.sha256(blob).hexdigest() != sha:
            raise ValueError(f"Crop/feature checksum mismatch: {uid}")
        with Image.open(io.BytesIO(blob)) as img:
            img.load()
            if img.format != "PNG" or img.mode != "RGB" or img.info or img.getexif():
                raise ValueError("Unexpected crop encoding or metadata")
        (stage / rel).write_bytes(blob)
        output.append({k: row[k] for k in ("id", "tile", "event", "label", "image")})
    raw = lines_bytes(output)
    (stage / f"{role}.jsonl").write_bytes(raw)
    np.savez(stage / f"{role}.npz", **meta, ids=[r["id"] for r in output], features=subset,
             image_sha256=hashes, feature_sha256=hashlib.sha256(subset).hexdigest(),
             manifest_sha256=hashlib.sha256(raw).hexdigest(), trace_json="[]")


def sums(package):
    paths = sorted(package.rglob("*"), key=lambda p: p.relative_to(package).as_posix())
    return "".join(f"{digest(p)}  {p.relative_to(package).as_posix()}\n" for p in paths
                   if p.is_file() and p != package / "SHA256SUMS")


def replay(package, out):
    if out.resolve().is_relative_to(package.resolve()):
        raise ValueError("Use an output directory outside the immutable package")
    if (package / "SHA256SUMS").read_bytes() != sums(package).encode():
        raise ValueError("A package file changed since its checksums were saved")
    reference(package, out, verify_against=package / "reference")


def package(data, features, out, allowed):
    cohort = json.loads((data / "cohort.json").read_bytes())
    all_ids, used_tiles, role_events = set(), set(), {}
    for source in (data, features):
        if out.resolve().is_relative_to(source.resolve()):
            raise ValueError("Use a separate output directory")
    with new_directory(out) as stage:
        for role in ROLES:
            raw = (data / f"{role}.jsonl").read_bytes()
            manifest_hash = hashlib.sha256(raw).hexdigest()
            if manifest_hash != cohort["roles"][role]["manifest_sha256"]:
                raise ValueError(f"Source cohort manifest changed: {role}")
            rows = [json.loads(line) for line in raw.splitlines()]
            ids = {r["id"] for r in rows}
            if len(ids) != len(rows) or all_ids & ids:
                raise ValueError("Duplicate formal cohort ID")
            all_ids.update(ids)
            chosen = pick(rows, allowed, COUNTS[role], role)
            tiles = {r["tile"] for r in chosen}
            if len(tiles) != len(chosen) or tiles & used_tiles:
                raise ValueError("Repeated original image in sample")
            used_tiles.update(tiles)
            role_events[role] = {r["event"] for r in chosen}
            export_role(data, features, stage, role, chosen, manifest_hash)
        if allowed is not None and not allowed.issubset(all_ids):
            raise ValueError("Authorized ID list contains an ID outside the cohort")
        summary = dict(status="pending_owner_review", counts_per_grade=COUNTS,
                       authorized_id_filter=allowed is not None,
                       source_gt_sha256=cohort["gt_sha256"], sources_per_role={r: len(v) for r,v in role_events.items()},
                       source_cohort_sha256=digest(data / "cohort.json"))
        (stage / "demo.json").write_bytes((json.dumps(summary, indent=2) + "\n").encode())
        (stage / "README.md").write_bytes(INSTRUCTIONS.encode())
        reference(stage, stage / "reference")
        (stage / "SHA256SUMS").write_bytes(sums(stage).encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--features", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--allowed-ids", type=Path, help="optional owner-provided list, one anonymous ID per line")
    parser.add_argument("--replay", type=Path, help="verify and re-run an existing pack on CPU")
    args = parser.parse_args()
    if args.replay is not None:
        if any((args.data, args.features, args.allowed_ids)):
            parser.error("--replay is independent of the package-building options")
        replay(args.replay, args.out)
        print("Verified both methods against reference/: round decisions, inherited states, predictions and scores.")
    else:
        if args.data is None or args.features is None:
            parser.error("Specify both --data and --features")
        package(args.data, args.features, args.out, read_allowed(args.allowed_ids))
