"""Pick a 45-crop, local review copy from the completed private dataset."""

import argparse
import hashlib
import io
import json
import random
import re
import tempfile
from collections import Counter
from pathlib import Path

from PIL import Image

from run_loop import LABELS, read_manifest


SPLITS = ("diagnosis", "selection", "test")
ANONYMOUS_ID = re.compile(r"[0-9a-f]{24}")
COUNT = 3
EXPLANATION = """# 课程演示裁片候选包

此目录供数据持有人在本机审核。匿名编号用于关联清单，图像仍保留真实场景。是否可以向教师提供这些裁片，取决于数据持有人对相应样本的授权。

诊断、选优、测试各含 15 栋建筑，每个等级各 3 栋。分区继承自正式数据。裁片保留原始 RGB 像素，文件未重新压缩或缩放。每份 JSONL 含匿名样本、原图及来源组编号、相对图片路径和人工等级。SHA256SUMS 提供各文件校验值。

本包用于在小样本上运行和检查闭环，每类 3 个测试实例不足以估计正式模型性能。将本目录作为 run_loop.py 的 --data，分别运行同一种子和配置的 feedback、blind，再向 evaluate.py 的 --data 传本目录并用 --runs 指向这两次演示运行。
"""


def read_allowed(path):
    if not path:
        return None
    entries = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines()
               if line.strip() and not line.lstrip().startswith("#")]
    if not entries or not all(ANONYMOUS_ID.fullmatch(item) for item in entries):
        raise ValueError("The allowlist must contain one anonymous 24-digit lowercase hex ID per line")
    return set(entries)


def choose(rows, allowed, seed, split):
    pools = {label: [] for label in LABELS}
    for row in rows:
        if allowed is None or row["id"] in allowed:
            pools[row["label"]].append(row)
    result = []
    tile_counts = Counter()
    # Allocate the classes with the fewest distinct sources first.
    for label in sorted(LABELS, key=lambda k: len({r["tile"] for r in pools[k]})):
        pool = sorted(pools[label], key=lambda row: row["id"])
        if len(pool) < COUNT:
            raise ValueError(f"{split}/{label}: need {COUNT} eligible crops, found {len(pool)}")
        random.Random(f"teacher-demo-v1/{seed}/{split}/{label}").shuffle(pool)
        class_tiles = Counter()
        for _ in range(COUNT):
            index = min(range(len(pool)), key=lambda i: (
                tile_counts[pool[i]["tile"]], class_tiles[pool[i]["tile"]]
            ))
            row = pool.pop(index)
            result.append(row)
            tile_counts[row["tile"]] += 1
            class_tiles[row["tile"]] += 1
    random.Random(f"teacher-demo-v1/{seed}/{split}/order").shuffle(result)
    return result


def package(data, output, seed, allowlist):
    metadata = json.loads((data / "dataset.json").read_bytes())
    if metadata["status"] != "complete":
        raise ValueError("The source dataset must be complete")
    allowed = read_allowed(allowlist)
    output = output.resolve()
    if output.exists():
        raise FileExistsError("Use a new output directory")
    if output.is_relative_to(data.resolve()):
        raise ValueError("Keep the candidate copy outside the formal dataset")
    output.parent.mkdir(parents=True, exist_ok=True)
    all_ids = set()
    seen = {key: set() for key in ("id", "tile", "event")}
    with tempfile.TemporaryDirectory(dir=output.parent, prefix="teacher_data_stage-") as tmp:
        stage = Path(tmp) / "package"
        for split in SPLITS:
            source_rows, manifest_hash = read_manifest(data, f"{split}.jsonl")
            if manifest_hash != metadata["splits"][split]["manifest_sha256"]:
                raise ValueError(f"Source manifest checksum differs for {split}")
            all_ids.update(row["id"] for row in source_rows)
            chosen = choose(source_rows, allowed, seed, split)
            for key, seen_values in seen.items():
                values = {row[key] for row in chosen}
                if any(not ANONYMOUS_ID.fullmatch(v) for v in values) or values & seen_values:
                    raise ValueError(f"Invalid or overlapping anonymous {key} values in {split}")
                seen_values.update(values)
            (stage / "images" / split).mkdir(parents=True)
            records = []
            for row in chosen:
                rel = f"images/{split}/{row['id']}.png"
                blob = (data / row["image"]).read_bytes()
                with Image.open(io.BytesIO(blob)) as image:
                    if image.format != "PNG" or image.mode != "RGB":
                        raise ValueError("Expected a native RGB PNG")
                    image.load()  # Also inspect ancillary metadata after the IDAT chunks.
                    if image.info or image.getexif():
                        raise ValueError("Unexpected metadata on a selected crop")
                (stage / rel).write_bytes(blob)
                records.append({k: row[k] for k in ("id", "label", "tile", "event")} | {"image": rel})
            (stage / f"{split}.jsonl").write_bytes(b"".join(
                (json.dumps(r, ensure_ascii=False) + "\n").encode() for r in records
            ))
        if allowed and not allowed.issubset(all_ids):
            raise ValueError("The allowlist contains IDs absent from the private cohort")
        (stage / "README.md").write_bytes(EXPLANATION.encode())
        summary = dict(status="pending_owner_review", seed=seed, per_class_per_split=COUNT,
                       source_gt_sha256=metadata["gt_sha256"], allowed_ids_filter=allowlist is not None)
        (stage / "demo.json").write_bytes((json.dumps(summary, indent=2) + "\n").encode())
        sums = [
            f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(stage).as_posix()}\n"
            for p in sorted(stage.rglob("*")) if p.is_file()
        ]
        (stage / "SHA256SUMS").write_bytes("".join(sums).encode())
        stage.rename(output)
    print(f"Prepared {len(SPLITS) * len(LABELS) * COUNT} local candidate crops in {output.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data_private"))
    parser.add_argument("--out", type=Path, default=Path("teacher_data_pending"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allowed-ids", type=Path, help="optional file of owner-supplied anonymous sample IDs")
    args = parser.parse_args()
    package(args.data, args.out, args.seed, args.allowed_ids)
