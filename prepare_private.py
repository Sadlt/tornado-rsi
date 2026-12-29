"""Prepare native-resolution RGB building crops from the frozen private tornado cohort."""

import argparse
import hashlib
import io
import json
import math
import random
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

from PIL import Image


OLD_GT = "1e21d4d3f8f0c90b55f24f8ce1dc412603354602fa59c2f3743a953abe6121c0"
UPDATE = "2979cd99c94d0a0b22392c36596ce58c3ae676758e537c669d0882deff1262b6"
CURRENT_GT = "0a713cf7aad420d124a1c59c88d0d80871d3904734fce69117fac65769ea2453"
CLASS = {0: "EF0", 2: "EF1", 3: "EF2", 4: "EF3", 5: "undamaged"}
PARTS = (("train", "diagnosis", 96), ("val", "selection", 40), ("test", "test", None))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checked_bytes(path, expected):
    data = path.read_bytes()
    if digest(data) != expected:
        raise ValueError(f"Input checksum mismatch for {path.name}")
    return data


def lines_bytes(records):
    return "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in records).encode()


def identifier(*parts):
    return digest(json.dumps(parts, ensure_ascii=False).encode())[:24]


def class_id(label):
    parts = [s.strip() for s in label.replace("；", ";").split(";")]
    if parts[0] != "建筑":
        return None
    level = parts[1]
    if level == "Wall_EF1" or (level == "EF1" and "围墙" in ";".join(parts[2:])):
        return 1
    return {"无": 5, "Undamaged": 5, "EF0": 0, "EF1": 2, "EF2": 3, "EF3": 4}[level]


def apply_review(record, update, review_path):
    if record["json_sha256"] != update["old_hash"]:
        raise ValueError("Frozen annotation disagrees with the release's starting hash")
    doc = json.loads(checked_bytes(review_path, update["reviewed_hash"]))
    width, height = record["width"], record["height"]
    if (width, height) != (doc["imageWidth"], doc["imageHeight"]):
        raise ValueError("Annotation dimensions changed")
    for fix in update["label_adjustments"]:
        shape = doc["shapes"][fix["index"]]
        if shape["label"] != fix["before"]:
            raise ValueError("Annotation correction does not match the reviewed label")
        shape["label"] = fix["after"]
    targets = []
    for idx, shape in enumerate(doc["shapes"]):
        cid = class_id(shape["label"])
        if cid is None:
            continue
        xs, ys = zip(*shape["points"])
        l, t, r, b = min(xs), min(ys), max(xs), max(ys)
        if (not all(map(math.isfinite, (l, t, r, b))) or l < -1e-6 or t < -1e-6
                or r > width + 1e-6 or b > height + 1e-6 or r <= l or b <= t):
            raise ValueError("Invalid reviewed bounding box")
        targets.append(dict(shape_index=idx, cls=cid, bbox=[max(0, l), max(0, t),
                            min(width, r), min(height, b)], raw_label=shape["label"]))
    return {**record, "json_sha256": update["new_hash"], "targets": targets}


def load_cohort(args):
    if args.gt:
        return [json.loads(s) for s in checked_bytes(args.gt, CURRENT_GT).splitlines()], {}
    rows = [json.loads(s) for s in checked_bytes(args.frozen_gt, OLD_GT).splitlines()]
    releases = json.loads(checked_bytes(args.updates, UPDATE))["files"]
    by_image = {u["image"]: u for u in releases}
    review_files = {}
    for region in {u["region"] for u in releases}:
        for path in sorted((args.review_root / region).rglob("*.json")):
            key = region, path.name
            if key in review_files:
                raise ValueError("Ambiguous annotation basename inside a review region")
            review_files[key] = path
    for index, record in enumerate(rows):
        u = by_image.get(record["source_image"])
        if u:
            rows[index] = apply_review(record, u, review_files[(u["region"], Path(u["json"]).name)])
    if digest(lines_bytes(rows)) != CURRENT_GT:
        raise ValueError("Reconstructed GT differs from the published December cohort")
    return rows, {u["image"]: u["image_hash"] for u in releases}


def sample_targets(rows, part, limit, seed):
    by_label = {label: defaultdict(list) for label in CLASS.values()}
    for row in rows:
        if row["split"] == part:
            for target in row["targets"]:
                if target["cls"] in CLASS:
                    by_label[CLASS[target["cls"]]][row["source_id"]].append(target)
    selected = defaultdict(list)
    totals = {}
    for label, groups in by_label.items():
        totals[label] = sum(map(len, groups.values()))
        rng = random.Random(f"private-v1/{seed}/{part}/{label}")
        tiles = sorted(groups)
        rng.shuffle(tiles)
        for tile in tiles:
            groups[tile].sort(key=lambda t: t["shape_index"])
            rng.shuffle(groups[tile])
        n = 0
        while tiles and (limit is None or n < limit):
            remaining = []
            for tile in tiles:
                selected[tile].append(groups[tile].pop())
                n += 1
                if limit is not None and n == limit:
                    break
                if groups[tile]:
                    remaining.append(tile)
            tiles = remaining
    return selected, totals


def crop_tile(row, targets, source_root, out, image_hash):
    path = source_root / row["source_image"]
    tile = identifier("tile", row["source_id"])
    event = identifier("event", row["site_group"])
    with path.open("rb") as handle:
        if image_hash and hashlib.file_digest(handle, "sha256").hexdigest() != image_hash:
            raise ValueError(f"Reviewed source image changed for anonymous tile {tile}")
        handle.seek(0)
        with Image.open(handle) as source:
            if source.size != (row["width"], row["height"]):
                raise ValueError(f"Image dimensions disagree for anonymous tile {tile}")
            native = source.convert("RGB")
    samples = []
    with native:
        for target in targets:
            x1, y1, x2, y2 = target["bbox"]
            dx, dy = (x2 - x1) * .1, (y2 - y1) * .1
            box = (max(0, math.floor(x1 - dx)), max(0, math.floor(y1 - dy)),
                   min(native.width, math.ceil(x2 + dx)), min(native.height, math.ceil(y2 + dy)))
            item_id = identifier("building", row["source_id"], target["shape_index"])
            image_path = out / f"{item_id}.png"
            with native.crop(box) as crop:
                crop.info.clear()
                data = io.BytesIO()
                crop.save(data, format="PNG", compress_level=1)
                blob = data.getvalue()
                image_path.write_bytes(blob)
                sides = sorted(crop.size)
            sample = {"id": item_id, "image": f"images/{out.name}/{image_path.name}",
                      "label": CLASS[target["cls"]], "tile": tile, "event": event}
            samples.append((sample, digest(blob), len(blob), sides))
    return samples


def prepare_split(rows, source_root, hashes, stage, output, part, name, limit, seed, workers):
    selected, totals = sample_targets(rows, part, limit, seed)
    source_rows = [r for r in rows if r["split"] == part and r["source_id"] in selected]
    directory = stage / name
    directory.mkdir()
    def render(row):
        return crop_tile(row, selected[row["source_id"]], source_root, directory,
                         hashes.get(row["source_image"]))
    samples = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for block in pool.map(render, source_rows):
            samples.extend(block)
    samples.sort(key=lambda s: s[0]["id"])
    records = [s[0] for s in samples]
    if len({r["id"] for r in records}) != len(records):
        raise ValueError("Duplicate crop ID")
    random.Random(f"private-v1/{seed}/{name}/order").shuffle(records)
    manifest = lines_bytes(records)
    report = dict(count=len(records), available=totals, sampled=dict(Counter(r["label"] for r in records)),
                  tiles=len(selected), events=len({r["event"] for r in records}),
                  png_bytes=sum(s[2] for s in samples), manifest_sha256=digest(manifest),
                  png_list_sha256=digest(lines_bytes([[s[0]["id"], s[1]] for s in samples])),
                  median_crop_short_px=median(s[3][0] for s in samples),
                  median_crop_long_px=median(s[3][1] for s in samples))
    manifest_path = stage / f"{name}.jsonl"
    manifest_path.write_bytes(manifest)
    # Publish the manifest only after every image for this split is available.
    directory.rename(output / "images" / name)
    manifest_path.rename(output / manifest_path.name)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True, help="private root of the original image tree")
    parser.add_argument("--gt", type=Path, help="official, December-updated gt.jsonl")
    parser.add_argument("--frozen-gt", type=Path, help="October frozen gt.jsonl for the reconstruction route")
    parser.add_argument("--updates", type=Path, help="December release manifest for the reconstruction route")
    parser.add_argument("--review-root", type=Path, help="region directories containing reviewed LabelMe JSONs")
    parser.add_argument("--output", type=Path, default=Path("data_private"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    fallback = (args.frozen_gt, args.updates, args.review_root)
    if (args.gt and any(fallback)) or (not args.gt and not all(fallback)) or args.workers < 1:
        parser.error("Use --gt or all three reconstruction inputs, and at least one worker")
    output = args.output.resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("Use a new or empty output directory")
    rows, hashes = load_cohort(args)
    print("Verified full published GT snapshot", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=True)
    (output / "images").mkdir()
    report = {"status": "complete", "gt_sha256": CURRENT_GT, "seed": args.seed,
              "expand_each_side": .1, "format": "native RGB PNG", "splits": {}}
    with tempfile.TemporaryDirectory(dir=output, prefix=".building-") as tmp:
        stage = Path(tmp)
        for part, name, limit in PARTS:
            stats = prepare_split(rows, args.source_root, hashes, stage, output, part, name,
                                  limit, args.seed, args.workers)
            report["splits"][name] = stats
            print(f"{name}: {stats['count']} crops from {stats['tiles']} source images", flush=True)
        (stage / "dataset.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        (stage / "dataset.json").rename(output / "dataset.json")


if __name__ == "__main__":
    main()
