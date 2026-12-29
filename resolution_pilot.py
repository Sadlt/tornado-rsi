"""Measure paired resolution effects on private single-building diagnosis crops."""

import argparse
import hashlib
import json
import os
import random
import shutil
from bisect import bisect_left
from collections import Counter, defaultdict
from importlib import metadata
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from PIL import Image

from model_backend import IMAGE_SIZES
from run_loop import INITIAL_RULE, LABELS, read_manifest, score, write_json, write_text


FOCUS = ("undamaged", "EF0")
DEFAULT_FOCUS_N = 48
DEFAULT_OTHER_N = 16
NATIVE_BANDS = ("le_448", "449_to_672", "673_to_896", "gt_896")


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inference_protocol(backend, model_id):
    import model_backend

    versions = {}
    for name in ("torch", "torchvision", "transformers", "Pillow"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    revision = getattr(backend, "revision", None)
    weights = {"revision": revision}
    # A copied snapshot may have lost its Hub metadata. Match actual weight bytes
    # across independent runs in that case instead of trusting a directory name.
    if not revision and Path(model_id).is_dir():
        model_dir = Path(model_id)
        files = sorted(p for p in model_dir.iterdir() if p.is_file() and
                       (p.suffix in (".safetensors", ".json", ".txt", ".jinja") or
                        p.name.startswith("pytorch_model") and p.suffix == ".bin"))
        if not any(p.suffix in (".safetensors", ".bin") for p in files):
            raise ValueError("Missing model weights in the local snapshot")
        weights["snapshot_files"] = {p.name: file_sha256(p) for p in files}
    backend_source = Path(model_backend.__file__).read_text(encoding="utf-8")
    return {
        "protocol_version": 1, "weights": weights, "libraries": versions,
        "model_backend_sha256": hashlib.sha256(backend_source.encode()).hexdigest(),
        "classifier_prompt_sha256": hashlib.sha256(model_backend.CLASSIFY.encode()).hexdigest(),
        "decoding": {"sampling": False, "max_new_tokens": 8}, "labels": list(LABELS),
    }


def select_sample(rows, focus_n, other_n, seed):
    """Rotate through events and tiles within each class before resampling a tile."""
    sample = []
    for label in LABELS:
        rng = random.Random(f"{seed}/{label}")
        groups = defaultdict(lambda: defaultdict(list))
        for row in rows:
            if row["label"] == label:
                groups[row["event"]][row["tile"]].append(row)
        if not groups:
            raise ValueError(f"No diagnosis examples of class {label}")
        event_order = sorted(groups)
        rng.shuffle(event_order)
        tile_orders = {}
        for event in event_order:
            tiles = sorted(groups[event])
            rng.shuffle(tiles)
            tile_orders[event] = tiles
            for tile in sorted(tiles):
                pool = groups[event][tile]
                pool.sort(key=lambda row: row["id"])
                rng.shuffle(pool)
        remaining = focus_n if label in FOCUS else other_n
        while remaining and event_order:
            for event in event_order.copy():
                tiles = tile_orders[event]
                tile = tiles.pop()
                pool = groups[event][tile]
                sample.append(pool.pop())
                remaining -= 1
                if pool:
                    tiles.insert(0, tile)
                if not tiles:
                    event_order.remove(event)
                if not remaining:
                    break
    random.Random(f"{seed}/order").shuffle(sample)
    return sample


def sample_records(data, rows):
    records = []
    for row in rows:
        path = data / row["image"]
        with Image.open(path) as image:
            width, height = image.size
        records.append({
            **{key: row[key] for key in ("id", "image", "label", "tile", "event")},
            "native_width": width, "native_height": height,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        })
    return records


def focus_rates(metrics):
    rates = {}
    for actual, predicted in (FOCUS, FOCUS[::-1]):
        row = metrics["confusion"][actual]
        n = sum(row.values())
        rates[f"{actual}_to_{predicted}"] = {
            "count": row[predicted], "n_true": n, "rate": row[predicted] / n,
        }
    return rates


def native_band(long_edge):
    return NATIVE_BANDS[bisect_left((448, 672, 896), long_edge)]


def compare(sample, first, second, path):
    categories = ("n_true", "stayed_correct", "correct_to_wrong", "wrong_to_correct",
                  "wrong_to_different_wrong", "stayed_same_wrong")
    by_label = {label: dict.fromkeys(categories, 0) for label in LABELS}
    band_fields = ("n_true", "before_wrong", "before_correct", "wrong_to_correct", "correct_to_wrong")
    bands = {band: {group: dict.fromkeys(band_fields, 0) for group in ("overall", *FOCUS)}
             for band in NATIVE_BANDS}
    with path.open("x", encoding="utf-8") as handle:
        for row, a, b in zip(sample, first, second, strict=True):
            label = row["label"]
            if a == label:
                change = "stayed_correct" if b == label else "correct_to_wrong"
            elif b == label:
                change = "wrong_to_correct"
            else:
                change = "wrong_to_different_wrong" if a != b else "stayed_same_wrong"
            by_label[label]["n_true"] += 1
            by_label[label][change] += 1
            long_edge = max(row["native_width"], row["native_height"])
            band = native_band(long_edge)
            groups = ("overall", label) if label in FOCUS else ("overall",)
            for group in groups:
                block = bands[band][group]
                block["n_true"] += 1
                block["before_correct" if a == label else "before_wrong"] += 1
                if change in ("wrong_to_correct", "correct_to_wrong"):
                    block[change] += 1
            record = {"id": row["id"], "true": label, "before": a, "after": b, "change": change,
                      "native_long_edge": long_edge, "native_band": band}
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    total = {key: sum(row[key] for row in by_label.values()) for key in categories}
    return {"counts": total, "by_true_class": by_label, "by_native_long_edge": bands}


def recommend_resolution(config, reports):
    """Apply the preregistered choice only to a full-quota three-size BF16 pilot."""
    required_counts = {label: DEFAULT_FOCUS_N if label in FOCUS else DEFAULT_OTHER_N
                       for label in LABELS}
    reasons = []
    if (config["focus_per_class"] != DEFAULT_FOCUS_N or config["other_per_class"] != DEFAULT_OTHER_N
            or dict(config["sample_counts"]) != required_counts):
        reasons.append("incomplete_or_nondefault_class_quotas")
    if set(reports) != {448, 672, 896}:
        reasons.append("missing_required_sizes")
    if (config["weight_precision_request"] != "unquantized"
            or config["compute_dtype"].removeprefix("torch.") != "bfloat16"
            or config["model_reported_dtype"].removeprefix("torch.") != "bfloat16"):
        reasons.append("requires_unquantized_bfloat16_weights_and_compute")
    if reasons:
        return {"status": "not_formal", "recommended_size": None, "reasons": reasons}

    tolerance = 1e-12
    max_f1_drop = 0.02
    near_tie = 1 / 96
    floor = reports[448]["metrics"]["macro_f1"] - max_f1_drop
    candidates = {}
    for size, report in reports.items():
        metrics = report["metrics"]
        mean_recall = sum(metrics["per_class_recall"][label] for label in FOCUS) / len(FOCUS)
        candidates[size] = {
            "macro_f1": metrics["macro_f1"], "focus_mean_recall": mean_recall,
            "passes_macro_f1_floor": metrics["macro_f1"] >= floor - tolerance,
        }
    best = max(row["focus_mean_recall"] for row in candidates.values() if row["passes_macro_f1_floor"])
    size = min(size for size, row in candidates.items() if row["passes_macro_f1_floor"]
               and best - row["focus_mean_recall"] <= near_tie + tolerance)
    return {
        "status": "selected", "recommended_size": size, "candidates": candidates,
        "max_macro_f1_drop_from_448": max_f1_drop, "macro_f1_floor": floor,
        "best_eligible_focus_mean_recall": best, "focus_recall_tie_margin": near_tie,
    }


def measure_size(backend, gpu, args, sample, size):
    # Model weights, their precision and the list of native images stay fixed.
    backend.image_size = size
    if gpu:
        gpu.synchronize()
        gpu.reset_peak_memory_stats()
    started = perf_counter()
    predicted = []
    trace_name = os.environ.get("RSI_MEMORY_LOG")
    trace = Path(trace_name) if trace_name else None
    trace_offset = trace.stat().st_size if trace and trace.is_file() else 0
    # In adaptive mode the backend splits a real inference window into GPU batches.
    # Give it a long enough window to ramp up without dropping a partial batch at every cap.
    window_size = args.batch_size * 4 if os.environ.get("RSI_GPU_MEMORY_TARGET") else args.batch_size
    with (args.out / f"predictions_{size}.jsonl").open("x", encoding="utf-8") as output:
        for start in range(0, len(sample), window_size):
            batch = sample[start:start + window_size]
            results = backend.predict(INITIAL_RULE, [args.data / row["image"] for row in batch])
            if len(results) != len(batch):
                raise ValueError(f"Expected {len(batch)} predictions, got {len(results)}")
            for row, label in zip(batch, results):
                pred = label if label in LABELS else "invalid"
                predicted.append(pred)
                record = {
                    "id": row["id"], "true": row["label"], "pred": pred,
                    "native_width": row["native_width"], "native_height": row["native_height"],
                }
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
            output.flush()
            if start == 0 or len(predicted) % (10 * args.batch_size) == 0:
                eta = (perf_counter() - started) * (len(sample) - len(predicted)) / len(predicted)
                print(f"{size}px: {len(predicted)}/{len(sample)}, ETA {eta:.0f} sec", flush=True)
    if gpu:
        gpu.synchronize()
    seconds = perf_counter() - started
    metrics = score([row["label"] for row in sample], predicted)
    target_n = DEFAULT_FOCUS_N * len(FOCUS) + DEFAULT_OTHER_N * (len(LABELS) - len(FOCUS))
    report = {
        "image_size": size, "batch_size": args.batch_size,
        "prediction_window_size": window_size,
        "predictions_sha256": file_sha256(args.out / f"predictions_{size}.jsonl"),
        "metrics": metrics, "focus_confusion": focus_rates(metrics),
        "native_long_edge_below_target_by_true_class": {
            label: sum(row["label"] == label and max(row["native_width"], row["native_height"]) < size
                       for row in sample) for label in LABELS
        },
        "timing_seconds": seconds, "seconds_per_image": seconds / len(sample),
        "estimated_seconds_for_default_quota": seconds * target_n / len(sample),
        "default_quota_images": target_n,
        "gpu_peak_allocated_bytes": max(gpu.max_memory_allocated(),
                                        getattr(backend, "size_peak_allocated_bytes", 0)) if gpu else None,
        "gpu_peak_reserved_bytes": max(gpu.max_memory_reserved(),
                                       getattr(backend, "size_peak_reserved_bytes", 0)) if gpu else None,
    }
    if trace:
        report["memory_trace"] = attach_memory_trace(trace, trace_offset, size, args.out, len(sample))
    write_json(args.out / f"metrics_{size}.json", report)
    return predicted, report


def attach_memory_trace(trace, offset, size, out, sample_count):
    """Attach only this process's requests at this size, including actual OOM retries."""
    if not trace.is_file():
        return {"status": "missing"}
    records = []
    with trace.open("rb") as source:
        source.seek(offset)
        for line in source:
            if line.strip():
                item = json.loads(line)
                if item.get("pid") == os.getpid() and item.get("image_size") == size:
                    records.append(item)
    if not records:
        return {"status": "no_matching_batches"}
    hist = Counter(item["actual_batch"] for item in records if item["status"] == "ok")
    attempts = sum(hist.values())
    images = sum(batch * count for batch, count in hist.items())
    path = out / f"actual_batches_{size}.jsonl"
    if path.resolve() == trace.resolve():
        path = out / f"attached_batches_{size}.jsonl"
    write_text(path, "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records))
    return {"status": "complete" if images == sample_count else "partial",
            "file": path.name, "sha256": file_sha256(path), "processed_images": images,
            "successful_batches": attempts, "batch_size_counts": dict(hist),
            "oom_retries": sum(item["status"] == "oom" for item in records)}


def run(args, backend_factory, gpu):
    if not set(FOCUS).issubset(LABELS) or len(LABELS) != 5:
        raise ValueError("The private five-class protocol is required")
    if min(args.batch_size, args.focus_per_class, args.other_per_class, *args.sizes) < 1:
        raise ValueError("Batch size, image sizes and per-class quotas must be positive")
    if len(set(args.sizes)) != len(args.sizes):
        raise ValueError("Image sizes must be unique")
    rows, manifest_sha = read_manifest(args.data, "diagnosis.jsonl")
    sample = sample_records(args.data, select_sample(rows, args.focus_per_class,
                                                     args.other_per_class, args.seed))
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "samples.jsonl").open("x", encoding="utf-8") as handle:
        for row in sample:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    config = {
        "seed": args.seed, "sizes": args.sizes, "model": args.model, "rule": INITIAL_RULE,
        "data": str(args.data.resolve()), "batch_size": args.batch_size,
        "diagnosis_manifest_sha256": manifest_sha,
        "samples_sha256": hashlib.sha256((args.out / "samples.jsonl").read_bytes()).hexdigest(),
        "focus_per_class": args.focus_per_class, "other_per_class": args.other_per_class,
        "available_counts": Counter(row["label"] for row in rows),
        "sample_counts": Counter(row["label"] for row in sample),
        "distinct_tiles": len({(row["event"], row["tile"]) for row in sample}),
        "distinct_events": len({row["event"] for row in sample}),
        "weight_precision_request": "NF4" if args.load_in_4bit else "unquantized",
        "gpu": gpu.get_device_name() if gpu else None,
    }
    write_json(args.out / "config.json", config)
    start = perf_counter()
    backend = backend_factory(args.model, args.batch_size, args.seed, image_size=args.sizes[0],
                              load_in_4bit=args.load_in_4bit)
    if gpu:
        gpu.synchronize()
    load_seconds = perf_counter() - start
    model = getattr(backend, "model", None)
    config["model_reported_dtype"] = str(getattr(model, "dtype", "unknown"))
    config["compute_dtype"] = str(getattr(backend, "compute_dtype", config["model_reported_dtype"]))
    config["model_revision"] = getattr(backend, "revision", None)
    config["inference_protocol"] = inference_protocol(backend, args.model)
    config["load_seconds"] = load_seconds
    write_json(args.out / "config.json", config)
    predictions = {}
    reports = {}
    for size in args.sizes:
        predictions[size], reports[size] = measure_size(backend, gpu, args, sample, size)
    summary = {
        "per_size": reports, "paired_changes": paired_changes(args.out, sample, predictions),
        "resolution_selection": recommend_resolution(config, reports),
        "elapsed_seconds_including_load": perf_counter() - start,
        "estimate_seconds_full_default_quotas_including_load": (
            load_seconds + sum(r["estimated_seconds_for_default_quota"] for r in reports.values())
        ),
    }
    write_json(args.out / "summary.json", summary)
    return summary


def paired_changes(out, sample, predictions):
    result = {}
    for first, second in combinations(sorted(predictions), 2):
        pair = f"{first}_to_{second}"
        result[pair] = compare(sample, predictions[first], predictions[second],
                               out / f"changes_{pair}.jsonl")
    return result


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_worker(directory):
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    if len(config["sizes"]) != 1 or config["sizes"][0] not in IMAGE_SIZES:
        raise ValueError(f"Expected a completed single-resolution run in {directory}")
    size = config["sizes"][0]
    if set(summary["per_size"]) != {str(size)}:
        raise ValueError(f"Incomplete resolution summary in {directory}")
    protocol = config.get("inference_protocol")
    if not protocol or not any(protocol["weights"].values()):
        raise ValueError(f"Missing model or inference provenance in {directory}")
    sample_path = directory / "samples.jsonl"
    if file_sha256(sample_path) != config["samples_sha256"]:
        raise ValueError(f"Sample manifest checksum mismatch in {directory}")
    sample = read_jsonl(sample_path)
    if (len({row["id"] for row in sample}) != len(sample)
            or Counter(row["label"] for row in sample) != config["sample_counts"]):
        raise ValueError(f"Invalid sample IDs or class counts in {directory}")
    report = json.loads((directory / f"metrics_{size}.json").read_text(encoding="utf-8"))
    pred_path = directory / f"predictions_{size}.jsonl"
    if (report != summary["per_size"][str(size)] or report["image_size"] != size
            or report["batch_size"] != config["batch_size"]
            or file_sha256(pred_path) != report["predictions_sha256"]):
        raise ValueError(f"Inconsistent metrics or prediction checksum in {directory}")
    predictions = []
    for row, output in zip(sample, read_jsonl(pred_path), strict=True):
        if (output["id"] != row["id"] or output["true"] != row["label"]
                or any(output[key] != row[key] for key in ("native_width", "native_height"))
                or output["pred"] not in (*LABELS, "invalid")):
            raise ValueError(f"Prediction does not match its sample in {directory}")
        predictions.append(output["pred"])
    if score([row["label"] for row in sample], predictions) != report["metrics"]:
        raise ValueError(f"Per-sample predictions disagree with reported metrics in {directory}")
    return size, config, sample, predictions, report


def merge_workers(directories, out):
    """Recompute a paired selection from three completed independent GPU runs."""
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    common_keys = (
        "seed", "rule", "diagnosis_manifest_sha256", "samples_sha256", "sample_counts",
        "focus_per_class", "other_per_class", "available_counts", "distinct_tiles", "distinct_events",
        "weight_precision_request", "compute_dtype", "model_reported_dtype", "model_revision",
        "inference_protocol",
    )
    common = None
    predictions, reports, workers = {}, {}, {}
    with TemporaryDirectory(dir=out.parent, prefix=".resolution-merge-") as temp:
        stage = Path(temp) / "results"
        stage.mkdir()
        for directory in directories:
            size, config, sample, pred, report = read_worker(directory)
            if size in workers:
                raise ValueError(f"Duplicate resolution {size}")
            identity = {key: config[key] for key in common_keys}
            if common is None:
                common = identity
                shutil.copyfile(directory / "samples.jsonl", stage / "samples.jsonl")
            elif common != identity:
                mismatch = ", ".join(key for key in common_keys if common[key] != identity[key])
                raise ValueError(f"Mismatched worker configuration: {mismatch}")
            for name in (f"metrics_{size}.json", f"predictions_{size}.jsonl"):
                shutil.copyfile(directory / name, stage / name)
            trace = report.get("memory_trace", {})
            if trace.get("file"):
                name = trace["file"]
                if (name not in (f"actual_batches_{size}.jsonl", f"attached_batches_{size}.jsonl")
                        or file_sha256(directory / name) != trace["sha256"]):
                    raise ValueError(f"Invalid memory trace for {size}")
                shutil.copyfile(directory / name, stage / name)
            predictions[size], reports[size] = pred, report
            workers[size] = {key: config[key] for key in ("gpu", "batch_size", "model", "load_seconds")}
        if set(workers) != set(IMAGE_SIZES):
            raise ValueError(f"Expected exactly one result for each of {IMAGE_SIZES}")
        merged = {**common, "sizes": list(IMAGE_SIZES), "workers": workers}
        summary = {
            "per_size": reports, "paired_changes": paired_changes(stage, sample, predictions),
            "resolution_selection": recommend_resolution(merged, reports),
            "worker_seconds_including_load": {
                size: workers[size]["load_seconds"] + reports[size]["timing_seconds"] for size in IMAGE_SIZES
            },
        }
        write_json(stage / "config.json", merged)
        write_json(stage / "summary.json", summary)
        stage.rename(out)
    return summary


def self_test():
    """Offline CPU regression with synthetic pixels only, in a disposable directory."""
    from argparse import Namespace
    from tempfile import TemporaryDirectory

    class FakeBackend:
        instances = 0

        def __init__(self, model_id, batch_size, seed, *, image_size, load_in_4bit):
            FakeBackend.instances += 1
            assert load_in_4bit is False
            self.image_size = image_size

        def predict(self, rule, paths):
            assert rule == INITIAL_RULE
            outputs = []
            for path in paths:
                label = path.stem.split("-")[0]
                if label == "undamaged":
                    pred = "EF0" if self.image_size == 448 else label
                elif label == "EF0":
                    pred = "EF1" if self.image_size == 448 else "undamaged"
                elif label == "EF2" and self.image_size != 448:
                    pred = "invalid"
                else:
                    pred = label
                outputs.append(pred)
            return outputs

    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        rows = []
        lengths = (448, 449, 672, 673, 896, 897)
        assert [native_band(x) for x in lengths] == [
            "le_448", "449_to_672", "449_to_672", "673_to_896", "673_to_896", "gt_896",
        ]
        for label in LABELS:
            for i in range(6):
                name = f"{label}-{i}"
                Image.new("RGB", (32, lengths[i])).save(root / f"{name}.png")
                rows.append({"id": name, "label": label, "event": f"event{i % 2}",
                             "tile": f"tile{i % 3}", "image": f"{name}.png"})
        (root / "diagnosis.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf8")
        args = Namespace(data=root, out=root / "run", sizes=[448, 672], model="fake",
                         batch_size=1, focus_per_class=2, other_per_class=1, seed=11,
                         load_in_4bit=False)
        assert select_sample(rows, 2, 1, 11) == select_sample(rows[::-1], 2, 1, 11)
        summary = run(args, FakeBackend, None)
        metrics = summary["per_size"][672]
        assert metrics["metrics"]["n"] == 7 and metrics["focus_confusion"]["EF0_to_undamaged"] == {
            "count": 2, "n_true": 2, "rate": 1.0,
        }
        assert metrics["gpu_peak_allocated_bytes"] is None and FakeBackend.instances == 1
        counts = summary["paired_changes"]["448_to_672"]["counts"]
        assert (counts["wrong_to_correct"], counts["correct_to_wrong"],
                counts["wrong_to_different_wrong"]) == (2, 1, 2)
        bands = summary["paired_changes"]["448_to_672"]["by_native_long_edge"]
        for scopes in bands.values():
            for block in scopes.values():
                assert block["before_correct"] + block["before_wrong"] == block["n_true"]
                assert block["wrong_to_correct"] <= block["before_wrong"]
                assert block["correct_to_wrong"] <= block["before_correct"]
        for key in ("n_true", "wrong_to_correct", "correct_to_wrong"):
            assert sum(scopes["overall"][key] for scopes in bands.values()) == counts[key]
        assert sum(scopes["undamaged"]["wrong_to_correct"] for scopes in bands.values()) == 2
        assert sum(scopes["EF0"]["wrong_to_correct"] for scopes in bands.values()) == 0
        assert summary["resolution_selection"]["status"] == "not_formal"
        assert summary["resolution_selection"]["recommended_size"] is None
        def ids(file):
            return [json.loads(s)["id"] for s in (args.out / file).read_text().splitlines()]
        assert ids("samples.jsonl") == ids("predictions_448.jsonl") == ids("predictions_672.jsonl")
        try:
            run(args, FakeBackend, None)
        except FileExistsError:
            pass
        else:
            raise AssertionError("Existing run was overwritten")

    cfg = {
        "focus_per_class": 48, "other_per_class": 16,
        "sample_counts": {label: 48 if label in FOCUS else 16 for label in LABELS},
        "weight_precision_request": "unquantized", "compute_dtype": "bfloat16",
        "model_reported_dtype": "torch.bfloat16",
    }
    def synthetic(f1, correct):
        return {"metrics": {"macro_f1": f1, "per_class_recall": {
            "undamaged": 24 / 48, "EF0": correct / 48,
        }}}
    formal = {448: synthetic(.80, 24), 672: synthetic(.78, 25), 896: synthetic(.7799, 40)}
    # An exact one-case advantage is a near tie; the best recall at 896 fails the F1 floor.
    assert recommend_resolution(cfg, formal)["recommended_size"] == 448
    formal[672] = synthetic(.78, 26)
    assert recommend_resolution(cfg, formal)["recommended_size"] == 672
    formal[896] = synthetic(.80, 40)
    assert recommend_resolution(cfg, formal)["recommended_size"] == 896
    for changes in ({"weight_precision_request": "NF4"}, {"compute_dtype": "float16"},
                    {"model_reported_dtype": "torch.float16"}, {"sample_counts": {"undamaged": 48}}):
        assert recommend_resolution(cfg | changes, formal)["status"] == "not_formal"
    assert recommend_resolution(cfg, {448: formal[448]})["status"] == "not_formal"
    print("CPU resolution pilot regression passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--data", type=Path, help="Directory containing diagnosis.jsonl and native crops")
    action.add_argument("--merge", type=Path, nargs=3, metavar=("RUN_A", "RUN_B", "RUN_C"),
                        help="Combine completed 448/672/896 single-size runs without loading a GPU model")
    action.add_argument("--self-test", action="store_true", help="Run the offline CPU regression and exit")
    parser.add_argument("--out", type=Path, help="New run directory")
    parser.add_argument("--model", help="Qwen3-VL model identifier or local snapshot")
    parser.add_argument("--sizes", type=int, nargs="+", choices=IMAGE_SIZES, default=list(IMAGE_SIZES))
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--focus-per-class", type=int, default=DEFAULT_FOCUS_N)
    parser.add_argument("--other-per-class", type=int, default=DEFAULT_OTHER_N)
    parser.add_argument("--load-in-4bit", action="store_true", help="Use NF4 for every size in this run")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.out is None:
        parser.error("--out is required")
    if args.merge is not None:
        result = merge_workers(args.merge, args.out)
        print(json.dumps(result["resolution_selection"], ensure_ascii=False))
        return
    import torch
    from model_backend import MODEL_ID, QwenBackend

    if not torch.cuda.is_available():
        parser.error("Qwen inference requires CUDA; the CPU regression is available via --self-test")
    args.model = args.model or MODEL_ID
    run(args, QwenBackend, torch.cuda)


if __name__ == "__main__":
    main()
