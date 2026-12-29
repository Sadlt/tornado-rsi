"""Cache normalized CLIP features for anonymous building crops without reading labels.

Run on the project GPU image (PyTorch, NumPy, Pillow) from the repository root:
python memory_encode.py --manifest data_private/diagnosis.jsonl --out runs/diag.npz \
    --weights /path/ViT-L-14-336px.pt --devices 0 1 2 3 --batch-size 512

Each CUDA worker owns disjoint chunks. A completed chunk survives interruption.
On reuse, the manifest, crop hashes, feature norms and content digest are checked.
"""
import argparse
import gc
import hashlib
import io
import json
import multiprocessing
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from PIL import Image, __version__ as PIL_VERSION


ENCODER_ID = "OpenAI-CLIP/ViT-L-14-336px"
WEIGHT_SHA = "3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02"
PREPROCESS_ID = "rgb-bicubic-long-edge336-centered-gray128-clipnorm-fp16-l2-v1"
SIZE, DIM = 336, 768


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_manifest(path, image_root):
    raw = path.read_bytes()
    rows, seen, paths = [], set(), set()
    for line in raw.decode("utf-8-sig").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        item, rel = obj["id"], Path(obj["image"])
        if not isinstance(item, str) or not item or item in seen:
            raise ValueError(f"Invalid or duplicate crop ID: {item!r}")
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(f"Expected a crop relative to --image-root: {rel}")
        filename = image_root / rel
        if filename in paths:
            raise ValueError(f"Duplicate image path: {rel}")
        seen.add(item)
        paths.add(filename)
        rows.append((item, filename))
    if not rows:
        raise ValueError("The crop manifest is empty")
    return rows, hashlib.sha256(raw).hexdigest()


@contextmanager
def output_lock(path):
    # OS locks release automatically on process exit, including interrupted runs.
    lock = Path(str(path) + ".lock")
    with lock.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            if not lock.stat().st_size:
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def write_cache(path, rows, features, hashes, manifest_sha, trace):
    features = np.ascontiguousarray(features, dtype=np.float32)
    validate_matrix(features, len(rows))
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        scratch = Path(stream.name)
    try:
        with scratch.open("wb") as stream:
            np.savez(stream, ids=np.asarray([i for i, _ in rows]), features=features,
                     image_sha256=np.asarray(hashes), manifest_sha256=manifest_sha,
                     weight_sha256=WEIGHT_SHA, encoder_id=ENCODER_ID, preprocess_id=PREPROCESS_ID,
                     pillow_version=PIL_VERSION, feature_sha256=hashlib.sha256(features).hexdigest(),
                     trace_json=json.dumps(trace, separators=(",", ":")))
        os.replace(scratch, path)
    finally:
        scratch.unlink(missing_ok=True)


def validate_matrix(features, count):
    if features.shape != (count, DIM) or features.dtype != np.float32:
        raise ValueError("Unexpected feature shape or precision")
    if not np.allclose(np.linalg.norm(features, axis=1), 1.0, atol=2e-5, rtol=0):
        raise ValueError("Invalid or non-unit feature vector")


def read_cache(path, rows, manifest_sha, check_files):
    with np.load(path, allow_pickle=False) as data:
        expected = dict(manifest_sha256=manifest_sha, weight_sha256=WEIGHT_SHA,
                        encoder_id=ENCODER_ID, preprocess_id=PREPROCESS_ID, pillow_version=PIL_VERSION)
        if any(str(data[k]) != v for k, v in expected.items()):
            raise ValueError(f"{path}: cache fingerprint differs; use a new output path")
        if list(data["ids"]) != [item for item, _ in rows]:
            raise ValueError(f"{path}: crop IDs differ")
        features = data["features"]
        validate_matrix(features, len(rows))
        if hashlib.sha256(features).hexdigest() != str(data["feature_sha256"]):
            raise ValueError(f"{path}: features failed content verification")
        hashes = data["image_sha256"].tolist()
        if len(hashes) != len(rows) or any(len(value) != 64 for value in hashes):
            raise ValueError(f"{path}: missing crop signatures")
        if check_files:
            for (item, filename), value in zip(rows, hashes):
                if file_sha(filename) != value:
                    raise ValueError(f"{path}: crop bytes changed for {item}")
        return features, hashes, json.loads(str(data["trace_json"]))


def letterbox(blob):
    with Image.open(io.BytesIO(blob)) as image:
        rgb = image.convert("RGB")
        scale = SIZE / max(rgb.size)
        width, height = (max(1, round(v * scale)) for v in rgb.size)
        result = Image.new("RGB", (SIZE, SIZE), (128, 128, 128))
        result.paste(rgb.resize((width, height), Image.Resampling.BICUBIC),
                     ((SIZE - width) // 2, (SIZE - height) // 2))
        return np.asarray(result).copy()


def load_visual(weights, torch, device):
    from third_party.openai_clip.vision import VisionTransformer, convert_weights
    # Loading state only from the signed archive also avoids hardcoded device
    # constants in the original TorchScript forward graph.
    archive = torch.jit.load(str(weights), map_location="cpu")
    visual = VisionTransformer(SIZE, 14, 1024, 24, 16, DIM)
    convert_weights(visual)
    visual.load_state_dict(archive.visual.state_dict(), strict=True)
    del archive
    return visual.eval().to(device)


def run_worker(device_index, weights, jobs, manifest_sha, cap, target):
    import torch
    device = torch.device("cuda", device_index)
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
    visual = load_visual(weights, torch, device)
    dtype = visual.conv1.weight.dtype
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073])[:, None, None]
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711])[:, None, None]
    request = min(16, cap)
    for part, rows in jobs:
        features, signatures, trace = [], [], []
        offset = 0
        while offset < len(rows):
            n = min(request, len(rows) - offset)
            batch = torch.empty((n, 3, SIZE, SIZE), dtype=dtype)
            hashes = []
            for i, (_, path) in enumerate(rows[offset:offset+n]):
                blob = path.read_bytes()
                hashes.append(hashlib.sha256(blob).hexdigest())
                pixels = torch.from_numpy(letterbox(blob)).permute(2, 0, 1).float()
                batch[i] = (pixels / 255 - mean) / std
            torch.cuda.reset_peak_memory_stats(device)
            base = torch.cuda.memory_allocated(device)
            result = None
            try:
                with torch.inference_mode():
                    vec = visual(batch.to(device)).float()
                    result = torch.nn.functional.normalize(vec, dim=1).cpu().numpy()
                    del vec
            except torch.cuda.OutOfMemoryError:
                if n == 1:
                    raise
            if result is None:
                del batch
                gc.collect()
                torch.cuda.empty_cache()
                cap = min(cap, max(1, n // 2))
                request = cap
                trace.append(dict(gpu=device_index, oom_batch=n, next_batch=request))
                continue
            peak = torch.cuda.max_memory_allocated(device)
            free, total = torch.cuda.mem_get_info(device)
            external = max(0, total - free - torch.cuda.memory_reserved(device))
            available = max(1, target * total - external - base)
            next_n = max(1, int(n * available / max(1, peak - base)))
            if n == request:
                request = min(cap, n * 2, next_n)
            features.append(result)
            signatures.extend(hashes)
            trace.append(dict(gpu=device_index, batch=n, allocated_peak=peak,
                              reserved_peak=torch.cuda.max_memory_reserved(device),
                              gpu_name=torch.cuda.get_device_name(device), torch_version=str(torch.__version__)))
            offset += n
        write_cache(part, rows, np.concatenate(features), signatures, manifest_sha, trace)
        print(f"GPU {device_index} completed {part.name}, {len(rows)} crops", flush=True)


def encode(args):
    if file_sha(args.weights) != WEIGHT_SHA:
        raise ValueError("Expected the official signed ViT-L-14-336px.pt checkpoint")
    rows, manifest_sha = read_manifest(args.manifest, args.image_root or args.manifest.parent)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with output_lock(args.out):
        if args.out.exists():
            read_cache(args.out, rows, manifest_sha, check_files=True)
            print(f"Verified completed features: {args.out}")
            return
        parts_dir = Path(str(args.out) + ".parts")
        parts_dir.mkdir(exist_ok=True)
        devices = args.devices
        chunk = args.chunk_size or min(1024, (len(rows) + len(devices) - 1) // len(devices))
        parts, todo = [], []
        for start in range(0, len(rows), chunk):
            end = min(len(rows), start + chunk)
            part = parts_dir / f"{start:08d}-{end:08d}.npz"
            subset = rows[start:end]
            parts.append((part, subset))
            if part.exists():
                read_cache(part, subset, manifest_sha, check_files=True)
            else:
                todo.append((part, subset))
        if todo:
            count = min(len(devices), len(todo))
            with ProcessPoolExecutor(max_workers=count, mp_context=multiprocessing.get_context("spawn")) as pool:
                futures = [pool.submit(run_worker, devices[i], args.weights, todo[i::count],
                                       manifest_sha, args.batch_size, args.memory_target) for i in range(count)]
                for future in futures:
                    future.result()
        matrices, hashes, traces = [], [], []
        for part, subset in parts:
            vector, signatures, trace = read_cache(part, subset, manifest_sha, check_files=False)
            matrices.append(vector)
            hashes.extend(signatures)
            traces.extend(trace)
        write_cache(args.out, rows, np.concatenate(matrices), hashes, manifest_sha, traces)
        print(f"Saved {len(rows)} unit-normalized building features in manifest order: {args.out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, help="root of relative crop paths (default: manifest parent)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--devices", type=int, nargs="+", default=[0])
    parser.add_argument("--batch-size", type=int, default=512, help="upper bound per device")
    parser.add_argument("--chunk-size", type=int, help="rows per persistent part (auto by default)")
    parser.add_argument("--memory-target", type=float, default=.90, help="target share of total device memory")
    args = parser.parse_args()
    if args.batch_size < 1 or (args.chunk_size is not None and args.chunk_size < 1):
        parser.error("batch and chunk sizes must be positive")
    if len(set(args.devices)) != len(args.devices) or min(args.devices) < 0 or not 0 < args.memory_target < 1:
        parser.error("pass distinct nonnegative device indices and a memory target between 0 and 1")
    encode(args)
