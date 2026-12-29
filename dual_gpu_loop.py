"""Run one ordinary RSI loop on two visible GPUs, preserving complete prediction batches."""

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor

from model_backend import QwenBackend
from run_loop import build_parser, run, write_json


_secondary = None


def _load_secondary(device, constructor, args, options):
    global _secondary
    os.environ["CUDA_VISIBLE_DEVICES"] = device
    _secondary = constructor(*args, **options)
    return _identity(_secondary)


def _identity(backend):
    return {key: getattr(backend, key, None) for key in ("model_id", "revision", "compute_dtype")}


def _predict_secondary(rule, images):
    return _secondary.predict(rule, images)


class DualBackend:
    def __init__(self, primary, pool, batch_size):
        self.primary = primary
        self.pool = pool
        self.batch_size = batch_size
        self.revision = getattr(primary, "revision", None)
        self.compute_dtype = getattr(primary, "compute_dtype", None)

    def predict(self, rule, images):
        # Split between complete batches. Any partial tail stays intact on the second replica.
        n_batches = (len(images) + self.batch_size - 1) // self.batch_size
        if n_batches < 2:
            return self.primary.predict(rule, images)
        boundary = ((n_batches + 1) // 2) * self.batch_size
        pending = self.pool.submit(_predict_secondary, rule, images[boundary:])
        first = self.primary.predict(rule, images[:boundary])
        second = pending.result()
        if len(first) != boundary or len(second) != len(images) - boundary:
            raise RuntimeError("Prediction count disagrees with a replica's assigned image count")
        return first + second

    def propose(self, rule, cases, seed):
        return self.primary.propose(rule, cases, seed)

    @property
    def last_proposal(self):
        return getattr(self.primary, "last_proposal", None)


def run_dual(args, constructor=QwenBackend):
    # Read scheduler-provided physical indices/UUIDs before either process initializes CUDA.
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    devices = [device.strip() for device in visible.split(",")]
    if len(devices) != 2 or len(set(devices)) != 2 or any(d in ("", "-1") for d in devices):
        raise ValueError("Set CUDA_VISIBLE_DEVICES to precisely two distinct allocated GPUs")
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
        def make_backend(model, batch_size, seed, **options):
            params = (model, batch_size, seed)
            pending = pool.submit(_load_secondary, devices[1], constructor, params, options)
            os.environ["CUDA_VISIBLE_DEVICES"] = devices[0]
            primary = constructor(*params, **options)
            identity = _identity(primary)
            if pending.result() != identity:
                raise RuntimeError("Replicas disagree on model identity, revision or compute dtype")
            write_json(args.out / "parallelism.json", {
                "visible_devices": devices, "editor_device": devices[0], "replicas": 2,
                "batch_size_per_replica": batch_size, "model": identity,
                "strategy": "contiguous complete batches, ordered concatenation",
            })
            return DualBackend(primary, pool, batch_size)
        try:
            run(args, make_backend)
        finally:
            os.environ["CUDA_VISIBLE_DEVICES"] = visible


if __name__ == "__main__":
    run_dual(build_parser().parse_args())
