"""Local research only. No hosted fallback. See PFN_PLAN.md and the model license."""

import hashlib
import os
import sys
import time
from pathlib import Path

from neongen.adaptive import signal_target
from neongen.calibration import calibrate_pairs
from tabpfn_generator import TabPFNGenerator

from .worker import _audit, serve

MODELS = {
    "tabpfn-v3.5": (
        "tabpfn-v3.5-20260909.safetensors",
        "ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3",
    ),
    "tabpfn-v3.5-fast": (
        "tabpfn-v3.5-fast-20260909.safetensors",
        "14e0b81285bca7a6d1ef121169f27f651f76dff49cad6c0b8779d5c836018550",
    ),
}


def verified(cache, name):
    filename, expected = MODELS[name]
    path = cache / filename
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError("Unexpected model version")
    return path


def offline(event, args):
    if event in ("socket.connect", "socket.getaddrinfo", "socket.sendto"):
        raise PermissionError("Offline experiment")


def draw(train, categories, seed, methods):
    name = methods[0]
    if name not in MODELS or methods != (name, name + "-adaptive"):
        raise ValueError("Unknown local comparison")
    start = time.perf_counter()
    generator = TabPFNGenerator(
        version=name.removeprefix("tabpfn-"), seed=seed, context_rows=512, batch_rows=512
    )
    generator.train(generator.prepare_data(train, categories))
    sample = generator.generate(len(train))
    elapsed = time.perf_counter() - start
    yield name, sample, elapsed
    start = time.perf_counter()
    adjusted = calibrate_pairs(
        train, sample, categories, seed, guard_pairs=True, target_fn=signal_target
    )
    yield methods[1], adjusted, elapsed + time.perf_counter() - start


def main():
    sys.addaudithook(offline)
    from importlib.metadata import version

    import torch
    from tabpfn.model_loading import get_cache_dir

    if version("tabpfn") != "10.5.0":
        raise ValueError("Use requirements-tabpfn.txt")
    cache = Path(os.environ["TABPFN_MODEL_CACHE_DIR"]).resolve()
    if cache != get_cache_dir().resolve():
        raise ValueError("Unexpected model location")
    torch.set_num_threads(1)
    paths = {str(cache / item[0]) for item in MODELS.values()}

    def guarded(event, args):
        if event == "open" and str(args[0]) in paths and args[1] in ("r", "rb"):
            return
        _audit(event, args)

    def run(train, cats, seed, methods):
        if methods[0] not in MODELS:
            raise ValueError("Invalid model")
        verified(cache, methods[0])
        yield from draw(train, cats, seed, methods)

    sys.addaudithook(guarded)
    serve([label + suffix for label in MODELS for suffix in ("", "-adaptive")], run)


if __name__ == "__main__":
    main()
