"""Local research only. No hosted fallback. See PFN_PLAN.md and the model license."""

import os
import sys
import time
from pathlib import Path

from neongen.adaptive import signal_target
from neongen.calibration import calibrate_pairs
from neongen.weights import MODELS, verified
from tabpfn_generator import TabPFNGenerator

from .worker import _audit, serve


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


def guard_local():
    """Allow the pinned local classifiers, never a credential or a remote model."""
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

    sys.addaudithook(guarded)
    return cache


def main():
    cache = guard_local()

    def run(train, cats, seed, methods):
        if methods[0] not in MODELS:
            raise ValueError("Invalid model")
        verified(cache, methods[0])
        yield from draw(train, cats, seed, methods)

    serve([label + suffix for label in MODELS for suffix in ("", "-adaptive")], run)


if __name__ == "__main__":
    main()
