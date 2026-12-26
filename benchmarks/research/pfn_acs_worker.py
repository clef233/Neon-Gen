"""Isolated fixed-order draws of arbitrary size. Built with PriorLabs-TabPFN."""

import io
import json
import sys
import time

import numpy as np

from neongen.sampling import cart
from neongen.weights import MODELS
from tabpfn_generator import TabPFNGenerator

from .pfn_worker import guard_local
from .worker import _audit, column_encoder, read_request

TREES = ("cart-512", "cart-balanced-512")
METHODS = (*MODELS, *TREES)


def draw(train, cats, size, seed, method, cache):
    # Both paths fit on the very same rows and in the same order.
    ordered = train.sample(len(train), random_state=seed)
    start, cpu = time.perf_counter(), time.process_time()
    if method in MODELS:
        if cache is None:
            raise ValueError("Use a verified local classifier")
        model = TabPFNGenerator(
            version=method.removeprefix("tabpfn-"),
            seed=seed,
            context_rows=len(train),
            batch_rows=512,
            local_weights=cache,
        )
        model.train(model.prepare_data(train, cats))
        if not model.context.equals(ordered):
            raise ValueError("Unexpected context or order")
        sample = model.generate(size)
        activity = model.last_activity
        stats = {
            "pfn_fit_calls": activity["fit_calls"],
            "pfn_prediction_batches": activity["prediction_batches"],
            "pfn_predicted_columns": activity["predicted_columns"],
        }
    elif method in TREES:
        sample = cart(ordered, cats, size, seed, balanced=method == "cart-balanced-512")
        stats = {"pfn_fit_calls": 0, "pfn_prediction_batches": 0, "pfn_predicted_columns": 0}
    else:
        raise ValueError("Unknown method")
    stats.update(seconds=time.perf_counter() - start, cpu_seconds=time.process_time() - cpu)
    return sample, stats


def main():
    size = int(sys.argv[1])
    if size < 1:
        raise ValueError("Invalid output size")
    if sys.argv[2] == "local":
        cache = guard_local()
    else:
        cache = None
        sys.addaudithook(_audit)
    train, cats, seed, (method,) = read_request(MODELS if cache is not None else TREES)
    sample, stats = draw(train, cats, size, seed, method, cache)
    buffer = io.BytesIO()
    np.savez(buffer, positions=column_encoder(train)(sample), stats=json.dumps(stats))
    sys.stdout.buffer.write(buffer.getvalue())


if __name__ == "__main__":
    main()
