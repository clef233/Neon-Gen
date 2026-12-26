"""Repeat the calibration microbenchmark with artificial, semantically neutral tables."""

import gc
import hashlib
import time

import numpy as np
import pandas as pd

from neongen import adaptive, calibration


def example(n, d, m, seed):
    rng = np.random.default_rng(seed)
    bases = rng.integers(0, 6, (n, 4))
    data, cats = {}, []
    for i in range(d):
        raw = np.where(rng.random(n) < 0.75, bases[:, i % 4], rng.integers(0, 6, n)).astype(float)
        if i % 7 == 3:
            raw += rng.normal(0, 0.5, n)
        else:
            cats.append(f"z{i}")
        if i % 11 == 5:
            raw *= np.arange(n) % 20
        raw[rng.random(n) < 0.04] = np.nan
        data[f"z{i}"] = raw
    sample = {name: col[rng.integers(n, size=m)] for name, col in data.items()}
    return pd.DataFrame(data), pd.DataFrame(sample), cats


def main():
    print("train,cols,generated,seed,loss,cpu_seconds,elapsed_seconds,sha256")
    for n, d, m in ((512, 13, 512), (5000, 48, 5000), (2000, 120, 2000), (30000, 24, 512)):
        for seed, target in (
            (17, calibration._target),
            (29, calibration._target),
            (43, adaptive.signal_target),
        ):
            inputs = example(n, d, m, seed)
            gc.collect()
            cpu, wall = time.process_time(), time.perf_counter()
            result = calibration.calibrate_pairs(*inputs, seed, guard_pairs=True, target_fn=target)
            process, elapsed = time.process_time() - cpu, time.perf_counter() - wall
            digest = hashlib.sha256(result.to_numpy().tobytes()).hexdigest()
            print(
                f"{n},{d},{m},{seed},{target.__name__},{process:.4f},{elapsed:.4f},{digest}",
                flush=True,
            )


if __name__ == "__main__":
    main()
