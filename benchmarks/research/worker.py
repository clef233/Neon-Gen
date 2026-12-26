"""Private IPC entry point. Reads one anonymous training matrix from stdin."""

import io
import sys

import numpy as np
import pandas as pd

from .generators import METHODS, generate


def _audit(event, args):
    # Defense in depth during generation. This Python hook is not a system sandbox.
    if event.startswith("socket.") or event in {"subprocess.Popen", "os.system"}:
        raise PermissionError("Network and child processes are disabled")
    if (
        event == "open"
        and not isinstance(args[0], int)
        and not str(args[0]).endswith((".pyc", ".py", ".pyd", ".so"))
    ):
        raise PermissionError("Data files are unavailable to generators")


def read_request(allowed):
    with np.load(io.BytesIO(sys.stdin.buffer.read()), allow_pickle=False) as data:
        if set(data.files) != {"values", "categories", "seed", "methods"}:
            raise ValueError("Unexpected training payload")
        frame = pd.DataFrame(data["values"])
        frame.columns = [f"c{i}" for i in range(frame.shape[1])]
        categories = frame.columns[data["categories"]].tolist()
        seed, methods = int(data["seed"]), tuple(data["methods"].tolist())
    if not set(methods) <= set(allowed):
        raise ValueError("Invalid model")
    return frame, categories, seed, methods


def column_encoder(frame):
    """Express each generated cell as a position in its anonymous training column."""
    keys = [pd.Index(frame[c].drop_duplicates()) for c in frame]
    positions = [np.flatnonzero(~frame[c].duplicated()) for c in frame]

    def encode(sample):
        if not sample.columns.equals(frame.columns):
            raise ValueError("A generator changed the column order")
        indices = np.empty(sample.shape, dtype=np.int32)
        for j, c in enumerate(frame):
            level = keys[j].get_indexer(sample[c])
            if (level < 0).any():
                raise ValueError("A generator produced an unknown level")
            indices[:, j] = positions[j][level]
        return indices

    return encode


def serve(allowed, draw):
    """Return only per-column positions and timings over the parent process pipe."""
    frame, categories, seed, methods = read_request(allowed)
    encode = column_encoder(frame)
    output = {}
    for name, sample, elapsed in draw(frame, categories, seed, methods):
        if len(sample) != len(frame):
            raise ValueError("A generator changed the row count")
        output[name] = encode(sample)
        output[name + "_seconds"] = elapsed
    buffer = io.BytesIO()
    np.savez(buffer, **output)
    sys.stdout.buffer.write(buffer.getvalue())


if __name__ == "__main__":
    sys.addaudithook(_audit)
    serve(METHODS, generate)
