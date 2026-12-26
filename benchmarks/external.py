"""Generate inputs for NIST SDNist and TabSyn's own evaluation programs."""

import argparse
from pathlib import Path

import pandas as pd

from neongen.engine import Options, synthesize
from neongen.evaluation import row_matches

from .calibration import CALIBRATED, GUARDED, draw

REGIONS = {"ma": "massachusetts", "tx": "texas", "national": "national"}
ACS_NUMERIC = ["AGEP", "NOC", "NPF", "EDU", "PINCP", "PINCP_DECILE", "POVPIP", "PWGTP", "WGTP"]
ADULT_NUMERIC = ["age", "fnlwgt", "education.num", "capital.gain", "capital.loss", "hours.per.week"]


def load_target(root, name):
    if name == "adult":
        # This is the training CSV produced by the official process_dataset.py.
        frame = pd.read_csv(root / "synthetic/adult/real.csv")
        if frame.shape != (32561, 15):
            raise ValueError("Unexpected Adult training table")
        return frame, ADULT_NUMERIC, {}
    path = root / "ACSDataExcerpts" / REGIONS[name] / f"{name}2019.csv"
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    frame = raw.replace("N", None)
    # Preserve source serialization (e.g. N, 1 vs 1.0) for the official schema.
    labels = {}
    for col in ACS_NUMERIC:
        frame[col] = pd.to_numeric(frame[col])
        valid = frame[col].notna()
        labels[col] = dict(zip(frame.loc[valid, col], raw.loc[valid, col]))
    return frame, ACS_NUMERIC, labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, required=True, help="BenchmarkData or processed TabSyn root"
    )
    parser.add_argument("--datasets", nargs="+", choices=[*REGIONS, "adult"], required=True)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=[
            "cart",
            "tree-adaptive",
            "cart-joint",
            "cart-balanced",
            "cart-balanced-filtered",
            *CALIBRATED,
            GUARDED,
            "cart-balanced-joint",
            "cart-balanced-joint-filtered",
            "chow-liu",
            "independent",
            "real",
        ],
        default=["cart", "chow-liu", "independent"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43])
    parser.add_argument(
        "--output", type=Path, required=True, help="New local directory for scorer inputs"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    records = []
    for dataset in args.datasets:
        train, numeric, labels = load_target(args.source, dataset)
        cats = [name for name in train if name not in numeric]
        for seed in args.seeds:
            for method in args.methods:
                if method == "real":
                    # Use only as a calibration for the downstream predictor.
                    synthetic = train.copy()
                elif method in CALIBRATED or method == GUARDED:
                    synthetic = draw(train, method, seed, categories=cats)
                elif method == "tree-adaptive":
                    names = [f"c{i}" for i in range(train.shape[1])]
                    coded = train.reset_index(drop=True).set_axis(names, axis=1)
                    synthetic = synthesize(
                        coded,
                        Options(
                            method=method,
                            n_samples=len(coded),
                            seed=seed,
                            categorical=[new for new, col in zip(names, train) if col in cats],
                        ),
                    ).set_axis(train.columns, axis=1)
                else:
                    joint = []
                    if "-joint" in method:
                        joint = (
                            ["education", "education.num"]
                            if dataset == "adult"
                            else ["NOC", "NPF", "HOUSING_TYPE", "OWN_RENT"]
                        )
                    config = Options(
                        method="cart" if method.startswith("cart-") else method,
                        seed=seed,
                        n_samples=len(train),
                        categorical=cats,
                        joint=joint,
                        balanced="balanced" in method,
                        avoid_matches=method.endswith("-filtered"),
                    )
                    synthetic = synthesize(train, config)
                match = float(row_matches(train, synthetic).mean())
                for col, mapping in labels.items():
                    synthetic[col] = synthetic[col].map(mapping)
                filename = f"{dataset}-{method}-{seed}.csv"
                synthetic.to_csv(args.output / filename, index=False, na_rep="N" if labels else "")
                records.append(
                    {
                        "dataset": dataset,
                        "method": method,
                        "seed": seed,
                        "rows": len(train),
                        "train_match": match,
                        "file": filename,
                    }
                )
                print(filename, len(train), flush=True)
    pd.DataFrame(records).to_csv(args.output / "runs.csv", index=False)


if __name__ == "__main__":
    main()
