"""Use in an isolated scorer environment. Does not import Neon-Gen or read private surveys."""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd


def score_acs(root, path, dataset):
    # Initialize the report package first to avoid SDNist's circular imports.
    from sdnist.report.dataset import Dataset, get_stable_features

    # isort: split
    from sdnist.load import TestDatasetName
    from sdnist.metrics.inconsistency import Inconsistencies
    from sdnist.metrics.kmarginal import KMarginal
    from sdnist.metrics.unique_exact_matches import unique_exact_matches
    from sdnist.utils import SimpleLogger

    # Match SDNist 2.5 report/score/utility/interfaces/kmarginal and privacy.py.
    name = getattr(TestDatasetName, dataset + "2019")
    ds = Dataset(path, SimpleLogger(), name, root, download=False)
    stable = get_stable_features(ds.config, ds.c_target_data.columns.tolist())
    metric = KMarginal(ds.d_target_data, ds.d_synthetic_data, stable[0] if stable else None)
    score = metric.compute_score()
    matched, _, unique, _ = unique_exact_matches(ds.t_target_data, ds.t_synthetic_data)
    with tempfile.TemporaryDirectory() as tmp:
        violations = Inconsistencies(ds.c_synthetic_data, Path(tmp))
        violations.compute()
        counts = {
            row["Inconsistency Group"].lower() + "_violations": row[
                "Number of Records Inconsistent"
            ]
            for row in violations.report_data["summary"]
        }
    return dict(kmarginal=score, unique_matches=matched, unique_target=unique, **counts)


def score_adult(root, path, seed, cpu_mle):
    # Run the original evaluator unchanged. Its output directory is under the TabSyn checkout.
    label = "neongen-" + path.stem
    subprocess.run(
        [
            sys.executable,
            "eval/eval_density.py",
            "--dataname",
            "adult",
            "--model",
            label,
            "--path",
            str(path),
        ],
        cwd=root,
        check=True,
    )
    scores = root / "eval/density/adult" / label / "quality.txt"
    shape, trend = map(float, scores.read_text().splitlines())
    result = {"shape": shape, "trend": trend, "quality": (shape + trend) / 2}
    if cpu_mle:
        if str(root / "eval") not in sys.path:
            sys.path.insert(0, str(root / "eval"))
        from mle import mle

        # The upstream grid hardcodes gpu_hist. Report this CPU variant separately.
        grid = mle._MODELS["binclass"][0]["kwargs"]
        grid.update(tree_method=["hist"], nthread=[1])
        info = json.loads((root / "data/adult/info.json").read_text())
        train = pd.read_csv(path).to_numpy()
        test = pd.read_csv(root / "synthetic/adult/test.csv").to_numpy()
        np.random.seed(seed)
        scores = mle.get_evaluator("binclass")(train, test, info)
        result["cpu_auc"] = scores[2][0]["roc_auc"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu-mle", action="store_true")
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix != ".csv":
        parser.error("Specify a new CSV path")
    root = args.source.resolve()
    results = []
    for record in pd.read_csv(args.candidates / "runs.csv").to_dict(orient="records"):
        path = (args.candidates / record.pop("file")).resolve()
        if record["dataset"] == "adult":
            scores = score_adult(root, path, record["seed"], args.cpu_mle)
        else:
            scores = score_acs(root, path, record["dataset"])
        results.append({**record, **scores})
        pd.DataFrame(results).to_csv(args.output, index=False, float_format="%.9g")
        print(record, scores, flush=True)


if __name__ == "__main__":
    main()
