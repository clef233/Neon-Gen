"""Paired held-out comparisons. No model downloads, API use or network by default."""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

if __name__ == "__main__":
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parent))

from neongen.engine import METHODS, Options, synthesize
from neongen.evaluation import cronbach_alpha, evaluate

GSS = HERE / "gss_cat.csv.gz"
GSS_SHA = "77ba4529d4cc95937b4fdcc6ac7de6e6b7c6f37fa855d7de0655880d672dba49"
BFI_SHA = "68ae71a96c2157b0c49b8d8f8ccaee1292f5e92adce9a3f202fdc7efac883dc9"
CATEGORIES = ["year", "marital", "race", "rincome", "partyid", "relig", "denom"]
NUMERIC = ["age", "tvhours"]
SCALES = [[f"{letter}{i}" for i in range(1, 6)] for letter in "ACENO"]
REVERSE = ["A1", "C4", "C5", "E1", "E2", "O2", "O5"]
SEEDS = [17, 29, 43, 59, 71, 89, 101, 113, 127, 149]
BASELINES = ["real", "bootstrap", "independent", "chow-liu", "cart"]


def load_data(dataset, bfi_path=None):
    bfi = dataset == "bfi"
    path = bfi_path if bfi else GSS
    if path is None or not path.is_file():
        raise ValueError("请按 benchmarks/README.md 准备 bfi.csv，并指定 --bfi-csv")
    if hashlib.sha256(path.read_bytes()).hexdigest() != (BFI_SHA if bfi else GSS_SHA):
        raise ValueError(f"数据文件校验失败：{path.name}")
    if bfi:
        items = [col for scale in SCALES for col in scale]
        return pd.read_csv(path, usecols=items)[items]
    # 'None' is a substantive response, not an empty answer.
    data = pd.read_csv(path, keep_default_na=False, na_values=[""])
    data[CATEGORIES] = data[CATEGORIES].astype(str)
    if dataset == "gss-complete":
        data = data.dropna().copy()
        data[NUMERIC] = data[NUMERIC].astype(int)
    return data


def split(data, size, seed):
    rows = data.sample(n=size + 1024, random_state=seed).reset_index(drop=True)
    return rows.iloc[:size].copy(), rows.iloc[size:].reset_index(drop=True)


def nearest_train_share(train, held, syn, cats):
    """Mixed distance to equally many train and holdout rows. Half credit for ties."""
    size = len(train)
    reference = pd.concat([train, held.iloc[:size], syn], ignore_index=True)
    distances = np.zeros((len(syn), 2 * size))
    if cats:
        codes = np.column_stack([pd.factorize(reference[c])[0] for c in cats])
        distances += len(cats) * cdist(codes[2 * size :], codes[: 2 * size], metric="hamming")
    for name in train.columns.difference(cats):
        values = reference[name].to_numpy(float)
        x, y = values[2 * size :, None], values[None, : 2 * size]
        span = train[name].max() - train[name].min()
        gap = np.minimum(np.abs(x - y) / span, 1) if span > 0 else (x != y)
        distances += np.where(np.isnan(x) | np.isnan(y), np.isnan(x) != np.isnan(y), gap)
    delta = distances[:, :size].min(axis=1) - distances[:, size:].min(axis=1)
    return float(np.mean((delta < -1e-10) + 0.5 * (np.abs(delta) <= 1e-10)))


def marital_auc(sample, held):
    """Fit preprocessing and predictor exclusively on the candidate training table."""
    # Nonresponse is a category for distribution metrics, never evidence of being unmarried.
    sample = sample.loc[sample.marital.notna() & sample.marital.ne("No answer")]
    held = held.loc[held.marital.notna() & held.marital.ne("No answer")]
    y = sample.marital == "Married"
    target = held.marital == "Married"
    if y.nunique() < 2 or target.nunique() < 2:
        return None
    transform = ColumnTransformer(
        [
            (
                "category",
                OneHotEncoder(handle_unknown="ignore"),
                [c for c in CATEGORIES if c != "marital"],
            ),
            (
                "number",
                make_pipeline(
                    SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                    StandardScaler(),
                ),
                NUMERIC,
            ),
        ]
    )
    model = make_pipeline(transform, LogisticRegression(max_iter=500))
    model.fit(sample.drop(columns="marital"), y)
    preds = model.predict_proba(held.drop(columns="marital"))[:, 1]
    return float(roc_auc_score(target, preds))


def alphas(frame):
    values = [
        cronbach_alpha(frame, cols, [c for c in cols if c in REVERSE])["alpha"] for cols in SCALES
    ]
    if None in values:
        raise ValueError("无法估计分量表一致性")
    return np.array(values)


def score(train, held, syn, bfi):
    if syn.shape != train.shape or not syn.columns.equals(train.columns):
        raise ValueError("生成数据形状或列顺序错误")
    cats = list(train) if bfi else CATEGORIES
    for name in train:
        present = syn[name].dropna()
        if syn[name].isna().any() and not train[name].isna().any():
            raise ValueError(f"{name} 出现意外缺失")
        if name in cats and not present.isin(train[name]).all():
            raise ValueError(f"{name} 出现未见选项")
        if name not in cats and not present.between(train[name].min(), train[name].max()).all():
            raise ValueError(f"{name} 超出范围")
    # Preserve the GSS protocol even when a subsample has few distinct TV-hour values.
    report = evaluate(train, syn, cats, reference=held, charts=False, exact_levels=0)
    scores = {k: report[k] for k in ["marginal_tv", "pair_tv", "missing_gap", "train_match"]}
    scores["nearest_train"] = nearest_train_share(train, held, syn, [] if bfi else cats)
    if bfi:
        error = (held.corr(method="spearman") - syn.corr(method="spearman")).abs().to_numpy()
        scores["spearman_mae"] = float(error[np.triu_indices(len(train.columns), 1)].mean())
        scores["alpha_mae"] = float(np.abs(alphas(held) - alphas(syn)).mean())
    else:
        scores["religion_denom_tv"] = next(
            p["tv"] for p in report["pairs"] if p["left"] == "relig" and p["right"] == "denom"
        )
        scores["tstr_auc"] = marital_auc(syn, held)
    return scores


def run_method(train, method, seed, ordered, allow_remote=False):
    if method == "real":
        return train.copy()
    if method == "bootstrap":
        return train.sample(len(train), replace=True, random_state=seed).reset_index(drop=True)
    # An explicit sensitivity check: use the same tree but view ordered scores as labels.
    if ordered:
        cats = list(train) if method in {"cart-nominal", "ctgan"} else []
    else:
        cats = CATEGORIES
    options = Options(
        method="cart" if method in {"cart-nominal", "cart-balanced"} else method,
        balanced=method == "cart-balanced",
        categorical=cats,
        seed=seed,
        n_samples=len(train),
        context_rows=len(train),
    )
    return synthesize(train, options, allow_remote=allow_remote)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["gss", "gss-complete", "bfi"], default="gss")
    parser.add_argument("--bfi-csv", type=Path)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=[*METHODS, "real", "bootstrap", "cart-nominal", "cart-balanced"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--sizes", nargs="+", type=int, default=[512])
    parser.add_argument(
        "--allow-remote",
        action="store_true",
        help="允许将编码后的训练数据和查询发至 Prior Labs，可能产生费用",
    )
    parser.add_argument("--output", type=Path, default=Path("benchmark-results.json"))
    args = parser.parse_args()
    bfi = args.dataset == "bfi"
    if (
        args.output.exists()
        or args.output.suffix.lower() != ".json"
        or not args.output.parent.is_dir()
    ):
        parser.error("请指定新的 .json 输出路径")
    methods = args.methods or BASELINES + (["cart-nominal", "copula"] if bfi else [])
    if "tabpfn-v4" in methods and not (args.allow_remote and os.getenv("TABPFN_TOKEN")):
        parser.error("TabPFN-4 需要 --allow-remote 和 TABPFN_TOKEN")
    if not bfi and set(methods).intersection({"cart-nominal", "copula"}):
        parser.error("仅 bfi 支持 copula 和 cart-nominal")
    if not all(2 <= n <= 1024 for n in args.sizes):
        parser.error("训练行数需在 2–1024 之间，确保留出集足够大")
    if "tabpfn-v2" in methods and max(args.sizes) > 1000:
        parser.error("TabPFN v2 的训练规模请设在 1,000 行以内")
    data = load_data(args.dataset, args.bfi_csv)
    records = []
    for size in args.sizes:
        for seed in args.seeds:
            train, held = split(data, size, seed)
            for method in methods:
                start = time.perf_counter()
                syn = run_method(train, method, seed, bfi, args.allow_remote)
                seconds = time.perf_counter() - start
                metrics = score(train, held, syn, bfi)
                records.append(
                    dict(
                        dataset=args.dataset,
                        n=size,
                        seed=seed,
                        method=method,
                        seconds=round(seconds, 5),
                        **metrics,
                    )
                )
                args.output.write_text(
                    json.dumps(records, allow_nan=False, indent=2) + "\n", encoding="utf-8"
                )
            print(args.dataset, size, seed, "ok", flush=True)
    print(
        pd.DataFrame(records)
        .drop(columns="seed")
        .groupby(["n", "method"])
        .mean(numeric_only=True)
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    main()
