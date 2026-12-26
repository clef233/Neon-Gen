"""Local-only CGSS 2018/2021 item harmonization and paired evaluation."""

import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from neongen.engine import Options, synthesize
from neongen.evaluation import evaluate

from .survey import BASELINES, SEEDS, nearest_train_share, run_method, split

# 2018 a33 is the DAY of birth. The trust question A33 is stored as v505.
COLUMNS = {
    2018: [
        "a15",
        "a16",
        "a17",
        "a285",
        "v505",
        "a34",
        "a35",
        "a43a",
        "a43b",
        "a43c",
        "a43d",
        "a43e",
        "a64",
    ],
    2021: [
        "A15",
        "A16",
        "A17",
        "A28_5",
        "A33",
        "A34",
        "A35",
        "A43_a",
        "A43_b",
        "A43_c",
        "A43_d",
        "A43e",
        "A64",
    ],
}
ITEMS = [
    "A15",
    "A16",
    "A17",
    "A28_5",
    "A33",
    "A34",
    "A35",
    "A43a",
    "A43b",
    "A43c",
    "A43d",
    "A43e",
    "A64",
]
LADDER = {"A43a", "A43b", "A43c", "A43d"}


def load_wave(path, year):
    """Read the one Stata member directly. No extraction of unrelated files."""
    source = path
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as archive:
            files = [f for f in archive.infolist() if f.filename.lower().endswith(".dta")]
            if len(files) != 1 or files[0].file_size > 200 * 1024**2:
                raise ValueError("请指定单年 ZIP（仅一个 DTA）或直接提供原始 DTA")
            source = BytesIO(archive.read(files[0]))
    columns = COLUMNS[year]
    df = pd.read_stata(source, columns=columns, convert_categoricals=False, convert_dates=False)[
        columns
    ].astype(float)
    df.columns = ITEMS
    df = df.replace({98: np.nan, 99: np.nan})
    for name in ITEMS:
        domain = range(1, 11 if name in LADDER else 6)
        if not df[name].dropna().isin(domain).all():
            raise ValueError(f"请核对 {year} 年 {name} 的选项及缺失编码")
    return df


def fairness_auc(sample, held):
    """Predict responses 4/5 on A35. Never treat a nonresponse as the negative class."""
    fit = sample.dropna(subset=["A35"])
    test = held.dropna(subset=["A35"])
    if (fit.A35 >= 4).nunique() != 2 or (test.A35 >= 4).nunique() != 2:
        raise ValueError("A35 有效回答不足以计算 AUC")
    model = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(max_iter=500),
    )
    model.fit(fit.drop(columns="A35"), fit.A35 >= 4)
    predictions = model.predict_proba(test.drop(columns="A35"))[:, 1]
    return roc_auc_score(test.A35 >= 4, predictions)


def expected_direction(frame):
    # Perceived future vs current position, not observed longitudinal mobility.
    valid = frame[["A43a", "A43c"]].dropna()
    if valid.empty:
        raise ValueError("没有有效的 A43a/A43c 配对")
    signs = np.sign(valid.A43c - valid.A43a).astype(int)
    return np.bincount(signs + 1, minlength=3) / len(signs)


def score(train, held, syn, *, same_year):
    if syn.shape != train.shape or not syn.columns.equals(train.columns):
        raise ValueError("生成表结构错误")
    for col in ITEMS:
        if not syn[col].dropna().isin(train[col]).all():
            raise ValueError(f"{col} 出现未见回答")
    # Every ordered response has a small fixed support. Use exact levels for TV.
    report = evaluate(train, syn, ITEMS, reference=held, charts=False)
    out = {k: report[k] for k in ["marginal_tv", "pair_tv", "missing_gap", "train_match"]}
    error = (held.corr(method="spearman") - syn.corr(method="spearman")).abs().to_numpy()
    out["spearman_mae"] = error[np.triu_indices(len(ITEMS), 1)].mean()
    out["ladder_tv"] = next(
        p["tv"] for p in report["pairs"] if p["left"] == "A43a" and p["right"] == "A43c"
    )
    real_dir, syn_dir = expected_direction(held), expected_direction(syn)
    out["direction_tv"] = np.abs(real_dir - syn_dir).sum() / 2
    out["upward_gap"] = syn_dir[2] - real_dir[2]
    out["fairness_auc"] = fairness_auc(syn, held)
    if same_year:
        out["nearest_train"] = nearest_train_share(train, held, syn, [])
    if not np.isfinite(list(out.values())).all():
        raise ValueError("指标未定义，请检查有效样本量")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--wave-2018", type=Path, required=True, help="2018 年原始 .dta 或单年 .zip"
    )
    parser.add_argument(
        "--wave-2021", type=Path, required=True, help="2021 年原始 .dta 或单年 .zip"
    )
    parser.add_argument("--sizes", nargs="+", type=int, default=[512])
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=[
            *BASELINES,
            "copula",
            "ctgan",
            "cart-nominal",
            "cart-joint",
            "cart-balanced",
            "cart-balanced-joint",
            "cart-balanced-joint-filtered",
        ],
        default=[*BASELINES, "copula"],
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="逐次汇总结果 CSV，绝不写出原始行"
    )
    args = parser.parse_args()
    if args.output.suffix.lower() != ".csv" or args.output.exists():
        parser.error("请指定新的 .csv 输出路径")
    if not all(2 <= size <= 1024 for size in args.sizes):
        parser.error("训练行数需在 2–1024 之间")
    waves = {2018: load_wave(args.wave_2018, 2018), 2021: load_wave(args.wave_2021, 2021)}
    records = []
    for size in args.sizes:
        for seed in args.seeds:
            splits = {year: split(frame, size, seed) for year, frame in waves.items()}
            for year, (train, _) in splits.items():
                for method in args.methods:
                    if "-joint" in method:
                        syn = synthesize(
                            train,
                            Options(
                                seed=seed,
                                n_samples=size,
                                joint=["A43a", "A43c"],
                                balanced="balanced" in method,
                                avoid_matches=method.endswith("-filtered"),
                            ),
                        )
                    else:
                        syn = run_method(train, method, seed, ordered=True)
                    for target in (y for y in splits if y >= year):
                        metrics = score(train, splits[target][1], syn, same_year=target == year)
                        records.append(
                            dict(
                                train_year=year,
                                test_year=target,
                                n=size,
                                seed=seed,
                                method=method,
                                **metrics,
                            )
                        )
            pd.DataFrame(records).to_csv(args.output, index=False, float_format="%.9g")
            print("CGSS", size, seed, "ok", flush=True)
    summary = (
        pd.DataFrame(records)
        .drop(columns="seed")
        .groupby(["n", "train_year", "test_year", "method"])
    )
    print(summary.mean().round(4).to_string())


if __name__ == "__main__":
    main()
