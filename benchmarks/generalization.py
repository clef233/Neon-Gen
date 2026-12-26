"""Fixed, task-agnostic survey checks. See AUDIT_PLAN.md before interpreting results."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from neongen.engine import Options, synthesize
from neongen.evaluation import evaluate, row_matches
from neongen.schema import categoricals

from .survey import nearest_train_share

CHECKSUMS = {
    "WVS": "ee96c2776bb382061678f8e7cab50ee7ce4e11f74e77b19d6685635e647631f3",
    "Chile": "2f825754d58d18414f97ba8190c37b3bd9d2de1983d04bfa106e03327abd7e70",
}
METHODS = (
    "real",
    "bootstrap",
    "independent",
    "cart",
    "cart-balanced",
    "cart-balanced-filtered",
)
TRAIN, TEST = 512, 1024


def public_survey(directory, name):
    path = directory / (name + ".csv")
    if hashlib.sha256(path.read_bytes()).hexdigest() != CHECKSUMS[name]:
        raise ValueError(f"Unexpected file version: {name}")
    return pd.read_csv(path, keep_default_na=False, na_values=[""]).drop(columns="rownames")


def draw(train, method, seed, order_seed=None, *, categories=None):
    """Accept only the training rows. Hide names and source indices before synthesis."""
    if method not in METHODS:
        raise ValueError("Only the fixed, unlinked methods are eligible")
    if method == "real":
        return train.copy()
    if method == "bootstrap":
        return train.sample(len(train), replace=True, random_state=seed, ignore_index=True)
    order = np.arange(train.shape[1])
    if order_seed is not None:
        order = np.random.default_rng(order_seed).permutation(order)
    data = train.iloc[:, order].reset_index(drop=True)
    cats = categoricals(data, categories)
    names = list(data)
    coded = [f"c{i}" for i in range(len(names))]
    data.columns = coded
    options = Options(
        method="independent" if method == "independent" else "cart",
        seed=seed,
        n_samples=len(data),
        categorical=[c for c, orig in zip(coded, names) if orig in cats],
        balanced=method.startswith("cart-balanced"),
        avoid_matches=method.endswith("-filtered"),
    )
    sample = synthesize(data, options)
    sample.columns = names
    return sample.loc[:, train.columns]


def predictors(x):
    """Build an unfitted feature transform using only the candidate schema."""
    cats = categoricals(x)
    nums = [c for c in x if c not in cats]
    return ColumnTransformer(
        [
            ("category", OneHotEncoder(handle_unknown="ignore"), cats),
            (
                "number",
                make_pipeline(
                    SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                    StandardScaler(),
                ),
                nums,
            ),
        ]
    )


def brier(sample, held, outcome):
    """Half squared probability error, including the mass of unseen true labels."""
    fit = sample.dropna(subset=[outcome])
    test = held.dropna(subset=[outcome])
    if fit.empty or test.empty:
        # Keep this target in the log. Never average only the easier remaining tasks.
        return None
    if fit[outcome].nunique() == 1:
        return float(test[outcome].ne(fit[outcome].iloc[0]).mean())
    x = fit.drop(columns=outcome)
    transform = predictors(x)
    model = make_pipeline(transform, LogisticRegression(C=1, max_iter=1000))
    # A survey may code discrete levels as fractions. Learn the label vocabulary
    # from the candidate alone so the held-out responses cannot introduce a class.
    labels, levels = pd.factorize(fit[outcome], sort=True)
    model.fit(x, labels)
    probs = model.predict_proba(test.drop(columns=outcome))
    hit = test[outcome].to_numpy()[:, None] == levels.to_numpy()[model.classes_][None, :]
    loss = (1 + np.square(probs).sum(axis=1) - 2 * (probs * hit).sum(axis=1)) / 2
    return float(loss.mean())


def split(frame, seed):
    if len(frame) < TRAIN + TEST:
        raise ValueError("Too few records")
    rows = np.random.default_rng(seed).permutation(len(frame))[: TRAIN + TEST]
    return frame.iloc[rows[:TRAIN]].copy(), frame.iloc[rows[TRAIN:]].copy()


def custom_survey(path, *, as_text=(), partitions=None):
    """Read a new table locally. Outputs refer to fields by position, not by question text."""
    from neongen.tables import MAX_FILE, check_training_import, parse_cells, read_cells

    with path.open("rb") as source:
        cells = read_cells(path.name, source.read(MAX_FILE + 1))
    cells.columns = [f"field_{i + 1}" for i in range(cells.shape[1])]
    if cells.shape[1] < 2 or len(cells) < TRAIN + TEST:
        raise ValueError("This protocol requires at least 1,536 rows and two columns")
    labels = [f"field_{i}" for i in as_text]
    frame = parse_cells(cells, labels)
    if partitions is None:
        checks = ((split(frame, s)[0].index, ()) for s in range(1001, 1011))
    else:
        checks = partitions(frame)
    for fitting, ignore in checks:
        check_training_import(cells, frame, fitting, ignore=ignore, as_text=labels, numbered=True)
    # sklearn handles np.nan as a category, but some versions reject pd.NA.
    for c in categoricals(frame):
        frame[c] = frame[c].astype("string").astype(object).where(frame[c].notna(), np.nan)
    return frame


def trial(frame, name, repeat):
    train, held = split(frame, 1000 + repeat)
    cats = categoricals(train)
    # Secondary diagnostic added after the primary run. Give real and generated
    # queries equal sample sizes. The other half is the nearest-neighbor reference.
    natural = held.iloc[TRAIN:]
    natural_match = row_matches(train, natural).mean()
    natural_nearest = nearest_train_share(train, held, natural, cats)
    for order, shuffle in [("original", None), ("permuted", 3000 + repeat)]:
        for method in METHODS:
            key = {
                "study": name,
                "split_seed": 1000 + repeat,
                "generation_seed": 2000 + repeat,
                "order": order,
                "method": method,
            }
            try:
                syn = draw(train, method, key["generation_seed"], shuffle)
            except ValueError as exc:
                if not method.endswith("-filtered") or not any(
                    marker in str(exc) for marker in ("四轮抽样", "有变化的字段")
                ):
                    raise
                yield dict(**key, status="filter_exhausted"), []
                continue
            # Determine prediction targets after drawing the entire table.
            tasks = [
                dict(**key, target=c, brier=brier(syn, held, c))
                for c in train
                if 2 <= train[c].nunique() <= 10
            ]
            losses = [task["brier"] for task in tasks]
            test = evaluate(train, syn, cats, reference=held, charts=False)
            fit = evaluate(train, syn, cats, charts=False)
            yield (
                dict(
                    **key,
                    status="ok",
                    natural_match=natural_match,
                    natural_nearest=natural_nearest,
                    train_tv=fit["pair_tv"],
                    holdout_tv=test["pair_tv"],
                    train_match=test["train_match"],
                    nearest_train=nearest_train_share(train, held, syn, cats),
                    brier=np.mean(losses) if losses and None not in losses else None,
                    tasks=len(tasks),
                ),
                tasks,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--public", type=Path, help="Directory containing WVS.csv and Chile.csv")
    inputs.add_argument("--cgss", type=Path, nargs=2, metavar=("WAVE2018", "WAVE2021"))
    inputs.add_argument(
        "--input", type=Path, help="New local CSV/XLSX, coded column names in output"
    )
    parser.add_argument("--as-text", type=int, nargs="+", default=[], help="One-based text columns")
    parser.add_argument("--output", type=Path, required=True, help="New directory, scores only")
    args = parser.parse_args()
    if args.as_text and not args.input:
        parser.error("--as-text requires --input")
    if args.public:
        studies = {name: public_survey(args.public, name) for name in CHECKSUMS}
    elif args.input:
        studies = {"custom": custom_survey(args.input, as_text=args.as_text)}
    else:
        from .cgss import load_wave

        studies = {
            f"CGSS{year}": load_wave(path, year) for year, path in zip((2018, 2021), args.cgss)
        }
    args.output.mkdir(exist_ok=False)
    scores, tasks = [], []
    for name, frame in studies.items():
        for repeat in range(1, 11):
            for result, details in trial(frame, name, repeat):
                scores.append(result)
                tasks.extend(details)
            for rows, filename in [(scores, "runs.csv"), (tasks, "tasks.csv")]:
                table = pd.DataFrame(rows)
                if not rows:
                    table = pd.DataFrame(
                        columns=[
                            "study",
                            "split_seed",
                            "generation_seed",
                            "order",
                            "method",
                            "target",
                            "brier",
                        ]
                    )
                table.to_csv(args.output / filename, index=False, float_format="%.12g")
            print(name, repeat, "complete", flush=True)


if __name__ == "__main__":
    main()
