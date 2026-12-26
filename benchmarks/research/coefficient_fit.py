"""All directed OLS slopes in the scalar survey columns, without hand-picked outcomes.

HC1 is a scale, not a basis for population inference on synthetic observations.
See COEFFICIENT_PLAN.md. No rows, labels, coefficients or standard errors leave
this module through the scoring function.
"""

from itertools import permutations

import numpy as np
import pandas as pd

from neongen.schema import categoricals


class Unavailable(ValueError):
    """One or more required estimates could not be obtained."""


def design(train):
    """Eligibility and binary encodings depend on training data alone."""
    labels = {}
    cats = set(categoricals(train))
    for col in train:
        observed = train[col].dropna()
        if len(observed) < 128:
            continue
        levels = pd.unique(observed)
        if len(levels) == 2:
            if observed.value_counts().reindex(levels).min() >= 20:
                labels[col] = {levels[0]: 0.0, levels[1]: 1.0}
        elif len(levels) > 2 and col not in cats:
            labels[col] = None
    return labels


def complete(frame, labels):
    if not labels:
        return np.empty((len(frame), 0))
    columns = []
    for col, encoding in labels.items():
        values = frame[col] if encoding is None else frame[col].map(encoding)
        columns.append(values.to_numpy(dtype=float, na_value=np.nan))
    x = np.column_stack(columns)
    return x[~np.isnan(x).any(axis=1)]


def training_scale(matrix):
    n, d = matrix.shape
    if d < 2:
        raise Unavailable("few_columns")
    if n < 4 * d:
        raise Unavailable("few_complete")
    scale = matrix.std(axis=0)
    if (scale == 0).any():
        raise Unavailable("constant")
    return matrix.mean(axis=0), scale


def estimate(matrix, center, scale, *, hc1=False):
    """Regression of every column on every other column, in permutation order."""
    n, d = matrix.shape
    if n < 4 * d:
        raise Unavailable("few_complete")
    z = (matrix - center) / scale
    if not np.isfinite(z).all():
        raise Unavailable("nonfinite")
    slopes, errors = [], []
    try:
        for target in range(d):
            # Each regression has d parameters including one intercept.
            x = np.column_stack((np.ones(n), np.delete(z, target, axis=1)))
            y = z[:, target]
            if np.linalg.matrix_rank(x) != d:
                raise Unavailable("singular")
            q, r = np.linalg.qr(x, mode="reduced")
            coef = np.linalg.solve(r, q.T @ y)
            slopes.extend(coef[1:])
            if hc1:
                # Diagonal of n/(n-d) * (X'X)^-1 X' diag(resid²) X (X'X)^-1.
                influence = np.linalg.solve(r, q.T) * (y - x @ coef)
                variance = np.square(influence[1:]).sum(axis=1) * (n / (n - d))
                errors.extend(np.sqrt(variance))
    except np.linalg.LinAlgError as exc:
        raise Unavailable("singular") from exc
    if not np.isfinite(slopes).all() or not np.isfinite(errors).all():
        raise Unavailable("nonfinite")
    if hc1 and min(errors) <= 0:
        raise Unavailable("zero_se")
    return np.asarray(slopes), np.asarray(errors)


ERRORS = ("train", "holdout")
METRICS = [f"{mode}_{key}" for key in ERRORS for mode in ("first", "single", "pooled")] + [
    "same_sign"
]


def errors(b, h, se, draws):
    """Keep absolute errors of each draw so pooled and single losses can be audited."""
    # Centering keeps three identical coefficient vectors bitwise unchanged.
    combined = draws[0] + (np.asarray(draws) - draws[0]).mean(axis=0)
    result = {}
    for key, baseline in zip(ERRORS, (b, h), strict=True):
        for i, row in enumerate(draws, start=1):
            result[f"draw{i}_{key}"] = np.abs(row - baseline) / se
        result[f"pooled_{key}"] = np.abs(combined - baseline) / se
    result["same_sign"] = np.sign(combined) == np.sign(h)
    if not all(np.isfinite(values).all() for values in result.values()):
        raise Unavailable("nonfinite")
    return pd.DataFrame(result)


def score(train, held, groups):
    """Do not score a partial set of coefficients when a draw is unavailable."""
    labels = design(train)
    source, test = (complete(table, labels) for table in (train, held))
    indices = [i for i, name in enumerate(train, start=1) if name in labels]
    features = list(permutations(indices, 2))
    base = {
        "fields": len(labels),
        "slopes": len(features),
        "train_complete": len(source),
        "held_complete": len(test),
    }
    problem = None
    try:
        scale = training_scale(source)
        b, se = estimate(source, *scale, hc1=True)
    except Unavailable as exc:
        problem = "train_" + str(exc)
    if not problem:
        try:
            h, _ = estimate(test, *scale)
        except Unavailable as exc:
            problem = "held_" + str(exc)
    for name, tables in groups.items():
        if len(tables) != 3:
            raise ValueError("Expected three tables per method")
        draws = [complete(table, labels) for table in tables]
        run = {**base, **{f"complete{i}": len(x) for i, x in enumerate(draws, start=1)}}
        status = problem
        if not status:
            values = []
            for i, x in enumerate(draws, start=1):
                try:
                    values.append(estimate(x, *scale)[0])
                except Unavailable as exc:
                    status = f"draw{i}_" + str(exc)
                    break
            if not status:
                try:
                    details = errors(b, h, se, values)
                except Unavailable as exc:
                    status = str(exc)
        if status:
            yield name, {**run, "status": status, **dict.fromkeys(METRICS)}, []
            continue
        for key in ERRORS:
            run[f"first_{key}"] = details[f"draw1_{key}"].mean()
            run[f"single_{key}"] = details[[f"draw{i}_{key}" for i in (1, 2, 3)]].to_numpy().mean()
            run[f"pooled_{key}"] = details[f"pooled_{key}"].mean()
        run["same_sign"] = details.same_sign.mean()
        details["target"], details["predictor"] = zip(*features, strict=True)
        yield name, {**run, "status": "ok"}, details.to_dict("records")
