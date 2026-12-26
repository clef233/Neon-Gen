"""Backwards-compatible CTGAN interface. The neural dependencies are optional."""

import numpy as np
import pandas as pd

from neongen.evaluation import evaluate
from neongen.schema import categoricals, validate


class DataGenerator:
    def __init__(self):
        self.model = None
        self.original_data = None
        self.categorical_columns = []
        self.numerical_columns = []
        self.integer_columns = []
        self.column_ranges = {}
        self._trained = False

    def prepare_data(self, df, categorical_columns=None):
        self.model = None
        self._trained = False
        self.categorical_columns = categoricals(df, categorical_columns)
        validate(df, self.categorical_columns)
        self.original_data = df.copy()
        self.numerical_columns = [c for c in df if c not in self.categorical_columns]
        self.column_ranges = {}
        self.integer_columns = []
        for name in self.numerical_columns:
            valid = df[name].dropna().to_numpy(float)
            if len(valid):
                self.column_ranges[name] = {"min": valid.min(), "max": valid.max()}
                if np.equal(valid, np.floor(valid)).all():
                    self.integer_columns.append(name)
        return df.copy()

    def _encode(self, df):
        # Internal names prevent generated missingness indicators colliding with user columns.
        data, discrete, self._levels = {}, [], {}
        for i, (name, col) in enumerate(df.items()):
            key = f"x{i}"
            if col.nunique(dropna=False) <= 1:
                continue
            if name in self.categorical_columns:
                data[key], self._levels[name] = pd.factorize(col, use_na_sentinel=False)
                discrete.append(key)
            else:
                if col.nunique() > 1:
                    values = col.astype(float)
                    data[key] = values.fillna(values.median()).to_numpy()
                if col.isna().any():
                    data[f"m{i}"] = col.isna().astype(int).to_numpy()
                    discrete.append(f"m{i}")
        return pd.DataFrame(data), discrete

    def train(self, df, epochs=500, batch_size=100, pac=10, seed=None):
        self._trained = False
        if epochs < 1 or batch_size < 2 or pac < 1:
            raise ValueError("epochs 和 pac 必须为正数，batch_size 至少为 2")
        if batch_size % 2 or batch_size % pac:
            raise ValueError("batch_size 必须为偶数且能被 pac 整除")
        if self.original_data is None or not df.equals(self.original_data):
            raise ValueError("请先对训练数据调用 prepare_data")
        encoded, discrete = self._encode(df)
        self.model = None
        if not encoded.empty:
            try:
                from ctgan import CTGAN
            except ImportError as exc:
                raise RuntimeError("请先安装 requirements-ctgan.txt 中的可选依赖") from exc
            self.model = CTGAN(
                epochs=epochs, batch_size=batch_size, pac=pac, verbose=False, enable_gpu=False
            )
            if seed is not None:
                self.model.set_random_state(seed)
            self.model.fit(encoded, discrete_columns=discrete)
        self._trained = True
        return True

    def generate(self, n_samples):
        if not self._trained or n_samples < 1:
            raise ValueError("请先训练模型，并指定正数样本量")
        samples = self.model.sample(n_samples) if self.model else pd.DataFrame()
        out = {}
        for i, (name, col) in enumerate(self.original_data.items()):
            key = f"x{i}"
            if name in self._levels:
                codes = samples[key].to_numpy(dtype=int)
                values = pd.Series(self._levels[name].take(codes), dtype=col.dtype)
            elif key in samples:
                bounds = self.column_ranges[name]
                values = samples[key].clip(bounds["min"], bounds["max"])
                if name in self.integer_columns:
                    values = values.round().astype(int)
            else:
                # Constants, entirely empty columns, or a constant plus a missing flag.
                source = col.dropna() if col.notna().any() else col
                values = source.iloc[np.zeros(n_samples, dtype=int)].reset_index(drop=True)
            if f"m{i}" in samples:
                values = values.mask(samples[f"m{i}"].astype(bool))
                if pd.api.types.is_integer_dtype(col):
                    values = values.astype(col.dtype)
            out[name] = values
        return pd.DataFrame(out)

    def evaluate(self, synthetic_data):
        """Preserve the original per-column API for existing notebooks."""
        report = evaluate(
            self.original_data, synthetic_data, self.categorical_columns, charts=False
        )
        results = {}
        for column in report["columns"]:
            name = column["name"]
            info = {"type": column["type"]}
            if column["type"] == "numerical":
                for stat in ("mean", "std", "min", "max"):
                    a, b = column["real"][stat], column["synthetic"][stat]
                    info["original_" + stat], info["synthetic_" + stat] = a, b
                    if stat in {"mean", "std"}:
                        info[stat + "_diff"] = None if a is None or b is None else abs(a - b)
            else:
                for label, frame in [
                    ("original", self.original_data),
                    ("synthetic", synthetic_data),
                ]:
                    info[label + "_distribution"] = (
                        frame[name].value_counts(normalize=True, dropna=False).to_dict()
                    )
                info["tvd"] = column["tv"]
            results[name] = info
        results["_duplicate_rows"] = report["matched_rows"]
        return results
