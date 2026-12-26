"""Conditional TabPFN sampling. Local CPU through v3.5, opt-in Prior Labs API for v4."""

import os

import numpy as np
import pandas as pd

from generator import DataGenerator
from neongen.schema import bin_numbers


class TabPFNGenerator(DataGenerator):
    def __init__(
        self,
        version="v3.5-fast",
        seed=42,
        context_rows=512,
        batch_rows=None,
        *,
        allow_remote=False,
        local_weights=None,
    ):
        super().__init__()
        if version not in {"v2", "v3.5", "v3.5-fast", "v4"}:
            raise ValueError("不支持的 TabPFN 版本")
        self.local_path = None
        if local_weights is not None:
            from neongen.weights import verified

            if allow_remote:
                raise ValueError("本地权重校验不能与 --allow-remote 同时使用")
            self.local_path = verified(local_weights, "tabpfn-" + version)
        if version == "v4":
            if not allow_remote:
                raise ValueError(
                    "TabPFN-4 会将数据发送到 Prior Labs 且可能计费，请显式指定 --allow-remote"
                )
            if not os.environ.get("TABPFN_TOKEN", "").strip():
                raise ValueError("请在环境变量中设置 TABPFN_TOKEN")
        if batch_rows is None:
            # Minimize separately metered API calls. Local inference is memory-bound.
            batch_rows = 10000 if version == "v4" else 128
        if context_rows < 1 or batch_rows < 1:
            raise ValueError("context_rows 和 batch_rows 必须为正数")
        self.version = version
        self.seed = seed
        self.context_rows = context_rows
        self.batch_rows = batch_rows
        self.context = None
        self.last_activity = None

    def prepare_data(self, df, categorical_columns=None):
        self.context = None
        self.last_activity = None
        return super().prepare_data(df, categorical_columns)

    def train(self, df):
        self.last_activity = None
        if self.original_data is None or not df.equals(self.original_data):
            raise ValueError("请先对训练数据调用 prepare_data")
        self.context = df.sample(min(len(df), self.context_rows), random_state=self.seed)
        self.rng = np.random.default_rng(self.seed)
        return True

    def _classifier(self, categorical_indices):
        settings = {
            "n_estimators": 1,
            "random_state": self.seed,
            "categorical_features_indices": list(categorical_indices),
        }
        if self.version == "v4":
            try:
                from tabpfn_client import TabPFNClassifier
            except ImportError as exc:
                raise RuntimeError("请先安装 requirements-tabpfn4.txt 中的可选依赖") from exc
            return TabPFNClassifier.create_default_for_version("v4", **settings)

        os.environ.setdefault("TABPFN_NO_BROWSER", "1")
        os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")
        if self.local_path is not None:
            # No SDK version selection or searching of other cached models.
            settings["model_path"] = self.local_path
        try:
            from tabpfn import TabPFNClassifier
            from tabpfn.constants import ModelVersion
        except ImportError as exc:
            raise RuntimeError("请先安装 requirements-tabpfn.txt 中的可选依赖") from exc
        return TabPFNClassifier.create_default_for_version(
            ModelVersion(self.version),
            device="cpu",
            fit_mode="fit_preprocessors",
            **settings,
        )

    def _draw_codes(self, train_x, test_x, codes, categorical_indices, activity):
        """Draw class labels. Partition wide vocabularies into conditional subgroups."""
        labels = np.unique(codes)
        if len(labels) == 1:
            return np.full(len(test_x), labels[0])
        if np.all((train_x == train_x[0]) | (np.isnan(train_x) & np.isnan(train_x[0]))):
            return self.rng.choice(codes, size=len(test_x))

        if len(labels) > 10:
            # Balanced by number of labels. Each leaf only sees its own group's rows.
            groups = np.searchsorted(labels, codes) // int(np.ceil(len(labels) / 10))
            chosen = self._draw_codes(train_x, test_x, groups, categorical_indices, activity)
            result = np.empty(len(test_x), dtype=int)
            for group in np.unique(chosen):
                train_mask, test_mask = groups == group, chosen == group
                result[test_mask] = self._draw_codes(
                    train_x[train_mask],
                    test_x[test_mask],
                    codes[train_mask],
                    categorical_indices,
                    activity,
                )
            return result

        classifier = self._classifier(categorical_indices)
        classifier.fit(train_x, codes)
        activity["fit_calls"] += 1
        classes = np.asarray(classifier.classes_)
        if classes.ndim != 1 or not np.array_equal(np.sort(classes), labels):
            raise RuntimeError("TabPFN 返回的类别与训练选项不一致")
        result = np.empty(len(test_x), dtype=int)
        for start in range(0, len(test_x), self.batch_rows):
            block = test_x[start : start + self.batch_rows]
            probs = np.asarray(classifier.predict_proba(block), dtype=float)
            activity["prediction_batches"] += 1
            if (
                probs.shape != (len(block), len(classes))
                or not np.isfinite(probs).all()
                or (probs < 0).any()
                or (probs > 1.00001).any()
                or (probs.sum(axis=1) <= 0).any()
            ):
                raise RuntimeError("TabPFN 返回了无效的类别概率")
            cdf = np.cumsum(probs / probs.sum(axis=1, keepdims=True), axis=1)
            cdf[:, -1] = 1.0
            idx = (self.rng.random((len(block), 1)) >= cdf).sum(axis=1)
            result[start : start + len(block)] = classes[idx]
        return result

    def _target(self, name, column):
        if name in self.categorical_columns:
            return pd.factorize(column, use_na_sentinel=False)
        codes = (
            pd.factorize(column)[0]
            if column.nunique() <= 9
            else bin_numbers(column, column, bins=9)
        )
        return codes, None

    def estimate(self, n_samples):
        """Price just the request shapes, before sending any training examples."""
        if self.version != "v4" or self.context is None or n_samples < 1:
            raise ValueError("请先准备 TabPFN-4 上下文，并指定正数样本量")
        from neongen.hosted import estimate

        # A variable numeric prefix can have a single target bin (many ties) but
        # its raw training features still vary. Budget it as variable throughout.
        classes = [
            v.nunique(dropna=False)
            if k in self.categorical_columns
            else min(10, v.nunique(dropna=False))
            for k, v in self.context.items()
        ]
        return estimate(len(self.context), classes, n_samples, self.batch_rows)

    def generate(self, n_samples):
        self.last_activity = None
        if self.context is None or n_samples < 1:
            raise ValueError("请先训练模型，并指定正数样本量")
        if self.version == "v4":
            self.estimate(n_samples).check()
            try:
                return self._generate(n_samples)
            except Exception:  # noqa: BLE001 - suppress SDK response details
                raise RuntimeError(
                    "TabPFN-4 推理未完成。部分请求可能已经计费，请先核对服务用量。"
                ) from None
        return self._generate(n_samples)

    def _generate(self, n_samples):
        # Successful Python SDK calls, not network requests, tokens or processor passes.
        activity = {
            "context_rows": len(self.context),
            "fit_calls": 0,
            "prediction_batches": 0,
            "predicted_columns": 0,
            "unmodeled_columns": 0,
        }
        train_x = np.empty((len(self.context), 0))
        test_x = np.empty((n_samples, 0))
        categorical_indices = []
        generated = {}
        for i, (name, column) in enumerate(self.context.items()):
            codes, values = self._target(name, column)
            prior = activity["prediction_batches"]
            chosen = self._draw_codes(train_x, test_x, codes, categorical_indices, activity)
            if activity["prediction_batches"] > prior:
                activity["predicted_columns"] += 1
            else:
                activity["unmodeled_columns"] += 1
            if values is not None:
                generated[name] = pd.Series(values.take(chosen), dtype=column.dtype)
                train_feature, test_feature = codes, chosen
                categorical_indices.append(i)
            else:
                numbers = column.to_numpy(dtype=float, na_value=np.nan)
                donor_rows = np.empty(n_samples, dtype=int)
                for label in np.unique(chosen):
                    mask = chosen == label
                    donor_rows[mask] = self.rng.choice(np.flatnonzero(codes == label), mask.sum())
                generated[name] = column.iloc[donor_rows].reset_index(drop=True)
                train_feature, test_feature = numbers, numbers[donor_rows]
            train_x = np.column_stack((train_x, train_feature))
            test_x = np.column_stack((test_x, test_feature))
        frame = pd.DataFrame(generated)
        self.last_activity = activity
        return frame
