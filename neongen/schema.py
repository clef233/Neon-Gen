"""Shared column rules for generation, inspection and evaluation."""

import numpy as np
import pandas as pd


def is_numeric(column):
    return pd.api.types.is_numeric_dtype(column) and not pd.api.types.is_bool_dtype(column)


def categoricals(frame, selected=None):
    if selected is None:
        return [name for name, column in frame.items() if not is_numeric(column)]
    if len(set(selected)) != len(selected) or not set(selected).issubset(frame):
        raise ValueError("分类列名重复或不存在")
    return list(selected)


def validate(frame, categories):
    if frame.empty or not frame.columns.is_unique:
        raise ValueError("请提供有记录且列名唯一的数据")
    for name, column in frame.items():
        if is_numeric(column):
            if not np.isfinite(column.dropna().to_numpy(dtype=float)).all():
                raise ValueError(f"「{name}」包含无穷值，请先清理")
        elif name not in categories and column.notna().any():
            raise ValueError(f"请将「{name}」设为分类变量")


def bin_numbers(values, source, bins):
    """Fit cuts only to training observations. Missing has its own code."""
    observed = source.dropna().to_numpy(dtype=float)
    edges = np.unique(np.quantile(observed, np.arange(1, bins) / bins)) if len(observed) else []
    numbers = values.to_numpy(dtype=float, na_value=np.nan)
    return np.where(np.isnan(numbers), -1, np.searchsorted(edges, numbers))


def possible_identifier(name, column, categorical):
    """Prompt review without silently dropping survey variables."""
    label = str(name).casefold().strip().replace(" ", "_")
    if label in {
        "id",
        "name",
        "phone",
        "email",
        "e-mail",
        "address",
        "full_name",
        "uuid",
        "手机号",
        "手机号码",
        "姓名",
        "电话",
        "联系电话",
        "邮箱",
        "住址",
        "身份证号",
        "身份证号码",
        "学号",
        "序号",
    } or label.endswith(("_id", "编号")):
        return True
    observed = column.dropna()
    return bool(categorical and len(observed) >= 8 and observed.nunique() >= 0.9 * len(observed))


def data_warnings(frame, categories):
    warnings = []
    if len(frame) < 30:
        warnings.append("样本不足 30 行，估计容易波动。增加合成行数不会增加真实样本量。")
    for name, column in frame.items():
        if possible_identifier(name, column, name in categories):
            warnings.append(f"「{name}」可能含身份信息或自由文本，请核对并考虑排除。")
    return warnings
