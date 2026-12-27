"""Export only whitelisted aggregate diagnostics from an engine report."""

import math

from .engine import METHODS


def _numbers(source, keys):
    result = {}
    for key in keys:
        if key in source:
            value = source[key]
            if value is not None and (type(value) not in (int, float) or not math.isfinite(value)):
                raise ValueError("指标摘要仅允许有限数值或空值")
            result[key] = value
    return result


def aggregate_report(report):
    """Keep public method names and aggregates, never user labels, options or paths.

    This reduces accidental disclosures. Even counts can be sensitive. This
    export has no differential privacy or anonymization guarantee.
    """
    settings = report["settings"]
    if settings["method"] not in METHODS or report["reference"] not in ("train", "holdout"):
        raise ValueError("无法识别摘要的合成方法或参照数据")
    result = {
        "method": settings["method"],
        "reference": report["reference"],
        "field_count": len(report["columns"]),
        "joint_fields": len(settings["joint"]),
        "balanced": bool(settings["balanced"]),
        "screened": bool(settings["screened"]),
        "calibrate": bool(settings["calibrate"] or settings["method"] == "tree-adaptive"),
        "guard_pairs": bool(settings["guard_pairs"] or settings["method"] == "tree-adaptive"),
        "avoid_matches": bool(settings["avoid_matches"]),
        "warning_count": len(report["warnings"]),
        "singleton_values": sum(int(row["singletons"]) for row in report["singleton_values"]),
        "reused_values": sum(int(row["reused"]) for row in report["singleton_values"]),
    }
    result.update(
        _numbers(
            report,
            (
                "train_rows",
                "train_groups",
                "holdout_groups",
                "merged_group_labels",
                "reference_rows",
                "synthetic_rows",
                "predictor_limit",
                "marginal_tv",
                "pair_tv",
                "missing_gap",
                "spearman_mae",
                "spearman_pairs",
                "matched_rows",
                "train_match",
                "unique_train_rows",
                "unique_matched_rows",
                "duplicate_rows",
                "holdout_matches",
                "natural_matches",
                "natural_match",
                "rejected_rows",
            ),
        )
    )
    if "tabpfn_activity" in report:
        result["tabpfn_activity"] = _numbers(
            report["tabpfn_activity"],
            (
                "context_rows",
                "fit_calls",
                "prediction_batches",
                "predicted_columns",
                "unmodeled_columns",
            ),
        )
    if "tabpfn_overlap" in report:
        result["tabpfn_overlap"] = _numbers(
            report["tabpfn_overlap"],
            (
                "context_rows",
                "other_rows",
                "context_matches",
                "other_matches",
                "both_matches",
                "natural_context_matches",
            ),
        )
    if "response" in report:
        result["response"] = _numbers(
            report["response"],
            (
                "pairs",
                "response_pairs",
                "response_tv",
                "answer_rate_mae",
                "answered_tv",
                "eligible_pairs",
                "empty_generated_pairs",
                "pattern_match",
                "natural_pattern",
                "singleton_patterns",
                "singleton_reused",
                "singleton_rate",
            ),
        )
    if "proximity" in report:
        p = report["proximity"]
        result["proximity"] = _numbers(p, ("reference_rows", "query_rows"))
        keys = ("nearest_train", "distance_auc", "distance_to_train", "distance_to_held")
        for group in ("synthetic", "control"):
            result["proximity"][group] = _numbers(p[group], keys)
    return result
