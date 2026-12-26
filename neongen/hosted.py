"""Dimension-only estimates for the optional hosted TabPFN-4 adapter."""

import os
from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class Quote:
    requests: int
    tokens: int
    remaining: int | None
    grouped: bool

    def check(self):
        if self.remaining is not None and self.tokens > self.remaining:
            raise RuntimeError(
                f"TabPFN-4 预计需要 {self.tokens:,} tokens，可用 {self.remaining:,}。"
                "已在上传前停止。"
            )


def _models(classes):
    """Price all potential non-constant nodes of the ten-way classification tree."""
    if classes <= 1:
        return 0
    if classes <= 10:
        return 1
    size = (classes + 9) // 10
    return 1 + sum(_models(min(size, classes - start)) for start in range(0, classes, size))


def plan(train_rows, classes, rows, batch_rows):
    """Count predictions by shape. No rows, names or labels cross the SDK boundary.

    Every optional sub-classifier is budgeted at the full context and output size.
    This also avoids sending small subgroup sizes to the metering endpoint.
    """
    shapes = Counter()
    varied = grouped = False
    for d, levels in enumerate(classes):
        if levels <= 1:
            continue
        if varied:
            grouped |= levels > 10
            count = _models(levels)
            for start in range(0, rows, batch_rows):
                shapes[train_rows, d, min(batch_rows, rows - start)] += count
        varied = True
    return shapes, grouped


def _remaining(usage):
    limits = []
    for period in ("daily", "monthly"):
        used = usage[f"{period}_tokens_used"]
        limit = usage[f"{period}_token_limit"]
        if type(used) is not int or type(limit) is not int or used < 0 or limit < -1:
            raise ValueError("Unexpected token quota")
        if limit != -1:
            limits.append(max(0, limit - used))
    return min(limits, default=None)


def estimate(train_rows, classes, rows, batch_rows):
    shapes, grouped = plan(train_rows, classes, rows, batch_rows)
    if not shapes:
        return Quote(0, 0, None, False)
    try:
        from tabpfn_client.api_models import EstimateCostRequest
        from tabpfn_client.client import ServiceClient
    except ImportError as exc:
        raise RuntimeError("请先安装 requirements-tabpfn4.txt 中的可选依赖") from exc

    # The SDK's public get_api_usage() returns a sentence with only one limit.
    # Use the pinned client's structured endpoints without initiating a fit/login.
    try:
        token = os.environ["TABPFN_TOKEN"].strip()
        if not token or ServiceClient.get_access_token() not in (None, token):
            raise ValueError("Unconfirmed SDK account")
        if str(ServiceClient.httpx_client.base_url).rstrip("/") != "https://api.priorlabs.ai":
            raise ValueError("Unconfirmed SDK endpoint")
        budget = _remaining(ServiceClient.get_api_usage(token))
        total = 0
        pricing = set()
        for (n, d, m), count in shapes.items():
            request = EstimateCostRequest(
                train_rows=n,
                raw_columns=d,
                test_rows=m,
                model_version="v4",
                operation="predict",
                n_estimators=1,
            )
            result = ServiceClient.estimate_cost(request, access_token=token)
            inputs = result.inputs
            if (
                (inputs.train_rows, inputs.raw_columns, inputs.test_rows) != (n, d, m)
                or inputs.model_version != "v4"
                or inputs.operation != "predict"
                or inputs.n_estimators != 1
                or type(result.estimated_cost) is not int
                or result.estimated_cost <= 0
                or not result.pricing_version
                or result.pricing_version == "legacy_v2"
            ):
                raise ValueError("Unsupported quote")
            pricing.add(result.pricing_version)
            total += count * result.estimated_cost
        if len(pricing) != 1:
            raise ValueError("Inconsistent pricing")
    except Exception:  # noqa: BLE001 - suppress SDK response details
        # SDK exception text may include request or account details.
        raise RuntimeError(
            "无法核对 TabPFN-4 报价或额度，未上传数据。请检查官方服务、密钥和 SDK 版本。"
        ) from None
    return Quote(shapes.total(), total, budget, grouped)
