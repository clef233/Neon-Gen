"""Exercise the quota gate without any real tokens, data uploads or network."""

import sys
import types
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest

from neongen.__main__ import main
from neongen.engine import Options, estimate_hosted, generate_report
from neongen.hosted import Quote, estimate, plan
from tabpfn_generator import TabPFNGenerator


@pytest.fixture
def service(monkeypatch):
    monkeypatch.setenv("TABPFN_TOKEN", "dummy-env-token")
    sdk = Mock()
    sdk.get_access_token.return_value = None
    sdk.httpx_client.base_url = "https://api.priorlabs.ai/"
    sdk.get_api_usage.return_value = {
        "daily_tokens_used": 1000,
        "daily_token_limit": 50000,
        "monthly_tokens_used": 3000,
        "monthly_token_limit": 100000,
    }
    sdk.estimate_cost.side_effect = lambda request, **kwargs: types.SimpleNamespace(
        estimated_cost=12000, pricing_version="test", inputs=request
    )
    monkeypatch.setitem(
        sys.modules, "tabpfn_client.client", types.SimpleNamespace(ServiceClient=sdk)
    )
    monkeypatch.setitem(
        sys.modules,
        "tabpfn_client.api_models",
        types.SimpleNamespace(EstimateCostRequest=types.SimpleNamespace),
    )
    return sdk


def test_shapes_budget_whole_batches_and_depth_even_for_many_categories():
    # 21 labels need one router and seven three-class leaves.
    shapes, grouped = plan(512, [1, 4, 1, 21], 21000, 10000)
    assert shapes == {(512, 3, 10000): 16, (512, 3, 1000): 8}
    assert grouped
    assert plan(32, [12, 1, 2], 10, 10) == ({(32, 2, 10): 1}, False)
    assert plan(512, [3, 512], 2, 10)[0].total() == 101
    assert estimate(7, [1, 1, 7], 23, 8) == Quote(0, 0, None, False)


def test_dimensions_only_no_holdout_or_excluded_column_or_data(service):
    data = pd.DataFrame(
        {"omit": np.arange(40), "first": ["sensitive", "other"] * 20, "last": [1, 2] * 20}
    )
    data["household_key"] = np.arange(40) // 4
    opts = Options(
        method="tabpfn-v4",
        n_samples=20077,
        holdout=50,
        exclude=["omit"],
        holdout_group="household_key",
    )
    with patch.object(TabPFNGenerator, "_classifier", side_effect=AssertionError("no fit")):
        quote = estimate_hosted(data, opts, allow_remote=True)
    assert quote == Quote(3, 36000, 49000, False)
    quote.check()
    assert len(service.estimate_cost.call_args_list) == 2
    for call, size in zip(service.estimate_cost.call_args_list, [10000, 77], strict=True):
        assert vars(call.args[0]) == {
            "train_rows": 20,
            "test_rows": size,
            "raw_columns": 1,
            "model_version": "v4",
            "operation": "predict",
            "n_estimators": 1,
        }
    with pytest.raises(ValueError, match="allow-remote"):
        estimate_hosted(data, opts)
    with pytest.raises(ValueError, match="TabPFN-4"):
        estimate_hosted(data, Options(), allow_remote=True)


@pytest.mark.parametrize("pool", ["daily", "monthly"])
def test_quota_shortfall_before_first_fit(service, pool):
    usage = service.get_api_usage.return_value
    usage[f"{pool}_token_limit"] = usage[f"{pool}_tokens_used"] + 8000
    with (
        patch.object(TabPFNGenerator, "_classifier") as classifier,
        pytest.raises(RuntimeError, match="12,000.*8,000.*上传前"),
    ):
        generate_report(
            pd.DataFrame({"x": [1, 2], "y": [3, 4]}),
            Options(method="tabpfn-v4"),
            allow_remote=True,
        )
    classifier.assert_not_called()


def test_malformed_or_failed_budget_is_never_treated_as_unlimited(service):
    service.get_api_usage.return_value["daily_token_limit"] = -1
    assert estimate(32, [2, 3], 10, 10).remaining == 97000
    service.get_api_usage.return_value["monthly_token_limit"] = -1
    assert estimate(32, [2, 3], 10, 10).remaining is None
    service.get_api_usage.return_value["daily_tokens_used"] = None
    with pytest.raises(RuntimeError, match="未上传"):
        estimate(32, [2, 3], 10, 10)
    service.get_api_usage.side_effect = RuntimeError("dummy-env-token")
    with pytest.raises(RuntimeError, match="未上传") as exc:
        estimate(32, [2, 3], 10, 10)
    assert "dummy-env-token" not in str(exc.value)


def test_refuse_misdirected_tokens_and_cross_account_usage(service):
    service.httpx_client.base_url = "https://example.org"
    with pytest.raises(RuntimeError):
        estimate(32, [2, 3], 10, 10)
    service.httpx_client.base_url = "https://api.priorlabs.ai/"
    service.get_access_token.return_value = "another-account"
    with pytest.raises(RuntimeError):
        estimate(32, [2, 3], 10, 10)
    service.get_api_usage.assert_not_called()


def test_inconsistent_quotes_and_sanitized_inference_error(service):
    normal = service.estimate_cost.side_effect
    service.estimate_cost.side_effect = lambda request, **kwargs: types.SimpleNamespace(
        estimated_cost=1000, pricing_version="legacy_v2", inputs=request
    )
    with pytest.raises(RuntimeError, match="未上传"):
        estimate(32, [2, 3], 10, 10)
    service.estimate_cost.side_effect = normal
    data = pd.DataFrame({"x": [1, 2], "y": [3, 4]})
    with (
        patch.object(TabPFNGenerator, "_classifier", side_effect=RuntimeError("dummy-env-token")),
        pytest.raises(RuntimeError, match="已.*计费") as exc,
    ):
        generate_report(data, Options(method="tabpfn-v4"), allow_remote=True)
    assert "dummy-env-token" not in str(exc.value)


def test_cli_estimate_only_is_explicit_and_never_materializes_results(tmp_path, service, capsys):
    input_path = tmp_path / "test.csv"
    input_path.write_text("a,b\n1,3\n2,4\n", encoding="utf-8")
    args = [str(input_path), "--estimate-only", "--method", "tabpfn-v4"]
    for extra in (
        [],
        ["--allow-remote", "-o", "file.csv"],
        ["--allow-remote", "--report", "x.json"],
    ):
        with pytest.raises(SystemExit):
            main([*args, *extra])
    service.get_api_usage.assert_not_called()
    with patch("neongen.__main__.generate_report") as gen:
        main([*args, "--allow-remote"])
        gen.assert_not_called()
    out = capsys.readouterr().out
    assert "12,000" in out and "49,000" in out and "dummy-env-token" not in out
    assert list(tmp_path.iterdir()) == [input_path]
