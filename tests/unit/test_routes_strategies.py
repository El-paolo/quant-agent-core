"""Unit tests for POST /strategies/compare/. The orchestration layer is mocked."""

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from fina.api.main import create_app
from fina.core.config import Settings
from fina.core.exceptions import FetcherError, StrategyError

_MOCK = {
    "ticker": "SPY",
    "config": {"initial_train_years": 5},
    "oos_period": {"start": "2015-01-02", "end": "2024-12-31", "trading_days": 2500},
    "folds": [{"train_end": "2014-12-31", "test_start": "2015-01-02", "test_end": "2015-12-31"}],
    "data_diagnostics": {},
    "strategies": [{"name": "buy_hold"}],
    "multiple_testing": {"n_tests": 0},
    "warnings": [],
}

_BODY = {"ticker": "spy", "start": "2005-01-01"}


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app(Settings(llm_provider="ollama")))


class TestCompareRoute:
    @patch("fina.api.routes.strategies.run_strategy_comparison")
    def test_happy_path(self, mock_run, client):
        mock_run.return_value = _MOCK
        resp = client.post("/strategies/compare/", json=_BODY)
        assert resp.status_code == 200
        assert resp.json()["ticker"] == "SPY"
        kwargs = mock_run.call_args.kwargs
        assert kwargs["ticker"] == "SPY"
        assert kwargs["phases"] == ["trend", "regime_hmm"]
        assert kwargs["commission_bps"] == 2.0

    @pytest.mark.parametrize("exc", [StrategyError("short"), FetcherError("bad ticker")])
    @patch("fina.api.routes.strategies.run_strategy_comparison")
    def test_domain_errors_are_422(self, mock_run, exc, client):
        mock_run.side_effect = exc
        assert client.post("/strategies/compare/", json=_BODY).status_code == 422

    @patch("fina.api.routes.strategies.run_strategy_comparison")
    def test_unexpected_error_is_500(self, mock_run, client):
        mock_run.side_effect = RuntimeError("boom")
        assert client.post("/strategies/compare/", json=_BODY).status_code == 500

    @pytest.mark.parametrize(
        "extra",
        [
            {"phases": ["options"]},
            {"trend_lookbacks": []},
            {"trend_lookbacks": [3, 3]},
            {"trend_lookbacks": [40]},
            {"hmm_states": 4},
            {"hmm_threshold": 1.0},
            {"start": "01-01-2005"},
            {"commission_bps": -1},
            {"trend_rebalance": "W"},
        ],
    )
    def test_validation_errors(self, extra, client):
        assert client.post("/strategies/compare/", json={**_BODY, **extra}).status_code == 422

    def test_multiple_tickers_rejected(self, client):
        resp = client.post("/strategies/compare/", json={**_BODY, "ticker": ["SPY", "QQQ"]})
        assert resp.status_code == 422


class TestOrchestration:
    @patch("fina.orchestration.strategies.compare_strategies")
    @patch("fina.orchestration.strategies.fetch_close_prices")
    def test_builds_requested_phases(self, mock_fetch, mock_compare, sample_prices):
        from fina.orchestration.strategies import run_strategy_comparison

        mock_fetch.return_value = sample_prices
        mock_compare.return_value = {"strategies": []}
        out = run_strategy_comparison("TEST", "2020-01-01", phases=["trend"], trend_lookbacks=[3, 6])
        strategies = mock_compare.call_args.args[1]
        assert [s.name for s in strategies] == ["trend"]
        assert strategies[0].candidate_lookbacks == (3, 6)
        assert out["ticker"] == "TEST"
        assert isinstance(out["warnings"], list)
