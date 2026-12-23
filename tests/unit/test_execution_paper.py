"""Unit tests for fina.execution.paper (no network: the HTTP opener is faked)."""

import io
import json
import urllib.error

import numpy as np
import pandas as pd
import pytest

from fina.execution.paper import (
    PAPER_BASE_URL,
    AlpacaPaperClient,
    ExecutionConfig,
    ExecutionError,
    plan_rebalance,
    run_rebalance,
)
from fina.strategies.buy_hold import BuyAndHold
from fina.strategies.trend import TrendFollowing


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class FakeOpener:
    def __init__(self, equity="10000", market_value=None):
        self.requests = []
        self.equity = equity
        self.market_value = market_value

    def __call__(self, req):
        self.requests.append(req)
        path = req.full_url.removeprefix(PAPER_BASE_URL)
        if path == "/v2/account":
            return _Resp(json.dumps({"equity": self.equity}).encode())
        if path.startswith("/v2/positions/"):
            if self.market_value is None:
                raise urllib.error.HTTPError(req.full_url, 404, "not found", {}, None)
            return _Resp(json.dumps({"market_value": self.market_value}).encode())
        if path == "/v2/orders":
            return _Resp(json.dumps({"id": "abc", "status": "accepted"}).encode())
        raise AssertionError(path)


@pytest.fixture
def month_end_prices() -> pd.Series:
    idx = pd.bdate_range("2019-01-01", "2024-05-31")
    return pd.Series(100 * 1.0002 ** np.arange(len(idx)), index=idx)


@pytest.fixture
def cfg(tmp_path) -> ExecutionConfig:
    return ExecutionConfig(
        symbol="SPY",
        kill_switch_path=tmp_path / "STOP",
        log_path=tmp_path / "orders.jsonl",
    )


def _client(opener: FakeOpener) -> AlpacaPaperClient:
    return AlpacaPaperClient("key", "secret", opener=opener)


class TestPlan:
    def test_buy_to_target(self):
        plan = plan_rebalance("SPY", 0.6, 10_000, 1_000, 25)
        assert plan is not None
        assert plan.side == "buy" and plan.notional == pytest.approx(5_000)

    def test_sell_to_cash(self):
        plan = plan_rebalance("SPY", 0.0, 10_000, 4_000.555, 25)
        assert plan is not None
        assert plan.side == "sell" and plan.notional == pytest.approx(4_000.55)

    def test_small_change_skipped(self):
        assert plan_rebalance("SPY", 0.5, 10_000, 4_990, 25) is None

    @pytest.mark.parametrize("target", [-0.1, 1.2])
    def test_no_shorts_or_leverage(self, target):
        with pytest.raises(ExecutionError):
            plan_rebalance("SPY", target, 10_000, 0, 25)


class TestClient:
    def test_refuses_live_endpoint(self):
        with pytest.raises(ExecutionError, match="paper"):
            AlpacaPaperClient("k", "s", base_url="https://api.alpaca.markets")

    def test_requires_keys(self, monkeypatch):
        monkeypatch.delenv("FINA_ALPACA_KEY_ID", raising=False)
        monkeypatch.delenv("FINA_ALPACA_SECRET_KEY", raising=False)
        with pytest.raises(ExecutionError, match="missing"):
            AlpacaPaperClient.from_env()

    def test_order_request_shape(self):
        opener = FakeOpener()
        client = _client(opener)
        plan = plan_rebalance("SPY", 1.0, 10_000, 0, 25)
        assert client.submit(plan) == {"id": "abc", "status": "accepted"}
        req = opener.requests[-1]
        body = json.loads(req.data)
        assert body == {"symbol": "SPY", "notional": "10000.00", "side": "buy", "type": "market", "time_in_force": "day"}
        assert req.get_method() == "POST"
        assert req.headers["Apca-api-key-id"] == "key"

    def test_missing_position_is_zero(self):
        assert _client(FakeOpener()).market_value("SPY") == 0.0


class TestRun:
    def test_default_config_only_plans(self, month_end_prices, cfg):
        opener = FakeOpener()
        rec = run_rebalance(BuyAndHold(), month_end_prices, cfg, _client(opener))
        assert rec["action"] == "planned_only"
        assert all(r.get_method() == "GET" for r in opener.requests)
        logged = [json.loads(line) for line in cfg.log_path.read_text().splitlines()]
        assert logged[-1]["action"] == "planned_only"
        assert "secret" not in cfg.log_path.read_text()

    def test_enabled_submits(self, month_end_prices, tmp_path):
        cfg = ExecutionConfig("SPY", enabled=True, dry_run=False, kill_switch_path=tmp_path / "STOP", log_path=tmp_path / "log.jsonl")
        opener = FakeOpener()
        rec = run_rebalance(BuyAndHold(), month_end_prices, cfg, _client(opener))
        assert rec["action"] == "submitted"
        assert rec["order"]["status"] == "accepted"

    def test_kill_switch_blocks_everything(self, month_end_prices, tmp_path):
        cfg = ExecutionConfig("SPY", enabled=True, dry_run=False, kill_switch_path=tmp_path / "STOP", log_path=tmp_path / "log.jsonl")
        cfg.kill_switch_path.write_text("stop")
        opener = FakeOpener()
        rec = run_rebalance(BuyAndHold(), month_end_prices, cfg, _client(opener))
        assert rec["action"] == "stopped_by_kill_switch"
        assert opener.requests == []

    def test_skips_non_decision_dates(self, month_end_prices, cfg):
        opener = FakeOpener()
        rec = run_rebalance(TrendFollowing((3,)), month_end_prices.iloc[:-3], cfg, _client(opener))
        assert rec["action"] == "not_a_decision_date"
        assert opener.requests == []

    def test_no_change_when_already_at_target(self, month_end_prices, cfg):
        rec = run_rebalance(BuyAndHold(), month_end_prices, cfg, _client(FakeOpener(market_value="9990")))
        assert rec["action"] == "no_change"

    def test_invalid_symbol(self):
        with pytest.raises(ExecutionError):
            ExecutionConfig(symbol="SP Y")
