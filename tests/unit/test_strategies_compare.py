"""Unit tests for fina.strategies.compare (walk-forward comparison)."""

import json

import numpy as np
import pandas as pd
import pytest

from fina.core.exceptions import StrategyError
from fina.strategies.account import WithdrawalPlan
from fina.strategies.base import CostModel
from fina.strategies.overlays import DrawdownBrake, VolatilityTarget
from fina.strategies.buy_hold import BuyAndHold
from fina.strategies.compare import WalkForwardConfig, compare_strategies, make_folds
from fina.strategies.regime_hmm import RegimeFilterHMM
from fina.strategies.trend import TrendFollowing


@pytest.fixture(scope="module")
def prices() -> pd.Series:
    rng = np.random.default_rng(21)
    n = 252 * 8
    state = 0
    r = np.empty(n)
    for t in range(n):
        if rng.random() < 0.01:
            state = 1 - state
        r[t] = rng.normal(0.0005, 0.008) if state == 0 else rng.normal(-0.0008, 0.022)
    idx = pd.bdate_range("2012-01-02", periods=n)
    return pd.Series(100 * np.exp(np.cumsum(r)), index=idx, name="TEST")


@pytest.fixture(scope="module")
def result(prices) -> dict:
    cfg = WalkForwardConfig(n_boot=200, withdrawals=WithdrawalPlan("Y"))
    trend = TrendFollowing((3, 12))
    return compare_strategies(
        prices,
        [trend, VolatilityTarget(trend), DrawdownBrake(trend), RegimeFilterHMM()],
        cfg,
    )


class TestConfig:
    @pytest.mark.parametrize(
        "kwargs",
        [{"initial_train_years": 0}, {"test_months": 0}, {"initial_capital": 0.0}, {"alpha": 1.0}],
    )
    def test_invalid(self, kwargs):
        with pytest.raises(StrategyError):
            WalkForwardConfig(**kwargs)


class TestFolds:
    def test_expanding_non_overlapping(self, prices):
        folds = make_folds(pd.DatetimeIndex(prices.index), WalkForwardConfig())
        assert len(folds) == 3
        for f in folds:
            assert f.train_end < f.test_start <= f.test_end
        for a, b in zip(folds, folds[1:]):
            assert a.test_end < b.test_start
            assert b.train_end == a.test_end

    def test_too_short_history(self, prices):
        with pytest.raises(StrategyError, match="too short"):
            make_folds(pd.DatetimeIndex(prices.index[:500]), WalkForwardConfig())


class TestCompare:
    def test_buy_hold_first_and_always_present(self, result):
        names = [s["name"] for s in result["strategies"]]
        assert names == ["buy_hold", "trend", "trend+vol", "trend+brake", "regime_hmm"]
        assert result["strategies"][0]["beats_benchmark"] is None

    def test_json_serializable(self, result):
        json.dumps(result)

    def test_every_strategy_scored_the_same_way(self, result):
        keys = None
        for s in result["strategies"]:
            assert {"hypothesis", "assumptions", "metrics", "tests", "equity_curve", "verdict"} <= set(s)
            if keys is None:
                keys = set(s["metrics"])
            assert set(s["metrics"]) == keys

    def test_same_oos_dates_for_all(self, result):
        lengths = {len(s["equity_curve"]) for s in result["strategies"]}
        assert len(lengths) == 1
        assert result["oos_period"]["trading_days"] in lengths

    def test_challengers_have_all_tests(self, result):
        for s in result["strategies"][1:]:
            t = s["tests"]
            assert {
                "own_hypothesis",
                "mean_excess_vs_benchmark",
                "sharpe_vs_benchmark",
                "deflated_sharpe",
                "random_signals",
            } <= set(t)
            assert t["random_signals"]["applicable"] is True
            assert 0.0 < t["random_signals"]["p_value"] <= 1.0
            assert t["sharpe_vs_benchmark"]["p_value_holm"] >= t["sharpe_vs_benchmark"]["p_value"]
            assert isinstance(s["beats_benchmark"], bool)

    def test_trend_reports_choice_per_fold_and_trials(self, result):
        trend = result["strategies"][1]
        assert trend["n_trials"] == 2
        assert all(f["lookback_months"] in (3, 12) for f in trend["fits_by_fold"])
        assert trend["tests"]["own_hypothesis"]["frequency"] == "M"
        assert trend["tests"]["deflated_sharpe"]["n_trials"] == 2

    def test_hmm_reports_regime_generalization(self, result):
        hmm = result["strategies"][4]
        assert hmm["tests"]["regimes_generalize"]["n_folds"] == 3
        assert all("oos_loglik_gain_per_obs" in f for f in hmm["fits_by_fold"])

    def test_buy_hold_own_test_is_mean_return(self, result):
        assert result["strategies"][0]["tests"]["own_hypothesis"]["kind"] == "mean_return"

    def test_passing_buy_hold_explicitly_does_not_duplicate(self, prices):
        out = compare_strategies(prices, [BuyAndHold()], WalkForwardConfig(n_boot=200))
        assert [s["name"] for s in out["strategies"]] == ["buy_hold"]
        assert out["multiple_testing"]["n_tests"] == 0

    def test_duplicate_names_raise(self, prices):
        with pytest.raises(StrategyError, match="unique"):
            compare_strategies(prices, [TrendFollowing((3,)), TrendFollowing((6,))])

    def test_costs_reduce_active_strategy_return(self, prices):
        cheap = compare_strategies(
            prices, [TrendFollowing((1,))], WalkForwardConfig(costs=CostModel(0, 0), n_boot=200)
        )
        dear = compare_strategies(
            prices, [TrendFollowing((1,))], WalkForwardConfig(costs=CostModel(50, 50), n_boot=200)
        )
        assert (
            dear["strategies"][1]["metrics"]["total_return"]
            < cheap["strategies"][1]["metrics"]["total_return"]
        )


class TestSmallAccountFeatures:
    def test_risk_and_account_reported_for_all(self, result):
        for s in result["strategies"]:
            assert {"max_drawdown", "longest_recovery_days", "breached_loss_limit"} <= set(s["risk"])
            assert s["account"]["orders"] >= 1
            assert "withdrawals" in s
            assert s["withdrawals"]["total_wealth"] <= s["withdrawals"]["wealth_if_reinvested"] + 1e-6

    def test_overlays_compared_with_their_base(self, result):
        by_name = {s["name"]: s for s in result["strategies"]}
        for name in ("trend+vol", "trend+brake"):
            vs = by_name[name]["tests"]["vs_base_strategy"]
            assert vs["base"] == "trend"
            assert "p_value" in vs["sharpe"]
        assert "vs_base_strategy" not in by_name["trend"]["tests"]

    def test_vol_target_lowers_exposure(self, result):
        by_name = {s["name"]: s for s in result["strategies"]}
        assert by_name["trend+vol"]["exposure"] <= by_name["trend"]["exposure"]

    def test_config_reports_costs_and_limit(self, result):
        cfg = result["config"]
        assert cfg["fixed_fee_per_order"] == 1.0
        assert cfg["fx_spread_bps"] == 50.0
        assert cfg["loss_limit"] == 0.20
        assert cfg["withdrawal_frequency"] == "Y"
