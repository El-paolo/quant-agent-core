"""Unit tests for fina.strategies.overlays."""

import numpy as np
import pandas as pd
import pytest

from fina.core.exceptions import StrategyError
from fina.strategies.base import CostModel
from fina.strategies.buy_hold import BuyAndHold
from fina.strategies.overlays import DrawdownBrake, VolatilityTarget
from fina.strategies.trend import TrendFollowing


@pytest.fixture(scope="module")
def prices() -> pd.Series:
    rng = np.random.default_rng(31)
    n = 252 * 6
    vol = np.where((np.arange(n) // 250) % 2 == 0, 0.008, 0.025)  # calm / turbulent years
    r = rng.normal(0.0003, vol)
    return pd.Series(100 * np.exp(np.cumsum(r)), index=pd.bdate_range("2012-01-02", periods=n))


class TestVolatilityTarget:
    def test_name_and_trials(self):
        v = VolatilityTarget(TrendFollowing((3, 12)))
        assert v.name == "trend+vol"
        assert v.n_trials == 2 * len(v.target_grid)
        assert v.rebalance_frequency == "M"

    @pytest.mark.parametrize(
        "kwargs",
        [{"drawdown_budget": 0.0}, {"safety_margin": 0.0}, {"target_grid": ()}, {"lookback_days": 5}, {"buffer": 1.0}],
    )
    def test_invalid(self, kwargs):
        with pytest.raises(StrategyError):
            VolatilityTarget(BuyAndHold(), **kwargs)

    def test_never_levered_and_smaller_in_turbulence(self, prices):
        v = VolatilityTarget(BuyAndHold(), target_grid=(0.10,), buffer=0.0)
        fit = v.fit(prices, CostModel())
        pos = v.positions(prices, fit)
        assert pos.max() <= 1.0 and pos.min() >= 0.0
        calm = pos.iloc[100:240].mean()
        turbulent = pos.iloc[350:490].mean()
        assert turbulent < calm

    def test_calibration_respects_budget_in_sample(self, prices):
        v = VolatilityTarget(BuyAndHold(), drawdown_budget=0.20)
        fit = v.fit(prices, CostModel())
        chosen = v.target_grid.index(fit.target_vol)
        assert fit.grid_drawdowns[chosen] >= -0.20 * v.safety_margin or fit.target_vol == min(v.target_grid)
        assert set(v.describe_fit(fit)["in_sample_max_drawdown_by_target"]) == {str(t) for t in v.target_grid}

    def test_buffer_reduces_resizing(self, prices):
        no_buf = VolatilityTarget(BuyAndHold(), target_grid=(0.10,), buffer=0.0)
        buf = VolatilityTarget(BuyAndHold(), target_grid=(0.10,), buffer=0.2)
        c0 = (no_buf.positions(prices, no_buf.fit(prices, CostModel())).diff().abs() > 0).sum()
        c1 = (buf.positions(prices, buf.fit(prices, CostModel())).diff().abs() > 0).sum()
        assert c1 < c0

    def test_causal(self, prices):
        v = VolatilityTarget(TrendFollowing((3,)))
        fit = v.fit(prices.iloc[:900], CostModel())
        full = v.positions(prices, fit)
        part = v.positions(prices.iloc[:1100], fit)
        pd.testing.assert_series_equal(full.iloc[:1099], part.iloc[:-1])


class TestDrawdownBrake:
    def test_exits_after_fall_and_reenters_on_recovery(self):
        idx = pd.bdate_range("2020-01-01", periods=500)
        path = np.concatenate([np.linspace(100, 120, 100), np.linspace(120, 80, 100), np.linspace(80, 130, 300)])
        p = pd.Series(path, index=idx)
        b = DrawdownBrake(BuyAndHold(), threshold=0.15, reentry_months=3)
        pos = b.positions(p, b.fit(p, CostModel()))
        # Falls 15% from 120 (≈102) around day 145 → cash shortly after.
        assert pos.iloc[160] == 0.0
        assert pos.iloc[-1] == 1.0
        # Re-entry only at a month-end.
        first_back = pos[(pos.index > idx[160]) & (pos == 1.0)].index[0]
        assert first_back == first_back + pd.offsets.BMonthEnd(0)

    def test_limits_drawdown_of_base(self):
        idx = pd.bdate_range("2020-01-01", periods=400)
        p = pd.Series(np.concatenate([np.linspace(100, 50, 200), np.linspace(50, 60, 200)]), index=idx)
        b = DrawdownBrake(BuyAndHold(), threshold=0.10)
        pos = b.positions(p, b.fit(p, CostModel()))
        eq = (1 + pos.shift(1).fillna(0) * p.pct_change().fillna(0)).cumprod()
        assert (eq / eq.cummax() - 1).min() > -0.15

    def test_no_extra_trials_and_name(self):
        b = DrawdownBrake(VolatilityTarget(TrendFollowing((3, 6))))
        assert b.name == "trend+vol+brake"
        assert b.n_trials == VolatilityTarget(TrendFollowing((3, 6))).n_trials

    @pytest.mark.parametrize("kwargs", [{"threshold": 0.0}, {"threshold": 1.0}, {"reentry_months": 0}])
    def test_invalid(self, kwargs):
        with pytest.raises(StrategyError):
            DrawdownBrake(BuyAndHold(), **kwargs)

    def test_causal(self, prices):
        b = DrawdownBrake(BuyAndHold(), threshold=0.10)
        fit = b.fit(prices, CostModel())
        full = b.positions(prices, fit)
        part = b.positions(prices.iloc[:1000], fit)
        pd.testing.assert_series_equal(full.iloc[:999], part.iloc[:-1])
