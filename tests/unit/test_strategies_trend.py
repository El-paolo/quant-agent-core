"""Unit tests for fina.strategies.trend."""

import numpy as np
import pandas as pd
import pytest

from fina.core.exceptions import StrategyError
from fina.strategies.base import CostModel, decision_dates
from fina.strategies.trend import TrendFollowing


@pytest.fixture
def long_prices() -> pd.Series:
    idx = pd.bdate_range("2012-01-02", periods=252 * 6)
    rng = np.random.default_rng(7)
    return pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, len(idx)))), index=idx)


class TestConfig:
    @pytest.mark.parametrize("lookbacks", [(), (0,), (37,), (3, 3)])
    def test_invalid_lookbacks(self, lookbacks):
        with pytest.raises(StrategyError):
            TrendFollowing(candidate_lookbacks=lookbacks)

    def test_n_trials_counts_candidates(self):
        assert TrendFollowing((3, 6, 12)).n_trials == 3
        assert TrendFollowing().n_trials == 1


class TestPositions:
    def test_invested_in_uptrend_cash_in_downtrend(self):
        idx = pd.bdate_range("2020-01-01", periods=600)
        up = np.linspace(100, 200, 300)
        down = np.linspace(200, 80, 300)
        prices = pd.Series(np.concatenate([up, down]), index=idx)
        s = TrendFollowing((3,))
        pos = s.positions_for(prices, 3)
        assert pos.iloc[200] == 1.0  # well into the uptrend
        assert pos.iloc[-1] == 0.0  # well into the downtrend

    def test_cash_before_enough_history(self, long_prices):
        pos = TrendFollowing((12,)).positions_for(long_prices, 12)
        assert (pos.iloc[: 12 * 21] == 0.0).all()

    def test_monthly_rule_changes_only_on_month_ends(self, long_prices):
        pos = TrendFollowing((3,), rebalance="M").positions_for(long_prices, 3)
        changes = pos.diff().fillna(0.0) != 0
        mask = decision_dates(pd.DatetimeIndex(pos.index), "M")
        assert (~changes | mask).all()

    def test_positions_are_causal(self, long_prices):
        s = TrendFollowing((6,))
        full = s.positions_for(long_prices, 6)
        cut = long_prices.index[900]
        partial = s.positions_for(long_prices.loc[:cut], 6)
        # Drop the last point: it may be a month-end only in the full series' calendar view.
        pd.testing.assert_series_equal(full.loc[partial.index[:-1]], partial.iloc[:-1])


class TestFit:
    def test_picks_a_candidate_and_reports_trials(self, long_prices):
        s = TrendFollowing((3, 6, 12))
        fitted = s.fit(long_prices, CostModel())
        assert fitted.lookback_months in (3, 6, 12)
        assert len(fitted.trial_sharpes) == 3
        assert fitted.trial_sharpes[s.candidate_lookbacks.index(fitted.lookback_months)] == max(
            fitted.trial_sharpes
        )
        desc = s.describe_fit(fitted)
        assert desc["lookback_months"] == fitted.lookback_months
        assert s.trial_sharpes(fitted) == fitted.trial_sharpes

    def test_training_too_short_raises(self, long_prices):
        with pytest.raises(StrategyError, match="too short"):
            TrendFollowing((12,)).fit(long_prices.iloc[:260], CostModel())

    def test_higher_costs_never_raise_in_sample_sharpe(self, long_prices):
        s = TrendFollowing((1,))
        cheap = s.fit(long_prices, CostModel(0.0, 0.0)).trial_sharpes[0]
        dear = s.fit(long_prices, CostModel(50.0, 50.0)).trial_sharpes[0]
        assert dear <= cheap
