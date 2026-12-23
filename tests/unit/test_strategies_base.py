"""Unit tests for fina.strategies.base and fina.strategies.buy_hold."""

import numpy as np
import pandas as pd
import pytest

from fina.core.exceptions import StrategyError
from fina.strategies.base import CostModel, apply_rebalance, decision_dates, require_prices
from fina.strategies.buy_hold import BuyAndHold


@pytest.fixture
def idx() -> pd.DatetimeIndex:
    return pd.bdate_range("2024-01-01", "2024-04-30")


class TestDecisionDates:
    def test_daily_allows_every_day(self, idx):
        assert decision_dates(idx, "D").all()

    def test_monthly_marks_last_trading_day_of_each_month(self, idx):
        mask = decision_dates(idx, "M")
        marked = list(idx[mask.to_numpy()].strftime("%Y-%m-%d"))
        assert marked == ["2024-01-31", "2024-02-29", "2024-03-29", "2024-04-30"]

    def test_last_observation_mid_month_is_not_a_decision(self):
        idx = pd.bdate_range("2024-01-01", "2024-02-14")
        mask = decision_dates(idx, "M")
        assert not mask.iloc[-1]
        assert mask.sum() == 1

    def test_holiday_month_end_uses_next_observation(self):
        # 2024-05-31 is missing (pretend holiday): 05-30 becomes the decision day.
        idx = pd.bdate_range("2024-05-01", "2024-06-10").drop(pd.Timestamp("2024-05-31"))
        mask = decision_dates(idx, "M")
        assert mask.loc[pd.Timestamp("2024-05-30")]

    def test_unknown_frequency_raises(self, idx):
        with pytest.raises(StrategyError):
            decision_dates(idx, "W")  # type: ignore[arg-type]


class TestApplyRebalance:
    def test_holds_between_month_ends(self, idx):
        signal = pd.Series(np.arange(len(idx)) % 2, index=idx, dtype=float)
        held = apply_rebalance(signal, "M")
        # Before the first month-end → cash.
        assert (held.loc[:"2024-01-30"] == 0).all()
        # Constant within February (equal to the Jan-31 signal).
        feb = held.loc["2024-02-01":"2024-02-28"]
        assert feb.nunique() == 1
        assert feb.iloc[0] == signal.loc["2024-01-31"]

    def test_daily_is_identity(self, idx):
        signal = pd.Series(1.0, index=idx)
        pd.testing.assert_series_equal(apply_rebalance(signal, "D"), signal)


class TestRequirePrices:
    def test_rejects_non_series(self):
        with pytest.raises(StrategyError):
            require_prices([1, 2, 3])

    def test_rejects_nan(self, idx):
        p = pd.Series(1.0, index=idx)
        p.iloc[3] = np.nan
        with pytest.raises(StrategyError, match="NaN"):
            require_prices(p)

    def test_rejects_non_positive(self, idx):
        p = pd.Series(1.0, index=idx)
        p.iloc[0] = 0.0
        with pytest.raises(StrategyError, match="positive"):
            require_prices(p)

    def test_rejects_non_datetime_index(self):
        with pytest.raises(StrategyError, match="DatetimeIndex"):
            require_prices(pd.Series([1.0, 2.0]))

    def test_rejects_unsorted(self, idx):
        p = pd.Series(1.0, index=idx[::-1])
        with pytest.raises(StrategyError, match="sorted"):
            require_prices(p)


class TestCostModel:
    def test_negative_costs_raise(self):
        with pytest.raises(StrategyError):
            CostModel(commission_bps=-1.0)


class TestBuyAndHold:
    def test_always_invested(self, sample_prices):
        s = BuyAndHold()
        fitted = s.fit(sample_prices, CostModel())
        pos = s.positions(sample_prices, fitted)
        assert (pos == 1.0).all()
        assert s.n_trials == 1
        assert s.params() == {}
        assert s.phase == 1

    def test_has_hypothesis_and_assumptions(self):
        s = BuyAndHold()
        assert "H0" not in s.hypothesis.h0  # plain text, not a label
        assert s.hypothesis.as_dict().keys() == {"h0", "h1", "test"}
        assert len(s.assumptions) >= 1
