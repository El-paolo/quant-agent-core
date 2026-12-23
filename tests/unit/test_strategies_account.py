"""Unit tests for fina.strategies.account and fina.strategies.risk."""

import numpy as np
import pandas as pd
import pytest

from fina.core.exceptions import StrategyError
from fina.strategies.account import WithdrawalPlan, simulate_account
from fina.strategies.base import CostModel, period_ends
from fina.strategies.risk import drawdown_episodes, recovery_summary

FREE = CostModel(commission_bps=0.0, slippage_bps=0.0, fixed_fee_per_order=0.0, fx_spread_bps=0.0)


def _prices(values: list[float]) -> pd.Series:
    return pd.Series(values, index=pd.bdate_range("2020-01-01", periods=len(values)), dtype=float)


class TestSimulateAccount:
    def test_frictionless_buy_and_hold_tracks_price(self):
        p = _prices([100, 110, 99, 121])
        res = simulate_account(pd.Series(1.0, index=p.index), p, 1000.0, FREE)
        assert res.equity.iloc[-1] == pytest.approx(1210.0)
        assert res.orders == 1

    def test_cash_earns_nothing(self):
        p = _prices([100, 200, 50])
        res = simulate_account(pd.Series(0.0, index=p.index), p, 1000.0, FREE)
        assert res.equity.iloc[-1] == pytest.approx(1000.0)
        assert res.orders == 0

    def test_fixed_fee_charged_per_order(self):
        p = _prices([100] * 6)
        pos = pd.Series([1, 1, 0, 0, 1, 1], index=p.index, dtype=float)
        costs = CostModel(0.0, 0.0, fixed_fee_per_order=2.0, fx_spread_bps=0.0)
        res = simulate_account(pos, p, 1000.0, costs)
        assert res.orders == 3
        assert res.equity.iloc[-1] == pytest.approx(994.0)
        assert res.fees_paid == pytest.approx(6.0)

    def test_fixed_fee_hurts_small_accounts_more(self):
        p = _prices([100] * 6)
        pos = pd.Series([1, 0, 1, 0, 1, 0], index=p.index, dtype=float)
        costs = CostModel(0.0, 0.0, fixed_fee_per_order=1.0, fx_spread_bps=0.0)
        small = simulate_account(pos, p, 500.0, costs).equity.iloc[-1] / 500.0
        large = simulate_account(pos, p, 50_000.0, costs).equity.iloc[-1] / 50_000.0
        assert small < large

    def test_fx_spread_on_deposit(self):
        p = _prices([100, 100])
        costs = CostModel(0.0, 0.0, 0.0, fx_spread_bps=100.0)
        res = simulate_account(pd.Series(0.0, index=p.index), p, 1000.0, costs)
        assert res.principal == pytest.approx(990.0)

    def test_rejects_leverage_and_shorts(self):
        p = _prices([100, 101])
        with pytest.raises(StrategyError):
            simulate_account(pd.Series(1.5, index=p.index), p, 1000.0, FREE)
        with pytest.raises(StrategyError):
            simulate_account(pd.Series(-1.0, index=p.index), p, 1000.0, FREE)

    def test_invalid_capital(self):
        p = _prices([100, 101])
        with pytest.raises(StrategyError):
            simulate_account(pd.Series(1.0, index=p.index), p, 0.0, FREE)


class TestWithdrawals:
    def _rising(self) -> pd.Series:
        idx = pd.bdate_range("2020-01-01", "2022-12-31")
        return pd.Series(100 * 1.0004 ** np.arange(len(idx)), index=idx)

    def test_yearly_withdrawals_take_only_profit(self):
        p = self._rising()
        pos = pd.Series(1.0, index=p.index)
        res = simulate_account(pos, p, 1000.0, FREE, WithdrawalPlan("Y"))
        events = res.withdrawals[res.withdrawals > 0]
        assert len(events) == 3  # end of 2020, 2021, 2022
        # After each withdrawal the account is back at its principal.
        for d in events.index:
            assert res.equity.loc[d] == pytest.approx(1000.0)

    def test_wealth_split_between_equity_and_withdrawals(self):
        p = self._rising()
        pos = pd.Series(1.0, index=p.index)
        keep = simulate_account(pos, p, 1000.0, FREE).summary()["total_wealth"]
        take = simulate_account(pos, p, 1000.0, FREE, WithdrawalPlan("Y")).summary()["total_wealth"]
        assert take < keep  # withdrawn money stops compounding

    def test_time_weighted_returns_ignore_withdrawals(self):
        p = self._rising()
        pos = pd.Series(1.0, index=p.index)
        a = simulate_account(pos, p, 1000.0, FREE).daily_returns
        b = simulate_account(pos, p, 1000.0, FREE, WithdrawalPlan("Y")).daily_returns
        np.testing.assert_allclose(a.to_numpy(), b.to_numpy())

    def test_nothing_withdrawn_below_principal(self):
        idx = pd.bdate_range("2020-01-01", "2021-12-31")
        p = pd.Series(100 * 0.9995 ** np.arange(len(idx)), index=idx)
        res = simulate_account(pd.Series(1.0, index=p.index), p, 1000.0, FREE, WithdrawalPlan("Y"))
        assert res.withdrawals.sum() == 0

    @pytest.mark.parametrize("kwargs", [{"frequency": "M"}, {"fraction_of_profit": 0.0}, {"fraction_of_profit": 1.5}])
    def test_invalid_plan(self, kwargs):
        with pytest.raises(StrategyError):
            WithdrawalPlan(**kwargs)


class TestPeriodEnds:
    def test_year_and_quarter_ends(self):
        idx = pd.bdate_range("2020-01-01", "2021-06-30")
        years = idx[period_ends(idx, "Y").to_numpy()]
        quarters = idx[period_ends(idx, "Q").to_numpy()]
        assert [str(d.date()) for d in years] == ["2020-12-31"]
        assert len(quarters) == 6


class TestRisk:
    def test_episode_depth_and_recovery(self):
        eq = _prices([100, 120, 90, 100, 125, 130])
        eps = drawdown_episodes(eq, min_depth=0.1)
        assert len(eps) == 1
        assert eps[0]["depth"] == pytest.approx(-0.25)
        assert eps[0]["days_to_trough"] == 1
        assert eps[0]["days_to_recover"] == 2
        assert eps[0]["recovery_date"] is not None

    def test_unrecovered_episode(self):
        eq = _prices([100, 80, 85])
        eps = drawdown_episodes(eq, min_depth=0.1)
        assert eps[0]["recovery_date"] is None
        assert eps[0]["days_to_recover"] is None
        assert eps[0]["days_underwater"] == 2

    def test_shallow_dips_ignored(self):
        assert drawdown_episodes(_prices([100, 98, 101]), min_depth=0.05) == []

    def test_recovery_summary_flags_loss_limit(self):
        s = recovery_summary(_prices([100, 75, 70, 101]), loss_limit=0.2)
        assert s["max_drawdown"] == pytest.approx(-0.3)
        assert s["breached_loss_limit"] is True
        assert s["days_beyond_loss_limit"] == 2
        assert s["longest_recovery_days"] == 1
        assert s["currently_underwater"] is False

    def test_empty(self):
        assert drawdown_episodes(pd.Series(dtype=float)) == []
