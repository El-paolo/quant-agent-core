"""
Account-level simulation for a small retail investor.

Unlike :func:`fina.backtest.strategy.simulate_strategy`, which charges only a
proportional cost, this simulator walks the account day by day so it can
charge what matters for a small account:

- a fixed fee per order (its weight grows as the account shrinks),
- proportional costs (spread, slippage),
- the CLP→USD conversion spread on the initial deposit and on withdrawals,
- optional scheduled withdrawals of profits.

It returns *time-weighted* daily returns (what the statistical tests use) and
the cash-flow view (equity and money withdrawn).
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from fina.core.exceptions import StrategyError
from fina.strategies.base import CostModel, period_ends

WithdrawalFrequency = Literal["none", "Q", "Y"]


@dataclass(frozen=True)
class WithdrawalPlan:
    """
    Withdraw part of the profit above the starting principal on a fixed calendar.

    Only profit above the principal is withdrawn, so nothing comes out while
    the account is below where it started (a high-water rule on principal).
    """

    frequency: WithdrawalFrequency = "none"
    fraction_of_profit: float = 1.0

    def __post_init__(self) -> None:
        if self.frequency not in ("none", "Q", "Y"):
            raise StrategyError("withdrawal frequency must be 'none', 'Q' or 'Y'")
        if not 0.0 < self.fraction_of_profit <= 1.0:
            raise StrategyError("fraction_of_profit must be in (0, 1]")


@dataclass(frozen=True)
class AccountResult:
    daily_returns: pd.Series
    equity: pd.Series
    withdrawals: pd.Series
    fees_paid: float
    orders: int
    principal: float

    def summary(self) -> dict[str, float | int]:
        withdrawn = float(self.withdrawals.sum())
        final = float(self.equity.iloc[-1])
        return {
            "principal_after_fx": round(self.principal, 2),
            "final_equity": round(final, 2),
            "total_withdrawn_after_fx": round(withdrawn, 2),
            "total_wealth": round(final + withdrawn, 2),
            "fees_paid": round(self.fees_paid, 2),
            "orders": self.orders,
            "n_withdrawals": int((self.withdrawals > 0).sum()),
        }


def simulate_account(
    positions: pd.Series,
    prices: pd.Series,
    initial_capital: float,
    costs: CostModel,
    withdrawals: WithdrawalPlan | None = None,
) -> AccountResult:
    """
    Simulate an account that holds ``positions[t]`` (fraction of equity in the
    asset, 0..1) from the close of day *t* to the close of day *t+1*.

    Returns:
        AccountResult with time-weighted daily returns (net of all trading
        costs, unaffected by withdrawals), the equity path, and withdrawals
        (already converted back to local currency, net of the FX spread).
    """
    if initial_capital <= 0:
        raise StrategyError("initial_capital must be positive")
    common = positions.index.intersection(prices.index)
    if len(common) < 2:
        raise StrategyError("Need at least 2 common dates between positions and prices")
    pos = positions.reindex(common).fillna(0.0).to_numpy(dtype=float)
    if np.any(pos < 0) or np.any(pos > 1.0 + 1e-9):
        raise StrategyError("Positions must be between 0 (cash) and 1 (fully invested)")
    px = prices.reindex(common).to_numpy(dtype=float)
    asset_r = np.concatenate([[0.0], px[1:] / px[:-1] - 1.0])

    plan = withdrawals or WithdrawalPlan()
    w_mask = (
        np.zeros(len(common), dtype=bool)
        if plan.frequency == "none"
        else period_ends(pd.DatetimeIndex(common), plan.frequency).to_numpy().copy()
    )
    w_mask[0] = False

    fx = costs.fx_spread_bps / 10_000
    principal = initial_capital * (1.0 - fx)
    equity = principal
    prev_pos = 0.0
    fees = 0.0
    orders = 0
    rets = np.zeros(len(common))
    eq_path = np.zeros(len(common))
    wd = np.zeros(len(common))

    for t in range(len(common)):
        start = equity
        gross = equity * (1.0 + prev_pos * asset_r[t])
        dpos = pos[t] - prev_pos
        cost = 0.0
        if abs(dpos) > 1e-12 and gross > 0:
            cost = abs(dpos) * gross * costs.proportional_rate + costs.fixed_fee_per_order
            orders += 1
        after = max(gross - cost, 0.0)
        fees += min(cost, gross)
        rets[t] = after / start - 1.0 if start > 0 else 0.0

        if w_mask[t] and after > principal:
            amount = (after - principal) * plan.fraction_of_profit
            # Selling to raise cash is one more order if the account is invested.
            extra = costs.fixed_fee_per_order if pos[t] > 0 else 0.0
            after = max(after - amount - extra, 0.0)
            fees += extra
            orders += 1 if extra > 0 else 0
            wd[t] = amount * (1.0 - fx)

        equity = after
        eq_path[t] = equity
        prev_pos = pos[t]

    idx = pd.DatetimeIndex(common)
    return AccountResult(
        daily_returns=pd.Series(rets, index=idx, name="daily_return"),
        equity=pd.Series(eq_path, index=idx, name="equity"),
        withdrawals=pd.Series(wd, index=idx, name="withdrawal"),
        fees_paid=fees,
        orders=orders,
        principal=principal,
    )
