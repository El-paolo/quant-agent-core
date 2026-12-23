"""
Common interface for phase strategies.

Every strategy in this package is a small, frozen configuration object with:

- as few parameters as possible (each one is a degree of freedom that can be
  overfitted),
- an explicit statistical hypothesis (H0 / H1) and the test that checks it,
- the list of statistical assumptions it relies on, written in plain language,
- ``fit`` (uses training data only) and ``positions`` (causal: the position on
  day *t* uses prices up to and including *t* only).

Because all strategies share this interface, the walk-forward evaluator in
:mod:`fina.strategies.compare` can run and score them identically, so results
are directly comparable across strategies and over time.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal

import pandas as pd

from fina.core.exceptions import StrategyError

TRADING_DAYS_PER_MONTH = 21
Rebalance = Literal["D", "M"]


@dataclass(frozen=True)
class Hypothesis:
    """The claim a strategy makes, stated so it can be rejected."""

    h0: str
    h1: str
    test: str

    def as_dict(self) -> dict[str, str]:
        return {"h0": self.h0, "h1": self.h1, "test": self.test}


@dataclass(frozen=True)
class Assumption:
    """A statistical assumption and how the module checks it."""

    key: str
    statement: str
    plain: str
    checked_by: str

    def as_dict(self) -> dict[str, str]:
        return {
            "key": self.key,
            "statement": self.statement,
            "plain": self.plain,
            "checked_by": self.checked_by,
        }


@dataclass(frozen=True)
class CostModel:
    """
    Trading costs for a small retail account.

    - ``commission_bps`` / ``slippage_bps``: proportional cost per unit of
      position change (spread, market impact, percentage commissions).
    - ``fixed_fee_per_order``: flat fee per order in account currency. For a
      small account this can dominate, so it is modelled separately.
    - ``fx_spread_bps``: cost of converting local currency (e.g. CLP) to the
      asset's currency (e.g. USD), charged on the initial deposit and on every
      withdrawal.

    The defaults are placeholders, not a quote from any broker: replace them
    with your broker's and bank's actual numbers.
    """

    commission_bps: float = 0.0
    slippage_bps: float = 3.0
    fixed_fee_per_order: float = 1.0
    fx_spread_bps: float = 50.0

    def __post_init__(self) -> None:
        if min(self.commission_bps, self.slippage_bps, self.fixed_fee_per_order, self.fx_spread_bps) < 0:
            raise StrategyError("Costs must be non-negative")

    @property
    def proportional_rate(self) -> float:
        """Proportional cost per unit of position change, as a fraction."""
        return (self.commission_bps + self.slippage_bps) / 10_000


class Strategy[P](ABC):
    """
    Base class for all phase strategies.

    ``P`` is the type of the fitted parameters returned by :meth:`fit`.
    """

    #: Short machine name, e.g. ``"trend"``.
    name: str
    #: Phase number in the learning path (1 = baseline).
    phase: int

    @property
    @abstractmethod
    def hypothesis(self) -> Hypothesis:
        """The hypothesis this strategy tests."""

    @property
    @abstractmethod
    def assumptions(self) -> tuple[Assumption, ...]:
        """Statistical assumptions the strategy relies on."""

    @property
    @abstractmethod
    def n_trials(self) -> int:
        """Number of configurations searched when fitting (for multiple-testing corrections)."""

    @abstractmethod
    def params(self) -> dict[str, object]:
        """The configuration of this strategy (not the fitted values)."""

    @abstractmethod
    def fit(self, train_prices: pd.Series, costs: CostModel) -> P:
        """Fit using training prices only. Must not see test data."""

    @abstractmethod
    def positions(self, prices: pd.Series, fitted: P) -> pd.Series:
        """
        Daily target positions (0 = cash, 1 = fully invested) for every date in ``prices``.

        Must be causal: the value at date *t* may only depend on ``prices[:t]``.
        """

    @abstractmethod
    def describe_fit(self, fitted: P) -> dict[str, object]:
        """JSON-friendly summary of fitted parameters (e.g. the chosen lookback)."""

    def trial_sharpes(self, fitted: P) -> tuple[float, ...]:
        """In-sample per-period Sharpe of every configuration tried in ``fit`` (empty if none searched)."""
        return ()

    @property
    def rebalance_frequency(self) -> Rebalance:
        """How often the strategy may change position; used to pick the test frequency."""
        return "D"


def decision_dates(index: pd.DatetimeIndex, rebalance: Rebalance) -> pd.Series:
    """
    Boolean mask of the dates on which a strategy may change its position.

    ``"D"`` allows changes every day. ``"M"`` allows changes only on the last
    trading day of each month. A date counts as month-end if the next
    observation falls in a different month, or (for the final observation,
    where the next day is unknown) if it is the last business day of its month.
    The rule depends only on the calendar, so it never peeks at future prices.
    """
    if rebalance == "D":
        return pd.Series(True, index=index)
    if rebalance != "M":
        raise StrategyError(f"Unknown rebalance frequency '{rebalance}'")

    return period_ends(index, "M")


def period_ends(index: pd.DatetimeIndex, freq: Literal["M", "Q", "Y"]) -> pd.Series:
    """
    Boolean mask of the last trading day of each month, quarter or year.

    A date counts if the next observation falls in a different period, or (for
    the final observation) if it is the last business day of its period.
    """
    alias = {"M": "M", "Q": "Q", "Y": "Y"}[freq]
    periods = pd.Series(index.to_period(alias), index=index)
    mask = periods.shift(-1) != periods
    if len(index) > 0:
        last = index[-1]
        offset = {
            "M": pd.offsets.BMonthEnd(0),
            "Q": pd.offsets.BQuarterEnd(0),
            "Y": pd.offsets.BYearEnd(0),
        }[freq]
        mask.iloc[-1] = bool(last == last + offset)
    return mask.astype(bool)


def apply_rebalance(signal: pd.Series, rebalance: Rebalance) -> pd.Series:
    """
    Hold the signal between decision dates.

    The signal is sampled on decision dates and carried forward. Before the
    first decision date the strategy is in cash (0).
    """
    mask = decision_dates(pd.DatetimeIndex(signal.index), rebalance)
    held = signal.where(mask).ffill().fillna(0.0)
    return held.astype(float)


def require_prices(prices: object, min_obs: int = 2) -> pd.Series:
    """Validate a price series used by a strategy."""
    if not isinstance(prices, pd.Series):
        raise StrategyError("prices must be a pandas Series")
    if not isinstance(prices.index, pd.DatetimeIndex):
        raise StrategyError("prices must have a DatetimeIndex")
    if len(prices) < min_obs:
        raise StrategyError(f"Need at least {min_obs} prices, got {len(prices)}")
    if prices.isna().any():
        raise StrategyError("prices contain NaN values; clean them first")
    if (prices <= 0).any():
        raise StrategyError("prices must be strictly positive")
    if not prices.index.is_monotonic_increasing:
        raise StrategyError("prices index must be sorted ascending")
    return prices.astype(float)
