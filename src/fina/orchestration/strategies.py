"""
Phase-strategy orchestration: fetch → clean → walk-forward comparison.
"""

from typing import Any, Literal

from fina.data.cleaner import clean_prices
from fina.data.fetcher import fetch_close_prices
from fina.strategies.account import WithdrawalPlan
from fina.strategies.base import CostModel, Strategy
from fina.strategies.compare import WalkForwardConfig, compare_strategies
from fina.strategies.overlays import DrawdownBrake, VolatilityTarget
from fina.strategies.regime_hmm import RegimeFilterHMM
from fina.strategies.trend import TrendFollowing


def build_strategies(
    phases: list[str],
    trend_lookbacks: list[int],
    trend_rebalance: Literal["D", "M"],
    hmm_states: int,
    hmm_threshold: float,
    hmm_rebalance: Literal["D", "M"],
    overlays: list[str] | None = None,
    drawdown_budget: float = 0.20,
    brake_threshold: float = 0.15,
    brake_reentry_months: int = 3,
) -> list[Strategy[Any]]:
    """
    Instantiate the requested phases (buy and hold is added by the comparator).

    For every phase, each requested overlay is added as its own variant, and
    both together when both are requested, so each can be compared with the
    plain version.
    """
    bases: list[Strategy[Any]] = []
    if "trend" in phases:
        bases.append(TrendFollowing(candidate_lookbacks=tuple(trend_lookbacks), rebalance=trend_rebalance))
    if "regime_hmm" in phases:
        bases.append(
            RegimeFilterHMM(n_states=hmm_states, threshold=hmm_threshold, rebalance=hmm_rebalance)
        )
    chosen = overlays or []
    out: list[Strategy[Any]] = []
    for base in bases:
        out.append(base)
        vol = VolatilityTarget(base, drawdown_budget=drawdown_budget) if "vol_target" in chosen else None
        if vol is not None:
            out.append(vol)
        if "drawdown_brake" in chosen:
            out.append(DrawdownBrake(base, threshold=brake_threshold, reentry_months=brake_reentry_months))
            if vol is not None:
                out.append(DrawdownBrake(vol, threshold=brake_threshold, reentry_months=brake_reentry_months))
    return out


def run_strategy_comparison(
    ticker: str,
    start: str,
    end: str | None = None,
    phases: list[str] | None = None,
    trend_lookbacks: list[int] | None = None,
    trend_rebalance: Literal["D", "M"] = "M",
    hmm_states: int = 2,
    hmm_threshold: float = 0.5,
    hmm_rebalance: Literal["D", "M"] = "M",
    overlays: list[str] | None = None,
    drawdown_budget: float = 0.20,
    brake_threshold: float = 0.15,
    brake_reentry_months: int = 3,
    loss_limit: float = 0.20,
    initial_train_years: int = 5,
    test_months: int = 12,
    commission_bps: float = 0.0,
    slippage_bps: float = 3.0,
    fixed_fee_per_order: float = 1.0,
    fx_spread_bps: float = 50.0,
    withdrawal_frequency: Literal["none", "Q", "Y"] = "none",
    withdrawal_fraction: float = 1.0,
    initial_capital: float = 10_000.0,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """
    Fetch prices and compare buy and hold against the selected phases.

    Raises:
        FetcherError: Data could not be fetched (HTTP 422 in route layer).
        StrategyError: Invalid configuration or not enough history (HTTP 422).
    """
    prices = clean_prices(fetch_close_prices(ticker, start=start, end=end))
    strategies = build_strategies(
        phases if phases is not None else ["trend", "regime_hmm"],
        trend_lookbacks if trend_lookbacks is not None else [12],
        trend_rebalance,
        hmm_states,
        hmm_threshold,
        hmm_rebalance,
        overlays=overlays,
        drawdown_budget=drawdown_budget,
        brake_threshold=brake_threshold,
        brake_reentry_months=brake_reentry_months,
    )
    config = WalkForwardConfig(
        initial_train_years=initial_train_years,
        test_months=test_months,
        costs=CostModel(
            commission_bps=commission_bps,
            slippage_bps=slippage_bps,
            fixed_fee_per_order=fixed_fee_per_order,
            fx_spread_bps=fx_spread_bps,
        ),
        loss_limit=loss_limit,
        withdrawals=WithdrawalPlan(frequency=withdrawal_frequency, fraction_of_profit=withdrawal_fraction),
        initial_capital=initial_capital,
        n_boot=n_boot,
        seed=seed,
    )
    result = compare_strategies(prices, strategies, config)

    warnings: list[str] = []
    outliers = int(prices.attrs.get("outlier_count", 0))
    if outliers:
        warnings.append(
            f"{outliers} precios marcados como atípicos (no se eliminaron); revisa splits o datos erróneos."
        )
    return {"ticker": str(prices.name or ticker), **result, "warnings": warnings}
