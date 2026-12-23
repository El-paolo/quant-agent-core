"""
Phase-strategy orchestration: fetch → clean → walk-forward comparison.
"""

from typing import Any, Literal

from fina.data.cleaner import clean_prices
from fina.data.fetcher import fetch_close_prices
from fina.strategies.base import CostModel, Strategy
from fina.strategies.compare import WalkForwardConfig, compare_strategies
from fina.strategies.regime_hmm import RegimeFilterHMM
from fina.strategies.trend import TrendFollowing


def build_strategies(
    phases: list[str],
    trend_lookbacks: list[int],
    trend_rebalance: Literal["D", "M"],
    hmm_states: int,
    hmm_threshold: float,
    hmm_rebalance: Literal["D", "M"],
) -> list[Strategy[Any]]:
    """Instantiate the requested phases (buy and hold is added by the comparator)."""
    out: list[Strategy[Any]] = []
    if "trend" in phases:
        out.append(TrendFollowing(candidate_lookbacks=tuple(trend_lookbacks), rebalance=trend_rebalance))
    if "regime_hmm" in phases:
        out.append(
            RegimeFilterHMM(n_states=hmm_states, threshold=hmm_threshold, rebalance=hmm_rebalance)
        )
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
    hmm_rebalance: Literal["D", "M"] = "D",
    initial_train_years: int = 5,
    test_months: int = 12,
    commission_bps: float = 2.0,
    slippage_bps: float = 3.0,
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
    )
    config = WalkForwardConfig(
        initial_train_years=initial_train_years,
        test_months=test_months,
        costs=CostModel(commission_bps=commission_bps, slippage_bps=slippage_bps),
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
