"""POST /strategies/compare/ — walk-forward comparison of phase strategies."""

import asyncio

from fastapi import APIRouter, HTTPException

from fina.api.schemas import StrategyCompareRequest, StrategyCompareResponse
from fina.core.exceptions import BacktestError, FetcherError, MetricsError, ValidationError
from fina.orchestration.strategies import run_strategy_comparison

router = APIRouter(tags=["strategies"])


@router.post("/compare/", response_model=StrategyCompareResponse)
async def compare_phases(request: StrategyCompareRequest) -> StrategyCompareResponse:
    """
    Compare buy and hold against the trend rule and/or the HMM regime filter.

    Every strategy is fitted and tested with the same expanding walk-forward,
    the same costs and the same tests, so the results are comparable.
    """
    if len(request.tickers) > 1:
        raise HTTPException(status_code=422, detail="Strategy comparison takes one ticker.")

    try:
        result = await asyncio.to_thread(
            run_strategy_comparison,
            ticker=request.first_ticker,
            start=request.start,
            end=request.end,
            phases=request.phases,
            trend_lookbacks=request.trend_lookbacks,
            trend_rebalance=request.trend_rebalance,
            hmm_states=request.hmm_states,
            hmm_threshold=request.hmm_threshold,
            hmm_rebalance=request.hmm_rebalance,
            overlays=request.overlays,
            drawdown_budget=request.drawdown_budget,
            brake_threshold=request.brake_threshold,
            brake_reentry_months=request.brake_reentry_months,
            loss_limit=request.loss_limit,
            initial_train_years=request.initial_train_years,
            test_months=request.test_months,
            commission_bps=request.commission_bps,
            slippage_bps=request.slippage_bps,
            fixed_fee_per_order=request.fixed_fee_per_order,
            fx_spread_bps=request.fx_spread_bps,
            withdrawal_frequency=request.withdrawal_frequency,
            withdrawal_fraction=request.withdrawal_fraction,
            initial_capital=request.initial_capital,
            n_boot=request.n_boot,
            seed=request.seed,
        )
    except (FetcherError, BacktestError, MetricsError, ValidationError) as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception:
        raise HTTPException(status_code=500, detail="Internal strategy comparison error")

    return StrategyCompareResponse(**result)
