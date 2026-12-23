"""
Walk-forward comparison of phase strategies.

Every strategy goes through exactly the same pipeline, so the numbers are
comparable:

1. Split history into expanding-window folds: train on everything before the
   fold, test on the next ``test_months``. Each fold's test window is never
   seen while fitting that fold.
2. Fit on train, compute causal positions, keep only the test-window part.
3. Stitch the out-of-sample (OOS) positions of all folds together and
   simulate once, net of the same costs.
4. Score with the same metrics and the same tests, against buy and hold.
5. Correct for testing several strategies at once (Holm) and for parameter
   search inside a strategy (Deflated Sharpe Ratio).
6. Placebo check: compare each strategy with copies of itself whose timing is
   shifted at random (same exposure, same trades, same costs).
"""

from collections.abc import Sequence
from typing import Any
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from fina.backtest.metrics import compute_backtest_metrics
from fina.backtest.strategy import simulate_strategy
from fina.core.exceptions import StrategyError
from fina.strategies.account import WithdrawalPlan, simulate_account
from fina.strategies.base import CostModel, Strategy, decision_dates, require_prices
from fina.strategies.buy_hold import BuyAndHold
from fina.strategies.overlays import DrawdownBrake, VolatilityTarget
from fina.strategies.regime_hmm import HMMFit, RegimeFilterHMM, forward_filter
from fina.strategies.risk import drawdown_episodes, recovery_summary
from fina.strategies.stats import (
    data_diagnostics,
    deflated_sharpe_ratio,
    holm_adjust,
    newey_west_mean_test,
    predictive_regression,
    random_signal_test,
    sharpe_difference_bootstrap,
)


@dataclass(frozen=True)
class WalkForwardConfig:
    """Settings shared by every strategy in a comparison."""

    initial_train_years: int = 5
    test_months: int = 12
    costs: CostModel = field(default_factory=CostModel)
    initial_capital: float = 10_000.0
    bootstrap_block: int = 21
    n_boot: int = 2000
    seed: int = 0
    alpha: float = 0.05
    loss_limit: float = 0.20
    withdrawals: WithdrawalPlan = field(default_factory=WithdrawalPlan)

    def __post_init__(self) -> None:
        if self.initial_train_years < 1:
            raise StrategyError("initial_train_years must be >= 1")
        if self.test_months < 1:
            raise StrategyError("test_months must be >= 1")
        if self.initial_capital <= 0:
            raise StrategyError("initial_capital must be positive")
        if not 0.0 < self.alpha < 1.0:
            raise StrategyError("alpha must be in (0, 1)")
        if not 0.0 < self.loss_limit < 1.0:
            raise StrategyError("loss_limit must be in (0, 1)")

    def as_dict(self) -> dict[str, object]:
        return {
            "initial_train_years": self.initial_train_years,
            "test_months": self.test_months,
            "commission_bps": self.costs.commission_bps,
            "slippage_bps": self.costs.slippage_bps,
            "fixed_fee_per_order": self.costs.fixed_fee_per_order,
            "fx_spread_bps": self.costs.fx_spread_bps,
            "loss_limit": self.loss_limit,
            "withdrawal_frequency": self.withdrawals.frequency,
            "withdrawal_fraction_of_profit": self.withdrawals.fraction_of_profit,
            "initial_capital": self.initial_capital,
            "bootstrap_block": self.bootstrap_block,
            "n_boot": self.n_boot,
            "seed": self.seed,
            "alpha": self.alpha,
        }


@dataclass(frozen=True)
class Fold:
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp

    def as_dict(self) -> dict[str, str]:
        return {
            "train_end": str(self.train_end.date()),
            "test_start": str(self.test_start.date()),
            "test_end": str(self.test_end.date()),
        }


def make_folds(index: pd.DatetimeIndex, config: WalkForwardConfig) -> list[Fold]:
    """Expanding-window folds over trading dates."""
    if len(index) == 0:
        raise StrategyError("Empty price index")
    folds: list[Fold] = []
    boundary = index[0] + pd.DateOffset(years=config.initial_train_years)
    while True:
        test_dates = index[index >= boundary]
        if len(test_dates) == 0:
            break
        test_start = test_dates[0]
        limit = boundary + pd.DateOffset(months=config.test_months)
        in_test = index[(index >= test_start) & (index < limit)]
        train_dates = index[index < test_start]
        if len(train_dates) == 0 or len(in_test) == 0:
            break
        folds.append(Fold(train_end=train_dates[-1], test_start=test_start, test_end=in_test[-1]))
        boundary = limit
    if not folds:
        raise StrategyError(
            f"History too short for a {config.initial_train_years}-year initial training window"
        )
    return folds


@dataclass
class _OOSRun:
    positions: pd.Series
    fits: list[dict[str, object]]
    trial_variances: list[float]
    hmm_loglik_gains: list[float]


def _run_walk_forward(
    strategy: Strategy[Any],
    prices: pd.Series,
    folds: Sequence[Fold],
    costs: CostModel,
) -> _OOSRun:
    pieces: list[pd.Series] = []
    fits: list[dict[str, object]] = []
    trial_vars: list[float] = []
    ll_gains: list[float] = []

    for i, fold in enumerate(folds):
        train = prices[prices.index <= fold.train_end]
        fitted = strategy.fit(train, costs)
        upto = prices[prices.index <= fold.test_end]
        pos = strategy.positions(upto, fitted)
        if i == 0:
            # Include the last training day so the first test day earns a return.
            pieces.append(pos[(pos.index >= fold.train_end)])
        else:
            pieces.append(pos[(pos.index >= fold.test_start)])

        info: dict[str, object] = {**fold.as_dict(), **strategy.describe_fit(fitted)}
        trials = strategy.trial_sharpes(fitted)
        if len(trials) > 1:
            trial_vars.append(float(np.var(trials, ddof=1)))

        if isinstance(strategy, RegimeFilterHMM) and isinstance(fitted, HMMFit):
            log_r = np.log(upto).diff().dropna()
            train_r = log_r[log_r.index <= fold.train_end].to_numpy()
            test_r = log_r[log_r.index >= fold.test_start].to_numpy()
            probs, _ = forward_filter(train_r, fitted)
            gain = strategy.oos_loglik_gain(test_r, fitted, prior=probs[-1])
            ll_gains.append(gain)
            info["oos_loglik_gain_per_obs"] = round(gain, 6)

        fits.append(info)

    positions = pd.concat(pieces)
    positions = positions[~positions.index.duplicated(keep="last")].astype(float)
    return _OOSRun(positions=positions, fits=fits, trial_variances=trial_vars, hmm_loglik_gains=ll_gains)


def _curve(series: pd.Series) -> list[dict[str, object]]:
    return [{"date": str(d.date()), "value": round(float(v), 4)} for d, v in series.items()]


def _own_hypothesis_test(
    strategy: Strategy[Any],
    prices: pd.Series,
    positions: pd.Series,
    strategy_returns: pd.Series,
) -> dict[str, object]:
    if isinstance(strategy, BuyAndHold):
        return {"kind": "mean_return", **newey_west_mean_test(strategy_returns.iloc[1:], "greater")}

    freq = strategy.rebalance_frequency
    idx = pd.DatetimeIndex(positions.index)
    if freq == "M":
        mask = decision_dates(idx, "M")
        sample = idx[mask.to_numpy()]
    else:
        sample = idx
    p = prices.reindex(sample)
    next_ret = (p.shift(-1) / p - 1.0)
    signal = positions.reindex(sample)
    result = predictive_regression(next_ret, signal, alternative="greater")
    return {"kind": "predictive_regression", "frequency": freq, **result}


def compare_strategies(
    prices: pd.Series,
    strategies: Sequence[Strategy[Any]],
    config: WalkForwardConfig | None = None,
) -> dict[str, object]:
    """
    Run every strategy through the same walk-forward pipeline and score it.

    Buy and hold is always included (and always first) because it is the
    benchmark. Returns a JSON-friendly dict.
    """
    cfg = config or WalkForwardConfig()
    prices = require_prices(prices, min_obs=300)
    folds = make_folds(pd.DatetimeIndex(prices.index), cfg)

    ordered: list[Strategy[Any]] = [BuyAndHold()]
    ordered += [s for s in strategies if not isinstance(s, BuyAndHold)]
    names = [s.name for s in ordered]
    if len(set(names)) != len(names):
        raise StrategyError(f"Strategy names must be unique, got {names}")

    runs: dict[str, _OOSRun] = {}
    sims: dict[str, dict] = {}
    for strat in ordered:
        run = _run_walk_forward(strat, prices, folds, cfg.costs)
        oos_prices = prices.reindex(run.positions.index)
        account = simulate_account(run.positions, oos_prices, cfg.initial_capital, cfg.costs)
        trades = simulate_strategy(run.positions, oos_prices)["trades"]
        sims[strat.name] = {
            "equity_curve": account.equity,
            "daily_returns": account.daily_returns,
            "trades": trades,
            "account": account,
        }
        if cfg.withdrawals.frequency != "none":
            sims[strat.name]["with_withdrawals"] = simulate_account(
                run.positions, oos_prices, cfg.initial_capital, cfg.costs, cfg.withdrawals
            )
        runs[strat.name] = run

    bench = sims["buy_hold"]
    oos_index = bench["daily_returns"].index
    asset_returns = prices.reindex(oos_index).pct_change().dropna()

    results: list[dict[str, object]] = []
    vs_bench_p: dict[str, float] = {}
    for strat in ordered:
        sim = sims[strat.name]
        run = runs[strat.name]
        r = sim["daily_returns"]
        metrics = compute_backtest_metrics(
            equity_curve=sim["equity_curve"],
            daily_returns=r,
            trades=sim["trades"],
            benchmark_equity=bench["equity_curve"],
            benchmark_returns=bench["daily_returns"],
            initial_capital=cfg.initial_capital,
        )
        entry: dict[str, object] = {
            "name": strat.name,
            "phase": strat.phase,
            "params": strat.params(),
            "n_trials": strat.n_trials,
            "hypothesis": strat.hypothesis.as_dict(),
            "assumptions": [a.as_dict() for a in strat.assumptions],
            "fits_by_fold": run.fits,
            "metrics": metrics["strategy"],
            "exposure": round(float(run.positions.mean()), 4),
            "position_changes": int((run.positions.diff().abs() > 0).sum()),
            "equity_curve": _curve(sim["equity_curve"]),
            "risk": recovery_summary(sim["equity_curve"], cfg.loss_limit),
            "drawdown_episodes": drawdown_episodes(sim["equity_curve"], min_depth=0.10),
            "account": sim["account"].summary(),
        }
        if "with_withdrawals" in sim:
            wres = sim["with_withdrawals"]
            yearly = wres.withdrawals[wres.withdrawals > 0]
            entry["withdrawals"] = {
                **wres.summary(),
                "wealth_if_reinvested": sim["account"].summary()["total_wealth"],
                "events": [
                    {"date": str(d.date()), "amount_after_fx": round(float(v), 2)} for d, v in yearly.items()
                ],
            }

        tests: dict[str, object] = {
            "own_hypothesis": _own_hypothesis_test(strat, prices, run.positions, r),
        }
        if not isinstance(strat, BuyAndHold):
            tests["mean_excess_vs_benchmark"] = newey_west_mean_test(
                (r - bench["daily_returns"]).iloc[1:], "greater"
            )
            boot = sharpe_difference_bootstrap(
                r.iloc[1:],
                bench["daily_returns"].iloc[1:],
                block_length=cfg.bootstrap_block,
                n_boot=cfg.n_boot,
                seed=cfg.seed,
            )
            tests["sharpe_vs_benchmark"] = boot
            tests["random_signals"] = random_signal_test(
                prices.reindex(oos_index).pct_change().fillna(0.0),
                run.positions,
                cost_rate=(cfg.costs.commission_bps + cfg.costs.slippage_bps) / 10_000,
                n_sims=cfg.n_boot,
                seed=cfg.seed,
            )
            vs_bench_p[strat.name] = float(boot["p_value"])
            trial_var = float(np.mean(run.trial_variances)) if run.trial_variances else 0.0
            tests["deflated_sharpe"] = deflated_sharpe_ratio(r.iloc[1:], strat.n_trials, trial_var)
        if isinstance(strat, (VolatilityTarget, DrawdownBrake)) and strat.base.name in sims:
            base_sim = sims[strat.base.name]
            vs_base = sharpe_difference_bootstrap(
                r.iloc[1:],
                base_sim["daily_returns"].iloc[1:],
                block_length=cfg.bootstrap_block,
                n_boot=cfg.n_boot,
                seed=cfg.seed,
            )
            base_dd = recovery_summary(base_sim["equity_curve"], cfg.loss_limit)["max_drawdown"]
            own_dd = recovery_summary(sim["equity_curve"], cfg.loss_limit)["max_drawdown"]
            tests["vs_base_strategy"] = {
                "base": strat.base.name,
                "sharpe": vs_base,
                "max_drawdown_base": base_dd,
                "max_drawdown_overlay": own_dd,
                "drawdown_reduced": bool(own_dd > base_dd),
            }
        if run.hmm_loglik_gains:
            gains = np.asarray(run.hmm_loglik_gains)
            tests["regimes_generalize"] = {
                "mean_oos_loglik_gain_per_obs": float(gains.mean()),
                "folds_with_gain": int((gains > 0).sum()),
                "n_folds": len(gains),
                "holds": bool(gains.mean() > 0),
            }
        entry["tests"] = tests
        results.append(entry)

    holm = holm_adjust(vs_bench_p)
    for entry in results:
        name = str(entry["name"])
        if name in holm:
            adj = holm[name]
            tests = entry["tests"]
            assert isinstance(tests, dict)
            tests["sharpe_vs_benchmark"]["p_value_holm"] = adj
            significant = bool(adj == adj and adj < cfg.alpha)
            entry["beats_benchmark"] = significant
            entry["verdict"] = (
                "Supera a comprar y mantener en Sharpe con significancia estadística, "
                "incluso corrigiendo por haber probado varias estrategias."
                if significant
                else "No hay evidencia suficiente de que supere a comprar y mantener en Sharpe "
                "fuera de muestra (no se rechaza H0)."
            )
        else:
            entry["beats_benchmark"] = None
            entry["verdict"] = "Es la referencia: todas las demás se comparan contra esta."

    return {
        "config": cfg.as_dict(),
        "oos_period": {
            "start": str(oos_index[0].date()),
            "end": str(oos_index[-1].date()),
            "trading_days": int(len(oos_index)),
        },
        "folds": [f.as_dict() for f in folds],
        "data_diagnostics": data_diagnostics(asset_returns),
        "strategies": results,
        "multiple_testing": {
            "method": "Holm-Bonferroni sobre los p-valores del bootstrap de Sharpe vs. comprar y mantener",
            "n_tests": len(vs_bench_p),
            "alpha": cfg.alpha,
        },
    }
