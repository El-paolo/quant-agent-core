"""
Phase 2 — Time-series trend (momentum) with one parameter.

Rule: at the end of each month, be invested if the asset's return over the
last ``N`` months is positive, otherwise stay in cash. ``N`` is the only
parameter.

If several candidate values of ``N`` are given, :meth:`fit` picks the one with
the best in-sample Sharpe (net of costs) on the training data only. Every
candidate counts as a trial for the multiple-testing correction, so searching
more values makes it harder to call the result significant.

Reference: Moskowitz, Ooi & Pedersen (2012), "Time series momentum",
Journal of Financial Economics 104(2).
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from fina.backtest.strategy import simulate_strategy
from fina.core.exceptions import StrategyError
from fina.strategies.base import (
    TRADING_DAYS_PER_MONTH,
    Assumption,
    CostModel,
    Hypothesis,
    Rebalance,
    Strategy,
    apply_rebalance,
    require_prices,
)

_MAX_LOOKBACK_MONTHS = 36


@dataclass(frozen=True)
class TrendFit:
    """Fitted parameters of the trend rule."""

    lookback_months: int
    #: Per-candidate in-sample daily Sharpe ratios (used for the Deflated Sharpe Ratio).
    trial_sharpes: tuple[float, ...]


@dataclass(frozen=True)
class TrendFollowing(Strategy[TrendFit]):
    """Invested when the trailing N-month return is positive."""

    candidate_lookbacks: tuple[int, ...] = (12,)
    rebalance: Rebalance = "M"
    name: str = field(default="trend", init=False)
    phase: int = field(default=2, init=False)

    def __post_init__(self) -> None:
        if not self.candidate_lookbacks:
            raise StrategyError("At least one candidate lookback is required")
        if len(set(self.candidate_lookbacks)) != len(self.candidate_lookbacks):
            raise StrategyError("Candidate lookbacks must be unique")
        for n in self.candidate_lookbacks:
            if not 1 <= n <= _MAX_LOOKBACK_MONTHS:
                raise StrategyError(
                    f"Lookback must be between 1 and {_MAX_LOOKBACK_MONTHS} months, got {n}"
                )

    @property
    def hypothesis(self) -> Hypothesis:
        return Hypothesis(
            h0="El retorno del período siguiente no depende de si el retorno de los últimos N meses fue positivo.",
            h1="Cuando la tendencia pasada es positiva, el retorno siguiente es mayor que cuando es negativa.",
            test="Regresión del retorno mensual siguiente sobre la señal (0/1) fuera de muestra, "
            "con errores Newey-West, unilateral.",
        )

    @property
    def assumptions(self) -> tuple[Assumption, ...]:
        return (
            Assumption(
                key="persistence",
                statement="El signo del retorno pasado tiene poder predictivo sobre el retorno futuro.",
                plain="Es justamente lo que se pone a prueba: si no se cumple, la regla no aporta nada.",
                checked_by="Prueba de hipótesis de la estrategia (regresión predictiva).",
            ),
            Assumption(
                key="stable_parameter",
                statement="El N que funcionó en entrenamiento sigue siendo bueno en el período siguiente.",
                plain="Si el N elegido cambia mucho de un año a otro, la regla es frágil.",
                checked_by="Walk-forward: se reporta el N elegido en cada ventana.",
            ),
            Assumption(
                key="costs_known",
                statement="Los costos por cambio de posición son conocidos y constantes.",
                plain="Cada vez que entras o sales pagas comisión y deslizamiento; se descuentan siempre.",
                checked_by="Supuesto fijo del modelo de costos (no se prueba).",
            ),
            Assumption(
                key="overlap_dependence",
                statement="Las señales se solapan en el tiempo, así que las observaciones mensuales no son independientes.",
                plain="La señal de este mes y la del anterior comparten casi toda la historia, "
                "por eso se usan errores robustos.",
                checked_by="Errores Newey-West en la regresión predictiva.",
            ),
        )

    @property
    def n_trials(self) -> int:
        return len(self.candidate_lookbacks)

    def params(self) -> dict[str, object]:
        return {
            "candidate_lookbacks_months": list(self.candidate_lookbacks),
            "rebalance": self.rebalance,
        }

    def _signal(self, prices: pd.Series, lookback_months: int) -> pd.Series:
        lookback_days = lookback_months * TRADING_DAYS_PER_MONTH
        trailing = prices / prices.shift(lookback_days) - 1.0
        # NaN (not enough history yet) compares False → stay in cash.
        raw = (trailing > 0).astype(float)
        return apply_rebalance(raw, self.rebalance)

    def positions_for(self, prices: pd.Series, lookback_months: int) -> pd.Series:
        prices = require_prices(prices, min_obs=1)
        pos = self._signal(prices, lookback_months)
        pos.name = "position"
        return pos

    def fit(self, train_prices: pd.Series, costs: CostModel) -> TrendFit:
        prices = require_prices(train_prices)
        longest = max(self.candidate_lookbacks) * TRADING_DAYS_PER_MONTH
        if len(prices) <= longest + TRADING_DAYS_PER_MONTH:
            raise StrategyError(
                f"Training window too short: {len(prices)} days for a "
                f"{max(self.candidate_lookbacks)}-month lookback"
            )

        sharpes: list[float] = []
        for n in self.candidate_lookbacks:
            pos = self.positions_for(prices, n)
            # Evaluate every candidate on the same dates (after the longest warm-up).
            pos = pos.iloc[longest:]
            sim = simulate_strategy(
                pos,
                prices.iloc[longest:],
                commission_bps=costs.commission_bps,
                slippage_bps=costs.slippage_bps,
            )
            r = sim["daily_returns"]
            sd = float(r.std())
            sharpes.append(float(r.mean() / sd) if sd > 0 else 0.0)

        best = int(np.argmax(sharpes))
        return TrendFit(
            lookback_months=self.candidate_lookbacks[best],
            trial_sharpes=tuple(sharpes),
        )

    def positions(self, prices: pd.Series, fitted: TrendFit) -> pd.Series:
        return self.positions_for(prices, fitted.lookback_months)

    def trial_sharpes(self, fitted: TrendFit) -> tuple[float, ...]:
        return fitted.trial_sharpes

    @property
    def rebalance_frequency(self) -> Rebalance:
        return self.rebalance

    def describe_fit(self, fitted: TrendFit) -> dict[str, object]:
        return {
            "lookback_months": fitted.lookback_months,
            "in_sample_daily_sharpe_by_candidate": {
                str(n): round(s, 6)
                for n, s in zip(self.candidate_lookbacks, fitted.trial_sharpes, strict=True)
            },
        }
