"""
Risk overlays that wrap any phase strategy.

They are built for an investor with a loss limit (e.g. "I can tolerate a 20%
fall") rather than for a fund with a return target:

- :class:`VolatilityTarget` scales the position down when the market is
  turbulent, calibrated so that the in-sample drawdown stays inside a budget.
  Long-only and never above 100% invested (no leverage).
- :class:`DrawdownBrake` steps out to cash after the strategy falls a set
  amount from its peak and steps back in once the asset's trend recovers.

References:
    Moreira, A. & Muir, T. (2017). "Volatility-Managed Portfolios."
        Journal of Finance 72(4).
    Carver, R. (2015). *Systematic Trading*. Harriman House (volatility
        targeting and position buffering for individual traders).
    Cederburg, S., O'Doherty, M., Wang, F. & Yan, X. (2020). "On the
        performance of volatility-managed portfolios." Journal of Financial
        Economics 138(1) — evidence that the benefit is weaker out of sample.
    Kaminski, K. & Lo, A. (2014). "When do stop-loss rules stop losses?"
        Journal of Financial Markets 18 — stops help when returns trend and
        cost return when prices follow a random walk.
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
    decision_dates,
    require_prices,
)

_TRADING_DAYS = 252


@dataclass(frozen=True, eq=False)
class VolTargetFit:
    base_fit: object
    target_vol: float
    #: In-sample max drawdown and daily Sharpe for every target tried.
    grid_drawdowns: tuple[float, ...]
    grid_sharpes: tuple[float, ...]


@dataclass(frozen=True)
class VolatilityTarget(Strategy[VolTargetFit]):
    """Scale the base position by target_vol / realized_vol, capped at 100%."""

    base: Strategy[object]
    drawdown_budget: float = 0.20
    safety_margin: float = 0.75
    target_grid: tuple[float, ...] = (0.05, 0.075, 0.10, 0.125, 0.15, 0.20, 0.25)
    lookback_days: int = 63
    buffer: float = 0.10
    name: str = field(default="", init=False)
    phase: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if not 0.0 < self.drawdown_budget < 1.0:
            raise StrategyError("drawdown_budget must be in (0, 1)")
        if not 0.0 < self.safety_margin <= 1.0:
            raise StrategyError("safety_margin must be in (0, 1]")
        if not self.target_grid or any(t <= 0 for t in self.target_grid):
            raise StrategyError("target_grid must hold positive volatilities")
        if self.lookback_days < 10:
            raise StrategyError("lookback_days must be >= 10")
        if not 0.0 <= self.buffer < 1.0:
            raise StrategyError("buffer must be in [0, 1)")
        object.__setattr__(self, "name", f"{self.base.name}+vol")
        object.__setattr__(self, "phase", self.base.phase)

    @property
    def hypothesis(self) -> Hypothesis:
        return Hypothesis(
            h0="Ajustar el tamaño según la volatilidad no mejora la relación retorno/riesgo de la estrategia base.",
            h1="Bajar la exposición cuando el mercado está agitado mejora el Sharpe y reduce la caída máxima.",
            test="Bootstrap por bloques de la diferencia de Sharpe contra la estrategia base, fuera de muestra, "
            "y comparación de caídas máximas.",
        )

    @property
    def assumptions(self) -> tuple[Assumption, ...]:
        return self.base.assumptions + (
            Assumption(
                key="vol_persistence",
                statement="La volatilidad de los últimos meses predice la del mes siguiente.",
                plain="Si el mercado estuvo agitado, probablemente siga agitado un tiempo; por eso conviene "
                "reducir el tamaño antes de que llegue lo peor.",
                checked_by="Ljung-Box sobre retornos al cuadrado (diagnóstico de datos).",
            ),
            Assumption(
                key="budget_transfer",
                statement="La caída máxima calibrada en entrenamiento se parece a la de fuera de muestra.",
                plain="Se calibra para caer como máximo un 75% del límite en entrenamiento, dejando margen, "
                "porque las caídas futuras suelen ser peores que las pasadas.",
                checked_by="Caída máxima fuera de muestra reportada contra tu límite.",
            ),
        )

    @property
    def n_trials(self) -> int:
        return self.base.n_trials * len(self.target_grid)

    @property
    def rebalance_frequency(self) -> Rebalance:
        return self.base.rebalance_frequency

    def params(self) -> dict[str, object]:
        return {
            "base": self.base.name,
            "base_params": self.base.params(),
            "drawdown_budget": self.drawdown_budget,
            "safety_margin": self.safety_margin,
            "target_grid": list(self.target_grid),
            "lookback_days": self.lookback_days,
            "buffer": self.buffer,
        }

    def _scaled(self, prices: pd.Series, base_pos: pd.Series, target_vol: float) -> pd.Series:
        log_r = np.log(prices).diff()
        realized = log_r.rolling(self.lookback_days, min_periods=self.lookback_days).std() * np.sqrt(
            _TRADING_DAYS
        )
        scale = (target_vol / realized).clip(upper=1.0)
        desired = (base_pos * scale).where(realized.notna(), 0.0).fillna(0.0)

        mask = decision_dates(pd.DatetimeIndex(prices.index), self.base.rebalance_frequency).to_numpy()
        held = np.zeros(len(desired))
        current = 0.0
        d = desired.to_numpy()
        b = base_pos.to_numpy()
        for i in range(len(d)):
            if mask[i] or (b[i] == 0.0 and current != 0.0):
                # Always follow the base into or out of cash; otherwise only
                # resize when the change is worth an order (buffering).
                switching = (current == 0.0) != (d[i] == 0.0)
                if switching or abs(d[i] - current) > self.buffer:
                    current = float(round(d[i], 4))
            held[i] = current
        return pd.Series(held, index=prices.index, name="position")

    def fit(self, train_prices: pd.Series, costs: CostModel) -> VolTargetFit:
        prices = require_prices(train_prices)
        base_fit = self.base.fit(prices, costs)
        base_pos = self.base.positions(prices, base_fit)
        limit = self.drawdown_budget * self.safety_margin
        dds: list[float] = []
        sharpes: list[float] = []
        for target in self.target_grid:
            pos = self._scaled(prices, base_pos, target)
            sim = simulate_strategy(
                pos,
                prices,
                commission_bps=costs.commission_bps,
                slippage_bps=costs.slippage_bps,
            )
            eq = sim["equity_curve"]
            dds.append(float((eq / eq.cummax() - 1.0).min()))
            r = sim["daily_returns"]
            sd = float(r.std())
            sharpes.append(float(r.mean() / sd) if sd > 0 else 0.0)
        ok = [t for t, dd in zip(self.target_grid, dds, strict=True) if dd >= -limit]
        target = max(ok) if ok else min(self.target_grid)
        return VolTargetFit(
            base_fit=base_fit,
            target_vol=target,
            grid_drawdowns=tuple(dds),
            grid_sharpes=tuple(sharpes),
        )

    def positions(self, prices: pd.Series, fitted: VolTargetFit) -> pd.Series:
        prices = require_prices(prices, min_obs=1)
        base_pos = self.base.positions(prices, fitted.base_fit)
        return self._scaled(prices, base_pos, fitted.target_vol)

    def trial_sharpes(self, fitted: VolTargetFit) -> tuple[float, ...]:
        return self.base.trial_sharpes(fitted.base_fit) + fitted.grid_sharpes

    def describe_fit(self, fitted: VolTargetFit) -> dict[str, object]:
        return {
            **self.base.describe_fit(fitted.base_fit),
            "target_vol": fitted.target_vol,
            "in_sample_max_drawdown_by_target": {
                str(t): round(dd, 4) for t, dd in zip(self.target_grid, fitted.grid_drawdowns, strict=True)
            },
        }


@dataclass(frozen=True, eq=False)
class BrakeFit:
    base_fit: object


@dataclass(frozen=True)
class DrawdownBrake(Strategy[BrakeFit]):
    """
    Go to cash when the strategy has fallen ``threshold`` from its peak; return
    when the asset's trailing ``reentry_months`` return is positive again
    (checked at month-end).

    The threshold comes from the investor's own loss limit, not from fitting,
    so it adds no trials.
    """

    base: Strategy[object]
    threshold: float = 0.15
    reentry_months: int = 3
    name: str = field(default="", init=False)
    phase: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if not 0.0 < self.threshold < 1.0:
            raise StrategyError("threshold must be in (0, 1)")
        if not 1 <= self.reentry_months <= 24:
            raise StrategyError("reentry_months must be between 1 and 24")
        object.__setattr__(self, "name", f"{self.base.name}+brake")
        object.__setattr__(self, "phase", self.base.phase)

    @property
    def hypothesis(self) -> Hypothesis:
        return Hypothesis(
            h0="El freno por caída no mejora la relación retorno/riesgo de la estrategia base.",
            h1="Salir tras una caída grande y volver cuando la tendencia se recupera reduce la caída máxima "
            "sin costar demasiado retorno.",
            test="Bootstrap por bloques de la diferencia de Sharpe contra la estrategia base, fuera de muestra, "
            "y comparación de caídas máximas y tiempos de recuperación.",
        )

    @property
    def assumptions(self) -> tuple[Assumption, ...]:
        return self.base.assumptions + (
            Assumption(
                key="losses_persist",
                statement="Después de una caída grande, las pérdidas tienden a continuar (momentum en las caídas).",
                plain="Si los precios fueran puro azar, salir después de perder solo te haría perder el rebote. "
                "El freno solo sirve si las caídas se alargan.",
                checked_by="Comparación del freno contra la misma estrategia sin freno (Kaminski y Lo, 2014).",
            ),
            Assumption(
                key="reentry_signal",
                statement="Un retorno positivo de los últimos meses indica que la caída terminó.",
                plain="Es la misma idea de tendencia de la fase 2, usada solo para decidir cuándo volver.",
                checked_by="Supuesto de diseño; su efecto se ve en el tiempo de recuperación reportado.",
            ),
        )

    @property
    def n_trials(self) -> int:
        return self.base.n_trials

    @property
    def rebalance_frequency(self) -> Rebalance:
        return self.base.rebalance_frequency

    def params(self) -> dict[str, object]:
        return {
            "base": self.base.name,
            "base_params": self.base.params(),
            "threshold": self.threshold,
            "reentry_months": self.reentry_months,
        }

    def fit(self, train_prices: pd.Series, costs: CostModel) -> BrakeFit:
        return BrakeFit(base_fit=self.base.fit(train_prices, costs))

    def positions(self, prices: pd.Series, fitted: BrakeFit) -> pd.Series:
        prices = require_prices(prices, min_obs=1)
        base = self.base.positions(prices, fitted.base_fit).to_numpy()
        px = prices.to_numpy(dtype=float)
        lookback = self.reentry_months * TRADING_DAYS_PER_MONTH
        month_end = decision_dates(pd.DatetimeIndex(prices.index), "M").to_numpy()

        out = np.zeros(len(px))
        equity = 1.0
        peak = 1.0
        braked = False
        prev = 0.0
        for i in range(len(px)):
            if i > 0:
                equity *= 1.0 + prev * (px[i] / px[i - 1] - 1.0)
            peak = max(peak, equity)
            if not braked and equity / peak - 1.0 <= -self.threshold:
                braked = True
            elif braked and month_end[i] and i >= lookback and px[i] / px[i - lookback] - 1.0 > 0:
                braked = False
                peak = equity
            out[i] = 0.0 if braked else base[i]
            prev = out[i]
        return pd.Series(out, index=prices.index, name="position")

    def trial_sharpes(self, fitted: BrakeFit) -> tuple[float, ...]:
        return self.base.trial_sharpes(fitted.base_fit)

    def describe_fit(self, fitted: BrakeFit) -> dict[str, object]:
        return self.base.describe_fit(fitted.base_fit)
