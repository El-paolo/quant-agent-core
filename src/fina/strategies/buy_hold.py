"""
Phase 1 — Buy and hold.

Always fully invested. It has no parameters, so it cannot be overfitted, and
it is the benchmark every other phase must beat after costs.
"""

from dataclasses import dataclass, field

import pandas as pd

from fina.strategies.base import (
    Assumption,
    CostModel,
    Hypothesis,
    Strategy,
    require_prices,
)


@dataclass(frozen=True)
class BuyAndHold(Strategy[None]):
    """Hold the asset the whole time."""

    name: str = field(default="buy_hold", init=False)
    phase: int = field(default=1, init=False)

    @property
    def hypothesis(self) -> Hypothesis:
        return Hypothesis(
            h0="El retorno diario esperado del activo es cero o negativo (no hay prima por invertir).",
            h1="El retorno diario esperado es positivo.",
            test="Prueba t de la media con errores Newey-West (HAC), unilateral.",
        )

    @property
    def assumptions(self) -> tuple[Assumption, ...]:
        return (
            Assumption(
                key="stationary_returns",
                statement="Los retornos diarios son estacionarios (media y varianza estables).",
                plain="El pasado sirve para estimar el futuro solo si las reglas del juego no cambian.",
                checked_by="ADF sobre retornos (diagnóstico de datos).",
            ),
            Assumption(
                key="dependence_robust",
                statement="La media se estima bien aunque haya autocorrelación y clusters de volatilidad.",
                plain="Los días no son independientes: después de un día agitado suele venir otro. "
                "Por eso el error estándar usa Newey-West y no la fórmula simple.",
                checked_by="Ljung-Box sobre retornos y retornos al cuadrado.",
            ),
        )

    @property
    def n_trials(self) -> int:
        return 1

    def params(self) -> dict[str, object]:
        return {}

    def fit(self, train_prices: pd.Series, costs: CostModel) -> None:
        require_prices(train_prices)
        return None

    def positions(self, prices: pd.Series, fitted: None) -> pd.Series:
        prices = require_prices(prices, min_obs=1)
        return pd.Series(1.0, index=prices.index, name="position")

    def describe_fit(self, fitted: None) -> dict[str, object]:
        return {}
