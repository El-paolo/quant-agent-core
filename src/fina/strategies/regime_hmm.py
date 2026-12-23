"""
Phase 3 — Regime filter with a Gaussian Hidden Markov Model.

A 2-state (or 3-state) Gaussian HMM is fitted to daily log-returns of the
training window. On each day the model's *filtered* probability of being in
the highest-volatility regime is computed using returns up to that day only
(forward algorithm). The strategy is invested when that probability is below
``threshold`` and in cash otherwise. By default the decision is taken only at
month-end (fewer orders for a small account); pass ``rebalance="D"`` to check daily.

Note on look-ahead: ``hmmlearn``'s ``predict`` / ``predict_proba`` use the
whole sequence (Viterbi / forward-backward smoothing), which would leak future
information into past decisions. This module implements the forward filter
itself so every decision is causal.
"""

import logging
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import norm

from fina.core.exceptions import StrategyError
from fina.strategies.base import (
    Assumption,
    CostModel,
    Hypothesis,
    Rebalance,
    Strategy,
    apply_rebalance,
    require_prices,
)

_MIN_TRAIN_OBS = 250
_RANDOM_STATE = 42


@dataclass(frozen=True, eq=False)
class HMMFit:
    """Fitted HMM parameters, states ordered by variance (0 = calmest)."""

    startprob: np.ndarray
    transmat: np.ndarray
    means: np.ndarray
    stds: np.ndarray
    #: Out-of-sample checks are computed later; these are in-sample per-observation log-likelihoods.
    train_loglik_per_obs: float
    single_gaussian_mean: float
    single_gaussian_std: float


def forward_filter(log_returns: np.ndarray, fit: HMMFit) -> tuple[np.ndarray, np.ndarray]:
    """
    Causal forward filter for a 1-D Gaussian HMM.

    Returns:
        (filtered_probs, log_normalizers): ``filtered_probs[t, k]`` is
        P(state_t = k | r_1..r_t); ``log_normalizers[t]`` is log p(r_t | r_1..r_{t-1}),
        whose sum is the sequence log-likelihood.
    """
    n = len(log_returns)
    k = len(fit.means)
    log_a = np.log(np.clip(fit.transmat, 1e-300, None))
    log_alpha = np.log(np.clip(fit.startprob, 1e-300, None))
    probs = np.empty((n, k))
    log_norms = np.empty(n)
    for t in range(n):
        log_emis = norm.logpdf(log_returns[t], loc=fit.means, scale=fit.stds)
        if t > 0:
            log_alpha = logsumexp(log_alpha[:, None] + log_a, axis=0)
        log_alpha = log_alpha + log_emis
        c = float(logsumexp(log_alpha))
        log_alpha = log_alpha - c
        log_norms[t] = c
        probs[t] = np.exp(log_alpha)
    return probs, log_norms


@dataclass(frozen=True)
class RegimeFilterHMM(Strategy[HMMFit]):
    """Invested unless the filtered probability of the high-volatility regime exceeds ``threshold``."""

    n_states: int = 2
    threshold: float = 0.5
    rebalance: Rebalance = "M"
    name: str = field(default="regime_hmm", init=False)
    phase: int = field(default=3, init=False)

    def __post_init__(self) -> None:
        if self.n_states not in (2, 3):
            raise StrategyError("n_states must be 2 or 3")
        if not 0.0 < self.threshold < 1.0:
            raise StrategyError("threshold must be strictly between 0 and 1")

    @property
    def hypothesis(self) -> Hypothesis:
        return Hypothesis(
            h0="El retorno siguiente es igual cuando el modelo dice 'régimen tranquilo' que cuando dice 'régimen agitado'.",
            h1="El retorno siguiente es mayor en el régimen tranquilo, así que salir en el agitado mejora la relación retorno/riesgo.",
            test="Regresión del retorno diario siguiente sobre la señal (0/1) fuera de muestra, "
            "con errores Newey-West, unilateral. Además se compara la verosimilitud fuera de muestra "
            "del HMM contra una sola normal.",
        )

    @property
    def assumptions(self) -> tuple[Assumption, ...]:
        return (
            Assumption(
                key="markov_regimes",
                statement="Existe un estado oculto que sigue una cadena de Markov de primer orden con transiciones constantes.",
                plain="El mercado alterna entre 'modos' (tranquilo, agitado) y la probabilidad de cambiar "
                "de modo depende solo del modo de hoy.",
                checked_by="Verosimilitud fuera de muestra del HMM vs. una sola normal: si el HMM no gana, "
                "los regímenes no se sostienen fuera de entrenamiento.",
            ),
            Assumption(
                key="conditional_gaussian",
                statement="Dentro de cada régimen los retornos son normales.",
                plain="Una simplificación fuerte: los días extremos son más frecuentes de lo que dice la normal.",
                checked_by="Jarque-Bera sobre retornos (diagnóstico de datos); se espera que falle a nivel "
                "agregado, por eso las pruebas de desempeño usan bootstrap.",
            ),
            Assumption(
                key="stable_parameters",
                statement="Los parámetros estimados en entrenamiento siguen valiendo en la ventana de prueba.",
                plain="El modelo se reentrena en cada ventana del walk-forward para no depender de un solo ajuste.",
                checked_by="Walk-forward con reentrenamiento; se reportan medias y volatilidades por ventana.",
            ),
            Assumption(
                key="causal_filter",
                statement="La decisión de cada día usa solo información disponible ese día.",
                plain="Se usa el filtro hacia adelante, no el suavizado que mira el futuro.",
                checked_by="Prueba unitaria: agregar datos futuros no cambia las posiciones pasadas.",
            ),
        )

    @property
    def n_trials(self) -> int:
        return 1

    def params(self) -> dict[str, object]:
        return {"n_states": self.n_states, "threshold": self.threshold, "rebalance": self.rebalance}

    def fit(self, train_prices: pd.Series, costs: CostModel) -> HMMFit:
        from hmmlearn.hmm import GaussianHMM

        prices = require_prices(train_prices)
        r = np.log(prices).diff().dropna().to_numpy()
        if len(r) < _MIN_TRAIN_OBS:
            raise StrategyError(
                f"HMM needs at least {_MIN_TRAIN_OBS} training returns, got {len(r)}"
            )
        x = r.reshape(-1, 1)
        hmm_logger = logging.getLogger("hmmlearn")
        previous_level = hmm_logger.level
        hmm_logger.setLevel(logging.ERROR)  # silence "Model is not converging" chatter
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = GaussianHMM(
                    n_components=self.n_states,
                    covariance_type="diag",
                    n_iter=200,
                    tol=1e-4,
                    random_state=_RANDOM_STATE,
                )
                model.fit(x)
        except Exception as exc:  # hmmlearn raises assorted errors
            raise StrategyError(f"HMM fitting failed: {exc}") from exc
        finally:
            hmm_logger.setLevel(previous_level)

        variances = np.asarray(model.covars_).reshape(self.n_states, -1)[:, 0]
        order = np.argsort(variances)
        fit = HMMFit(
            startprob=np.asarray(model.startprob_)[order],
            transmat=np.asarray(model.transmat_)[np.ix_(order, order)],
            means=np.asarray(model.means_).reshape(-1)[order],
            stds=np.sqrt(variances[order]),
            train_loglik_per_obs=float(model.score(x) / len(x)),
            single_gaussian_mean=float(r.mean()),
            single_gaussian_std=float(r.std(ddof=1)),
        )
        if not np.all(np.isfinite(fit.stds)) or np.any(fit.stds <= 0):
            raise StrategyError("HMM produced degenerate state variances")
        return fit

    def high_vol_probability(self, prices: pd.Series, fitted: HMMFit) -> pd.Series:
        """Filtered P(highest-volatility state | returns up to t), indexed like ``prices``."""
        prices = require_prices(prices, min_obs=2)
        r = np.log(prices).diff().dropna()
        probs, _ = forward_filter(r.to_numpy(), fitted)
        out = pd.Series(probs[:, -1], index=r.index, name="p_high_vol")
        return out.reindex(prices.index)

    def positions(self, prices: pd.Series, fitted: HMMFit) -> pd.Series:
        p_high = self.high_vol_probability(prices, fitted)
        # First day has no return yet → no information → cash.
        raw = (p_high < self.threshold).astype(float).where(p_high.notna(), 0.0)
        pos = apply_rebalance(raw, self.rebalance)
        pos.name = "position"
        return pos

    def oos_loglik_gain(self, test_log_returns: np.ndarray, fitted: HMMFit, prior: np.ndarray) -> float:
        """
        Per-observation log-likelihood of the HMM minus that of a single Gaussian
        on out-of-sample returns. Positive means the regimes generalize.

        ``prior`` is the filtered state distribution at the end of training.
        """
        if len(test_log_returns) == 0:
            raise StrategyError("No out-of-sample returns to score")
        start = prior @ fitted.transmat
        shifted = HMMFit(
            startprob=start,
            transmat=fitted.transmat,
            means=fitted.means,
            stds=fitted.stds,
            train_loglik_per_obs=fitted.train_loglik_per_obs,
            single_gaussian_mean=fitted.single_gaussian_mean,
            single_gaussian_std=fitted.single_gaussian_std,
        )
        _, log_norms = forward_filter(test_log_returns, shifted)
        hmm_ll = float(log_norms.mean())
        single_ll = float(
            norm.logpdf(
                test_log_returns,
                loc=fitted.single_gaussian_mean,
                scale=fitted.single_gaussian_std,
            ).mean()
        )
        return hmm_ll - single_ll

    @property
    def rebalance_frequency(self) -> Rebalance:
        return self.rebalance

    def describe_fit(self, fitted: HMMFit) -> dict[str, object]:
        labels = ["calm", "high_vol"] if self.n_states == 2 else ["calm", "mid_vol", "high_vol"]
        return {
            "states": [
                {
                    "label": labels[i],
                    "daily_mean": round(float(fitted.means[i]), 6),
                    "annualized_vol": round(float(fitted.stds[i] * np.sqrt(252)), 4),
                    "stay_probability": round(float(fitted.transmat[i, i]), 4),
                }
                for i in range(self.n_states)
            ],
            "train_loglik_per_obs": round(fitted.train_loglik_per_obs, 6),
        }
