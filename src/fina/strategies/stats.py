"""
Statistical tests used to judge phase strategies.

Design choices (and why):

- **Newey-West (HAC) standard errors** for means and regressions, because
  daily returns show volatility clustering and overlapping trend signals are
  autocorrelated; the textbook i.i.d. standard error would be too small.
- **Circular block bootstrap** for the Sharpe-ratio difference against the
  benchmark, because it keeps short-range dependence and does not assume
  normal returns.
- **Deflated Sharpe Ratio** (Bailey & López de Prado, 2014) when a parameter
  was searched, to discount the luck of picking the best of several trials.
- **Random-signal (placebo) test**: the strategy's own sequence of entries and
  exits is shifted in time to break its link with returns, keeping exposure,
  trade count and costs. If many shifted copies do as well, the timing adds
  nothing.
- **Holm-Bonferroni** across all strategies compared in one run, so testing
  several phases at once does not inflate false positives.

All Sharpe ratios here are per period (daily), not annualized, because the
standard-error formulas are written in per-period units.
"""

from collections.abc import Mapping

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

from fina.core.exceptions import StrategyError

_EULER_GAMMA = 0.5772156649015329


def _nw_lags(n: int) -> int:
    """Newey-West rule-of-thumb lag length: floor(4 * (n/100)^(2/9))."""
    return max(1, int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))))


def _one_sided_p(t: float, alternative: str) -> float:
    if alternative == "greater":
        return float(1.0 - norm.cdf(t))
    if alternative == "less":
        return float(norm.cdf(t))
    if alternative == "two-sided":
        return float(2.0 * (1.0 - norm.cdf(abs(t))))
    raise StrategyError(f"Unknown alternative '{alternative}'")


def newey_west_mean_test(
    x: pd.Series,
    alternative: str = "greater",
    lags: int | None = None,
) -> dict[str, float | int]:
    """
    Test H0: E[x] = 0 with a Newey-West (Bartlett kernel) standard error.

    Returns mean, se, t_stat, p_value, lags, n.
    """
    v = np.asarray(pd.Series(x).dropna(), dtype=float)
    n = len(v)
    if n < 10:
        raise StrategyError(f"Need at least 10 observations for a mean test, got {n}")
    lag = _nw_lags(n) if lags is None else int(lags)
    e = v - v.mean()
    s = float(e @ e) / n
    for j in range(1, lag + 1):
        w = 1.0 - j / (lag + 1.0)
        s += 2.0 * w * float(e[j:] @ e[:-j]) / n
    se = float(np.sqrt(max(s, 0.0) / n))
    t = float(v.mean() / se) if se > 0 else 0.0
    return {
        "mean": float(v.mean()),
        "se": se,
        "t_stat": t,
        "p_value": _one_sided_p(t, alternative),
        "lags": lag,
        "n": n,
    }


def predictive_regression(
    next_returns: pd.Series,
    signal: pd.Series,
    alternative: str = "greater",
) -> dict[str, float | int]:
    """
    Regress next-period returns on a 0/1 signal known at the start of the period:

        r_{t+1} = a + b * s_t + e_{t+1}

    H0: b = 0. With a binary signal, ``b`` is the difference in mean return
    between "signal on" and "signal off" periods. Standard errors are
    Newey-West.
    """
    import statsmodels.api as sm

    df = pd.concat({"y": next_returns, "s": signal}, axis=1).dropna()
    n = len(df)
    if n < 10:
        raise StrategyError(f"Need at least 10 observations for the regression, got {n}")
    n_on = int((df["s"] > 0).sum())
    if n_on == 0 or n_on == n:
        return {
            "slope": float("nan"),
            "se": float("nan"),
            "t_stat": float("nan"),
            "p_value": float("nan"),
            "n": n,
            "n_signal_on": n_on,
            "mean_when_on": float(df["y"][df["s"] > 0].mean()) if n_on else float("nan"),
            "mean_when_off": float(df["y"][df["s"] <= 0].mean()) if n_on < n else float("nan"),
            "lags": 0,
        }
    lag = _nw_lags(n)
    model = sm.OLS(df["y"].to_numpy(), sm.add_constant(df["s"].to_numpy(dtype=float)))
    res = model.fit(cov_type="HAC", cov_kwds={"maxlags": lag})
    slope = float(res.params[1])
    se = float(res.bse[1])
    t = float(slope / se) if se > 0 else 0.0
    return {
        "slope": slope,
        "se": se,
        "t_stat": t,
        "p_value": _one_sided_p(t, alternative),
        "n": n,
        "n_signal_on": n_on,
        "mean_when_on": float(df["y"][df["s"] > 0].mean()),
        "mean_when_off": float(df["y"][df["s"] <= 0].mean()),
        "lags": lag,
    }


def _sharpe(x: np.ndarray) -> float:
    sd = float(x.std(ddof=1))
    return float(x.mean() / sd) if sd > 0 else 0.0


def _circular_block_indices(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=n_blocks)
    idx = (starts[:, None] + np.arange(block)[None, :]) % n
    return idx.reshape(-1)[:n]


def sharpe_difference_bootstrap(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
    block_length: int = 21,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, float | int]:
    """
    Circular block bootstrap test of H0: Sharpe(strategy) <= Sharpe(benchmark).

    Both series are resampled with the same blocks, so their correlation is
    preserved. The p-value uses the bootstrap distribution re-centred at zero
    (the null), one-sided towards "strategy is better".
    """
    df = pd.concat({"s": strategy_returns, "b": benchmark_returns}, axis=1).dropna()
    n = len(df)
    if n < 2 * block_length:
        raise StrategyError(
            f"Need at least {2 * block_length} paired observations for the bootstrap, got {n}"
        )
    if block_length < 1 or n_boot < 100:
        raise StrategyError("block_length must be >= 1 and n_boot >= 100")
    s = df["s"].to_numpy()
    b = df["b"].to_numpy()
    observed = _sharpe(s) - _sharpe(b)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = _circular_block_indices(n, block_length, rng)
        diffs[i] = _sharpe(s[idx]) - _sharpe(b[idx])
    centred = diffs - diffs.mean()
    p = float((np.sum(centred >= observed) + 1) / (n_boot + 1))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "daily_sharpe_diff": float(observed),
        "annualized_sharpe_diff": float(observed * np.sqrt(252)),
        "ci95_daily": [float(lo), float(hi)],
        "p_value": p,
        "block_length": block_length,
        "n_boot": n_boot,
        "n": n,
    }


def probabilistic_sharpe_ratio(
    returns: pd.Series,
    sr_benchmark: float = 0.0,
) -> float:
    """
    PSR: probability that the true per-period Sharpe exceeds ``sr_benchmark``,
    accounting for sample length, skewness and kurtosis (Bailey & López de Prado, 2012).
    """
    v = np.asarray(pd.Series(returns).dropna(), dtype=float)
    n = len(v)
    if n < 3:
        raise StrategyError("Need at least 3 returns for the PSR")
    sr = _sharpe(v)
    g3 = float(skew(v))
    g4 = float(kurtosis(v, fisher=False))
    denom = 1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr**2
    if denom <= 0:
        denom = 1e-12
    z = (sr - sr_benchmark) * np.sqrt(n - 1) / np.sqrt(denom)
    return float(norm.cdf(z))


def deflated_sharpe_ratio(
    returns: pd.Series,
    n_trials: int,
    trial_sharpe_variance: float = 0.0,
) -> dict[str, float | int]:
    """
    Deflated Sharpe Ratio with per-period Sharpe ratios.

    The benchmark is the expected maximum Sharpe among ``N`` trials under the
    null of zero skill:

        SR0 = sqrt(Var[SR_trials]) * ((1 - γ) Φ⁻¹(1 - 1/N) + γ Φ⁻¹(1 - 1/(N e)))

    With a single trial, SR0 = 0 and the DSR equals the PSR against zero.
    """
    if n_trials < 1:
        raise StrategyError("n_trials must be >= 1")
    if trial_sharpe_variance < 0:
        raise StrategyError("trial_sharpe_variance must be non-negative")
    if n_trials == 1:
        sr0 = 0.0
    else:
        sr0 = float(
            np.sqrt(trial_sharpe_variance)
            * (
                (1.0 - _EULER_GAMMA) * norm.ppf(1.0 - 1.0 / n_trials)
                + _EULER_GAMMA * norm.ppf(1.0 - 1.0 / (n_trials * np.e))
            )
        )
    dsr = probabilistic_sharpe_ratio(returns, sr_benchmark=sr0)
    return {
        "dsr": dsr,
        "sr0_daily": sr0,
        "observed_daily_sharpe": _sharpe(np.asarray(pd.Series(returns).dropna(), dtype=float)),
        "n_trials": n_trials,
        "trial_sharpe_variance": float(trial_sharpe_variance),
        "p_value": 1.0 - dsr,
    }


def random_signal_test(
    asset_returns: pd.Series,
    positions: pd.Series,
    cost_rate: float = 0.0,
    n_sims: int = 1000,
    min_shift: int = 21,
    seed: int = 0,
) -> dict[str, float | int | bool]:
    """
    Placebo test: how often does a random-timing copy of the strategy do as well?

    Each placebo is the strategy's own position series circularly shifted by a
    random lag of at least ``min_shift`` days. That keeps the fraction of time
    invested, the number and length of trades and therefore the costs, but
    breaks any link between the signal and the returns that follow it.

    H0: the strategy's timing is no better than random timing with the same
    exposure. p-value = (1 + #placebos with Sharpe >= observed) / (n + 1).

    Returns are computed like :func:`fina.backtest.strategy.simulate_strategy`:
    r_t = position_{t-1} * asset_return_t - |position_t - position_{t-1}| * cost_rate.
    """
    df = pd.concat({"r": asset_returns, "p": positions}, axis=1).dropna()
    n = len(df)
    if n < 4 * min_shift:
        raise StrategyError(
            f"Need at least {4 * min_shift} observations for the random-signal test, got {n}"
        )
    if n_sims < 99:
        raise StrategyError("n_sims must be >= 99")
    if cost_rate < 0:
        raise StrategyError("cost_rate must be non-negative")

    r = df["r"].to_numpy(dtype=float)
    p = df["p"].to_numpy(dtype=float)

    def _net_sharpe(pos: np.ndarray) -> float:
        prev = np.concatenate([[0.0], pos[:-1]])
        net = prev * r - np.abs(pos - prev) * cost_rate
        return _sharpe(net[1:])

    observed = _net_sharpe(p)
    if np.all(p == p[0]):
        return {
            "observed_daily_sharpe": observed,
            "p_value": float("nan"),
            "n_sims": 0,
            "share_of_placebos_beating": float("nan"),
            "applicable": False,
        }

    shifts_available = np.arange(min_shift, n - min_shift + 1)
    rng = np.random.default_rng(seed)
    if n_sims >= len(shifts_available):
        shifts = shifts_available
    else:
        shifts = rng.choice(shifts_available, size=n_sims, replace=False)

    placebo = np.array([_net_sharpe(np.roll(p, int(k))) for k in shifts])
    beats = int(np.sum(placebo >= observed))
    return {
        "observed_daily_sharpe": observed,
        "placebo_median_daily_sharpe": float(np.median(placebo)),
        "placebo_p95_daily_sharpe": float(np.percentile(placebo, 95)),
        "share_of_placebos_beating": float(beats / len(placebo)),
        "p_value": float((beats + 1) / (len(placebo) + 1)),
        "n_sims": int(len(placebo)),
        "min_shift": min_shift,
        "applicable": True,
    }


def holm_adjust(p_values: Mapping[str, float]) -> dict[str, float]:
    """Holm-Bonferroni step-down adjusted p-values (NaN entries are kept as NaN)."""
    valid = {k: v for k, v in p_values.items() if v == v}  # drop NaN
    m = len(valid)
    ordered = sorted(valid.items(), key=lambda kv: kv[1])
    adjusted: dict[str, float] = {}
    running = 0.0
    for i, (k, p) in enumerate(ordered):
        running = max(running, min(1.0, (m - i) * p))
        adjusted[k] = running
    for k, v in p_values.items():
        if k not in adjusted:
            adjusted[k] = float("nan")
    return adjusted


def data_diagnostics(returns: pd.Series) -> dict[str, dict[str, object]]:
    """
    Checks of the assumptions shared by all phases, on the asset's daily returns.

    - ``stationarity``: ADF test (H0: unit root). A small p-value supports stationary returns.
    - ``autocorrelation``: Ljung-Box on returns, lag 10 (H0: no autocorrelation).
    - ``volatility_clustering``: Ljung-Box on squared returns, lag 10 (H0: no clustering).
    - ``normality``: Jarque-Bera (H0: normal).
    """
    from statsmodels.stats.diagnostic import acorr_ljungbox
    from statsmodels.stats.stattools import jarque_bera
    from statsmodels.tsa.stattools import adfuller

    v = pd.Series(returns).dropna().astype(float)
    if len(v) < 50:
        raise StrategyError(f"Need at least 50 returns for diagnostics, got {len(v)}")

    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        adf_stat, adf_p, *_ = adfuller(v.to_numpy(), autolag="AIC")
    lb = acorr_ljungbox(v.to_numpy(), lags=[10], return_df=True)
    lb2 = acorr_ljungbox((v**2).to_numpy(), lags=[10], return_df=True)
    jb_stat, jb_p, jb_skew, jb_kurt = jarque_bera(v.to_numpy())

    return {
        "stationarity": {
            "test": "ADF",
            "statistic": float(adf_stat),
            "p_value": float(adf_p),
            "holds": bool(adf_p < 0.05),
            "plain": "Si p < 0.05, los retornos se comportan como estacionarios (bueno para estimar).",
        },
        "autocorrelation": {
            "test": "Ljung-Box (10 rezagos) sobre retornos",
            "statistic": float(lb["lb_stat"].iloc[0]),
            "p_value": float(lb["lb_pvalue"].iloc[0]),
            "holds": bool(lb["lb_pvalue"].iloc[0] >= 0.05),
            "plain": "Si p < 0.05, hay autocorrelación: por eso se usan errores Newey-West.",
        },
        "volatility_clustering": {
            "test": "Ljung-Box (10 rezagos) sobre retornos al cuadrado",
            "statistic": float(lb2["lb_stat"].iloc[0]),
            "p_value": float(lb2["lb_pvalue"].iloc[0]),
            "holds": bool(lb2["lb_pvalue"].iloc[0] >= 0.05),
            "plain": "Si p < 0.05, la volatilidad viene en rachas: justifica HMM y el bootstrap por bloques.",
        },
        "normality": {
            "test": "Jarque-Bera",
            "statistic": float(jb_stat),
            "p_value": float(jb_p),
            "skewness": float(jb_skew),
            "kurtosis": float(jb_kurt),
            "holds": bool(jb_p >= 0.05),
            "plain": "Casi siempre falla en retornos diarios (colas gruesas): por eso no se asume normalidad "
            "en las pruebas de desempeño.",
        },
    }
