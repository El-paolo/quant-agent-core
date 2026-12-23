"""Unit tests for fina.strategies.stats."""

import numpy as np
import pandas as pd
import pytest

from fina.core.exceptions import StrategyError
from fina.strategies.stats import (
    data_diagnostics,
    deflated_sharpe_ratio,
    holm_adjust,
    newey_west_mean_test,
    predictive_regression,
    probabilistic_sharpe_ratio,
    random_signal_test,
    sharpe_difference_bootstrap,
)


def _series(values: np.ndarray) -> pd.Series:
    return pd.Series(values, index=pd.bdate_range("2015-01-01", periods=len(values)))


class TestNeweyWest:
    def test_detects_positive_mean(self):
        rng = np.random.default_rng(0)
        res = newey_west_mean_test(_series(rng.normal(0.01, 0.01, 500)))
        assert res["p_value"] < 0.001

    def test_zero_mean_not_rejected(self):
        rng = np.random.default_rng(1)
        res = newey_west_mean_test(_series(rng.normal(0.0, 0.01, 500)), "two-sided")
        assert res["p_value"] > 0.05

    def test_wider_than_iid_se_under_positive_autocorrelation(self):
        rng = np.random.default_rng(2)
        e = rng.normal(size=2000)
        x = np.empty_like(e)
        x[0] = e[0]
        for t in range(1, len(e)):
            x[t] = 0.7 * x[t - 1] + e[t]
        res = newey_west_mean_test(_series(x))
        iid_se = x.std(ddof=0) / np.sqrt(len(x))
        assert res["se"] > 1.5 * iid_se

    def test_too_few_observations(self):
        with pytest.raises(StrategyError):
            newey_west_mean_test(_series(np.ones(5)))

    def test_unknown_alternative(self):
        with pytest.raises(StrategyError):
            newey_west_mean_test(_series(np.arange(20.0)), "sideways")


class TestPredictiveRegression:
    def test_detects_informative_signal(self):
        rng = np.random.default_rng(3)
        s = (rng.random(400) > 0.5).astype(float)
        y = 0.01 * s + rng.normal(0, 0.01, 400)
        res = predictive_regression(_series(y), _series(s))
        assert res["slope"] == pytest.approx(0.01, abs=0.003)
        assert res["p_value"] < 0.01
        assert res["mean_when_on"] > res["mean_when_off"]

    def test_uninformative_signal(self):
        rng = np.random.default_rng(4)
        s = (rng.random(400) > 0.5).astype(float)
        y = rng.normal(0, 0.01, 400)
        assert predictive_regression(_series(y), _series(s), "two-sided")["p_value"] > 0.05

    def test_constant_signal_returns_nan(self):
        res = predictive_regression(_series(np.random.default_rng(5).normal(size=50)), _series(np.ones(50)))
        assert np.isnan(res["p_value"])
        assert res["n_signal_on"] == 50


class TestBootstrap:
    def test_dominating_strategy_has_small_p(self):
        rng = np.random.default_rng(6)
        b = rng.normal(0.0002, 0.01, 1500)
        s = b * 0.5 + 0.0006  # less risk, more return
        res = sharpe_difference_bootstrap(_series(s), _series(b), n_boot=500)
        assert res["p_value"] < 0.05
        assert res["daily_sharpe_diff"] > 0

    def test_identical_series_not_significant(self):
        rng = np.random.default_rng(7)
        b = rng.normal(0.0002, 0.01, 800)
        res = sharpe_difference_bootstrap(_series(b), _series(b), n_boot=300)
        assert res["daily_sharpe_diff"] == 0
        assert res["p_value"] > 0.3

    def test_reproducible_with_seed(self):
        rng = np.random.default_rng(8)
        a, b = rng.normal(size=500), rng.normal(size=500)
        r1 = sharpe_difference_bootstrap(_series(a), _series(b), n_boot=200, seed=1)
        r2 = sharpe_difference_bootstrap(_series(a), _series(b), n_boot=200, seed=1)
        assert r1 == r2

    def test_too_short(self):
        with pytest.raises(StrategyError):
            sharpe_difference_bootstrap(_series(np.ones(20)), _series(np.ones(20)))


class TestSharpeCorrections:
    def test_psr_increases_with_sample_length(self):
        rng = np.random.default_rng(9)
        x = rng.normal(0.0005, 0.01, 4000)
        assert probabilistic_sharpe_ratio(_series(x[:500])) < probabilistic_sharpe_ratio(_series(x))

    def test_dsr_single_trial_equals_psr(self):
        rng = np.random.default_rng(10)
        r = _series(rng.normal(0.0005, 0.01, 1000))
        assert deflated_sharpe_ratio(r, 1)["dsr"] == pytest.approx(probabilistic_sharpe_ratio(r))

    def test_more_trials_deflate_more(self):
        rng = np.random.default_rng(11)
        r = _series(rng.normal(0.0005, 0.01, 1000))
        few = deflated_sharpe_ratio(r, 3, 1e-4)["dsr"]
        many = deflated_sharpe_ratio(r, 50, 1e-4)["dsr"]
        assert many < few

    def test_invalid_inputs(self):
        r = _series(np.random.default_rng(12).normal(size=100))
        with pytest.raises(StrategyError):
            deflated_sharpe_ratio(r, 0)
        with pytest.raises(StrategyError):
            deflated_sharpe_ratio(r, 2, -1.0)


class TestHolm:
    def test_known_values(self):
        adj = holm_adjust({"a": 0.01, "b": 0.04, "c": 0.03})
        assert adj["a"] == pytest.approx(0.03)
        assert adj["c"] == pytest.approx(0.06)
        assert adj["b"] == pytest.approx(0.06)  # monotone step-down

    def test_nan_kept(self):
        adj = holm_adjust({"a": float("nan"), "b": 0.02})
        assert np.isnan(adj["a"])
        assert adj["b"] == pytest.approx(0.02)

    def test_capped_at_one(self):
        assert holm_adjust({"a": 0.6, "b": 0.7})["b"] <= 1.0


class TestDiagnostics:
    def test_fat_tails_fail_normality(self):
        rng = np.random.default_rng(13)
        d = data_diagnostics(_series(rng.standard_t(3, 2000) * 0.01))
        assert set(d) == {"stationarity", "autocorrelation", "volatility_clustering", "normality"}
        assert d["normality"]["holds"] is False
        assert d["stationarity"]["holds"] is True

    def test_too_short(self):
        with pytest.raises(StrategyError):
            data_diagnostics(_series(np.ones(10)))


class TestRandomSignals:
    def test_perfect_timing_beats_placebos(self):
        rng = np.random.default_rng(14)
        r = rng.normal(0.0, 0.01, 1500)
        # Invested exactly on the days that turn out positive (decided the day before).
        pos = np.concatenate([(r[1:] > 0).astype(float), [0.0]])
        res = random_signal_test(_series(r), _series(pos), n_sims=200)
        assert res["applicable"] is True
        assert res["p_value"] < 0.01
        assert res["share_of_placebos_beating"] == 0.0

    def test_random_timing_is_not_significant(self):
        rng = np.random.default_rng(15)
        r = rng.normal(0.0003, 0.01, 1500)
        pos = np.repeat((rng.random(75) > 0.5).astype(float), 20)
        res = random_signal_test(_series(r), _series(pos), n_sims=300)
        assert res["p_value"] > 0.05

    def test_constant_position_not_applicable(self):
        r = np.random.default_rng(16).normal(size=300)
        res = random_signal_test(_series(r), _series(np.ones(300)))
        assert res["applicable"] is False
        assert np.isnan(res["p_value"])

    def test_costs_lower_observed_sharpe(self):
        rng = np.random.default_rng(17)
        r = rng.normal(0.0003, 0.01, 600)
        pos = np.tile([1.0, 0.0], 300)
        cheap = random_signal_test(_series(r), _series(pos), cost_rate=0.0, n_sims=99)
        dear = random_signal_test(_series(r), _series(pos), cost_rate=0.001, n_sims=99)
        assert dear["observed_daily_sharpe"] < cheap["observed_daily_sharpe"]

    def test_reproducible_and_bounded_sims(self):
        rng = np.random.default_rng(18)
        r, pos = rng.normal(size=200), np.repeat([1.0, 0.0], 100)
        a = random_signal_test(_series(r), _series(pos), n_sims=1000, seed=3)
        b = random_signal_test(_series(r), _series(pos), n_sims=1000, seed=3)
        assert a == b
        assert a["n_sims"] == 200 - 2 * 21 + 1  # all distinct shifts used

    @pytest.mark.parametrize("kwargs", [{"n_sims": 10}, {"cost_rate": -0.1}])
    def test_invalid_inputs(self, kwargs):
        r = np.random.default_rng(19).normal(size=300)
        with pytest.raises(StrategyError):
            random_signal_test(_series(r), _series(np.repeat([1.0, 0.0], 150)), **kwargs)

    def test_too_short(self):
        with pytest.raises(StrategyError):
            random_signal_test(_series(np.ones(50)), _series(np.ones(50)))
