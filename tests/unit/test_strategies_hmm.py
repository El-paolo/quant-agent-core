"""Unit tests for fina.strategies.regime_hmm."""

import numpy as np
import pandas as pd
import pytest

from fina.core.exceptions import StrategyError
from fina.strategies.base import CostModel
from fina.strategies.regime_hmm import RegimeFilterHMM, forward_filter


def _regime_series(n: int = 1500, seed: int = 3) -> tuple[pd.Series, np.ndarray]:
    rng = np.random.default_rng(seed)
    state = 0
    states = np.empty(n, dtype=int)
    r = np.empty(n)
    for t in range(n):
        if rng.random() < 0.01:
            state = 1 - state
        states[t] = state
        r[t] = rng.normal(0.0005, 0.007) if state == 0 else rng.normal(-0.001, 0.03)
    idx = pd.bdate_range("2010-01-01", periods=n + 1)
    prices = pd.Series(100 * np.exp(np.concatenate([[0.0], np.cumsum(r)])), index=idx)
    return prices, states


@pytest.fixture(scope="module")
def regime_data() -> tuple[pd.Series, np.ndarray]:
    return _regime_series()


@pytest.fixture(scope="module")
def fitted(regime_data):
    prices, _ = regime_data
    return RegimeFilterHMM().fit(prices.iloc[:1000], CostModel())


class TestConfig:
    def test_invalid_states(self):
        with pytest.raises(StrategyError):
            RegimeFilterHMM(n_states=4)

    @pytest.mark.parametrize("thr", [0.0, 1.0, -0.1])
    def test_invalid_threshold(self, thr):
        with pytest.raises(StrategyError):
            RegimeFilterHMM(threshold=thr)

    def test_short_training_raises(self, regime_data):
        prices, _ = regime_data
        with pytest.raises(StrategyError, match="at least"):
            RegimeFilterHMM().fit(prices.iloc[:100], CostModel())


class TestFit:
    def test_states_ordered_by_volatility(self, fitted):
        assert fitted.stds[0] < fitted.stds[1]
        np.testing.assert_allclose(fitted.transmat.sum(axis=1), 1.0)

    def test_describe_fit(self, fitted):
        desc = RegimeFilterHMM().describe_fit(fitted)
        assert [s["label"] for s in desc["states"]] == ["calm", "high_vol"]


class TestFilter:
    def test_probabilities_sum_to_one(self, regime_data, fitted):
        prices, _ = regime_data
        r = np.log(prices).diff().dropna().to_numpy()
        probs, log_norms = forward_filter(r, fitted)
        np.testing.assert_allclose(probs.sum(axis=1), 1.0)
        assert np.isfinite(log_norms).all()

    def test_recovers_true_regimes(self, regime_data, fitted):
        prices, states = regime_data
        p_high = RegimeFilterHMM().high_vol_probability(prices, fitted).dropna()
        accuracy = float(((p_high.to_numpy() > 0.5).astype(int) == states).mean())
        assert accuracy > 0.85

    def test_positions_are_causal(self, regime_data, fitted):
        prices, _ = regime_data
        s = RegimeFilterHMM()
        full = s.positions(prices, fitted)
        partial = s.positions(prices.iloc[:1200], fitted)
        pd.testing.assert_series_equal(full.iloc[:1200], partial)

    def test_first_day_is_cash_and_values_binary(self, regime_data, fitted):
        prices, _ = regime_data
        pos = RegimeFilterHMM().positions(prices, fitted)
        assert pos.iloc[0] == 0.0
        assert set(pos.unique()) <= {0.0, 1.0}


class TestOutOfSampleLikelihood:
    def test_regimes_beat_single_gaussian_on_regime_data(self, regime_data, fitted):
        prices, _ = regime_data
        s = RegimeFilterHMM()
        r = np.log(prices).diff().dropna().to_numpy()
        probs, _ = forward_filter(r[:999], fitted)
        gain = s.oos_loglik_gain(r[999:], fitted, prior=probs[-1])
        assert gain > 0

    def test_gain_small_on_iid_gaussian(self):
        rng = np.random.default_rng(11)
        idx = pd.bdate_range("2010-01-01", periods=1500)
        prices = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, 1500))), index=idx)
        s = RegimeFilterHMM()
        fit = s.fit(prices.iloc[:1000], CostModel())
        r = np.log(prices).diff().dropna().to_numpy()
        probs, _ = forward_filter(r[:999], fit)
        gain = s.oos_loglik_gain(r[999:], fit, prior=probs[-1])
        assert gain < 0.02

    def test_empty_test_raises(self, fitted):
        with pytest.raises(StrategyError):
            RegimeFilterHMM().oos_loglik_gain(np.array([]), fitted, prior=np.array([0.5, 0.5]))
