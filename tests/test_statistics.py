import numpy as np
import pytest
from residual_falsification.statistics import (
    distance_covariance,
    permutation_distance_independence_test,
    hotelling_t2_zero_mean_test,
    portmanteau_whiteness_test,
)


def test_distance_covariance_independence():
    rng = np.random.RandomState(42)
    n = 100
    x = rng.normal(0, 1, size=(n, 2))
    y = rng.normal(0, 1, size=(n, 2))
    
    dcov, dcor, _ = distance_covariance(x, y)
    assert 0.0 <= dcor <= 1.0
    assert dcor < 0.35  # Independent variables in finite samples (n=100) have low distance correlation


def test_distance_covariance_dependence():
    rng = np.random.RandomState(42)
    n = 100
    x = rng.normal(0, 1, size=(n, 1))
    # Nonlinear dependence: y = x^2 + noise
    y = (x ** 2) + rng.normal(0, 0.1, size=(n, 1))
    
    dcov, dcor, _ = distance_covariance(x, y)
    assert dcor > 0.4  # Strong nonlinear dependence captured by dCor


def test_permutation_test_rejects_dependence():
    rng = np.random.RandomState(123)
    n = 60
    x = rng.uniform(-2, 2, size=(n, 2))
    # Quadratic dependency
    y = np.sin(x) + rng.normal(0, 0.05, size=(n, 2))
    
    test_res = permutation_distance_independence_test(x, y, alpha=0.05, num_permutations=100, random_seed=42)
    assert test_res.rejected is True
    assert test_res.p_value < 0.05


def test_hotelling_t2_zero_mean():
    rng = np.random.RandomState(42)
    n = 80
    # Zero mean normal residuals
    residuals_zero = rng.normal(0, 0.1, size=(n, 3))
    res_zero = hotelling_t2_zero_mean_test(residuals_zero, alpha=0.01)
    assert res_zero.rejected is False
    assert res_zero.p_value > 0.01

    # Non-zero mean residuals
    residuals_biased = rng.normal(0.5, 0.1, size=(n, 3))
    res_biased = hotelling_t2_zero_mean_test(residuals_biased, alpha=0.01)
    assert res_biased.rejected is True
    assert res_biased.p_value < 0.01


def test_portmanteau_whiteness():
    rng = np.random.RandomState(42)
    n = 100
    # White noise residuals
    white_res = rng.normal(0, 1, size=(n, 2))
    res_white = portmanteau_whiteness_test(white_res, max_lag=3, alpha=0.01)
    assert res_white.rejected is False

    # Autocorrelated AR(1) residuals: r_t = 0.8 * r_{t-1} + e_t
    ar_res = np.zeros((n, 2))
    for t in range(1, n):
        ar_res[t] = 0.8 * ar_res[t - 1] + rng.normal(0, 0.2, size=2)
    res_ar = portmanteau_whiteness_test(ar_res, max_lag=3, alpha=0.01)
    assert res_ar.rejected is True
