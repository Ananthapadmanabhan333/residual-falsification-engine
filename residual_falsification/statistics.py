import numpy as np
from scipy import stats
from scipy.spatial.distance import cdist
from typing import Tuple, Dict, Any, Optional

from .types import TestStatistic


def compute_distance_matrix(x: np.ndarray) -> np.ndarray:
    """Compute pairwise Euclidean distance matrix for vector samples using scipy cdist."""
    if x.ndim == 1:
        x = x[:, np.newaxis]
    return cdist(x, x, metric="euclidean")


def double_center(dist_matrix: np.ndarray) -> np.ndarray:
    """Double center a distance matrix for distance covariance calculation."""
    n = dist_matrix.shape[0]
    row_means = np.mean(dist_matrix, axis=1, keepdims=True)
    col_means = np.mean(dist_matrix, axis=0, keepdims=True)
    total_mean = np.mean(dist_matrix)
    return dist_matrix - row_means - col_means + total_mean


def distance_covariance(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, float]:
    """
    Compute sample distance covariance, distance correlation, and distance variance of X.
    Handles multidimensional inputs X (n x d1) and Y (n x d2).
    Returns (dcov, dcor, dvar_x).
    """
    # Ensure 2D
    if x.ndim == 1:
        x = x[:, np.newaxis]
    if y.ndim == 1:
        y = y[:, np.newaxis]

    if x.shape[0] != y.shape[0]:
        raise ValueError(f"Sample count mismatch: X has {x.shape[0]} samples, Y has {y.shape[0]} samples.")

    if np.isnan(x).any() or np.isnan(y).any() or np.isinf(x).any() or np.isinf(y).any():
        raise ValueError("Input arrays X or Y contain NaN or Inf values.")

    n = x.shape[0]
    if n < 4:
        return 0.0, 0.0, 0.0

    a = double_center(compute_distance_matrix(x))
    b = double_center(compute_distance_matrix(y))

    dcov2 = np.sum(a * b) / (n * n)
    dvar_x2 = np.sum(a * a) / (n * n)
    dvar_y2 = np.sum(b * b) / (n * n)

    dcov = np.sqrt(max(0.0, float(dcov2)))
    dvar_x = np.sqrt(max(0.0, float(dvar_x2)))
    dvar_y = np.sqrt(max(0.0, float(dvar_y2)))

    denom = np.sqrt(dvar_x * dvar_y)
    if denom > 1e-12:
        dcor = float(np.clip(dcov / denom, 0.0, 1.0))
    else:
        dcor = 0.0

    return dcov, dcor, dvar_x


def distance_correlation(x: np.ndarray, y: np.ndarray) -> float:
    """Convenience helper returning only the distance correlation in [0, 1]."""
    _, dcor, _ = distance_covariance(x, y)
    return dcor


def permutation_distance_independence_test(
    x: np.ndarray,
    y: np.ndarray,
    alpha: float = 0.01,
    num_permutations: int = 200,
    random_seed: int = 42
) -> TestStatistic:
    """
    Test H0: X and Y are independent vs H1: X and Y are dependent.
    Uses distance correlation test with high-performance permutation sampling.
    Precomputes double-centered matrices to avoid redundant distance matrix recomputations.
    """
    if x.ndim == 1:
        x = x[:, np.newaxis]
    if y.ndim == 1:
        y = y[:, np.newaxis]

    if x.shape[0] != y.shape[0]:
        raise ValueError(f"Sample count mismatch: X has {x.shape[0]} samples, Y has {y.shape[0]} samples.")

    if np.isnan(x).any() or np.isnan(y).any() or np.isinf(x).any() or np.isinf(y).any():
        raise ValueError("Input arrays X or Y contain NaN or Inf values.")

    rng = np.random.RandomState(random_seed)
    n = x.shape[0]
    
    if n < 8:
        return TestStatistic(
            test_name="distance_correlation_independence",
            statistic_value=0.0,
            p_value=1.0,
            threshold=alpha,
            rejected=False,
            details={"reason": "insufficient_samples"}
        )

    # Precompute double-centered matrices once
    a = double_center(compute_distance_matrix(x))
    b = double_center(compute_distance_matrix(y))

    dcov2_obs = np.sum(a * b) / (n * n)
    dvar_x2 = np.sum(a * a) / (n * n)
    dvar_y2 = np.sum(b * b) / (n * n)

    dcov_obs = np.sqrt(max(0.0, float(dcov2_obs)))
    dvar_x = np.sqrt(max(0.0, float(dvar_x2)))
    dvar_y = np.sqrt(max(0.0, float(dvar_y2)))

    denom = np.sqrt(dvar_x * dvar_y)
    if denom > 1e-12:
        observed_dcor = float(np.clip(dcov_obs / denom, 0.0, 1.0))
    else:
        observed_dcor = 0.0

    # Vectorized / indexed permutation sampling
    permuted_dcors = np.zeros(num_permutations)
    for i in range(num_permutations):
        perm_idx = rng.permutation(n)
        b_perm = b[perm_idx, :][:, perm_idx]
        p_dcov2 = np.sum(a * b_perm) / (n * n)
        p_dcov = np.sqrt(max(0.0, float(p_dcov2)))
        permuted_dcors[i] = float(np.clip(p_dcov / denom, 0.0, 1.0)) if denom > 1e-12 else 0.0

    p_value = float(np.mean(permuted_dcors >= observed_dcor))
    rejected = p_value < alpha

    return TestStatistic(
        test_name="distance_correlation_independence",
        statistic_value=float(observed_dcor),
        p_value=p_value,
        threshold=alpha,
        rejected=rejected,
        details={
            "observed_dcor": float(observed_dcor),
            "perm_null_mean": float(np.mean(permuted_dcors)),
            "perm_null_std": float(np.std(permuted_dcors)),
            "num_permutations": num_permutations
        }
    )


def hotelling_t2_zero_mean_test(
    residuals: np.ndarray,
    alpha: float = 0.01,
    regularization: float = 1e-6
) -> TestStatistic:
    """
    Hotelling's T^2 test for testing whether multivariate residual mean is zero (E[r_t] = 0).
    """
    if residuals.ndim == 1:
        residuals = residuals[:, np.newaxis]

    if np.isnan(residuals).any() or np.isinf(residuals).any():
        raise ValueError("Residuals array contains NaN or Inf values.")

    n, p = residuals.shape
    if n <= p + 1:
        return TestStatistic(
            test_name="hotelling_t2_zero_mean",
            statistic_value=0.0,
            p_value=1.0,
            threshold=alpha,
            rejected=False,
            degrees_of_freedom=p,
            details={"reason": "insufficient_samples_for_dof"}
        )

    mean_vec = np.mean(residuals, axis=0)
    cov_matrix = np.cov(residuals, rowvar=False)
    if p == 1:
        cov_matrix = np.array([[float(cov_matrix)]])
    
    # Regularization for numerical stability
    cov_reg = cov_matrix + np.eye(p) * regularization
    try:
        inv_cov = np.linalg.pinv(cov_reg)
        t2 = n * float(mean_vec.T @ inv_cov @ mean_vec)
        # Convert T^2 to F statistic
        f_stat = ((n - p) / (p * (n - 1))) * t2
        f_stat = max(0.0, float(f_stat))
        df1 = p
        df2 = n - p
        p_value = float(1.0 - stats.f.cdf(f_stat, df1, df2))
        rejected = p_value < alpha
    except Exception as e:
        t2 = 0.0
        p_value = 1.0
        rejected = False

    return TestStatistic(
        test_name="hotelling_t2_zero_mean",
        statistic_value=float(t2),
        p_value=max(0.0, min(1.0, p_value)),
        threshold=alpha,
        rejected=rejected,
        degrees_of_freedom=p,
        details={"mean_norm": float(np.linalg.norm(mean_vec))}
    )


def portmanteau_whiteness_test(
    residuals: np.ndarray,
    max_lag: int = 5,
    alpha: float = 0.01
) -> TestStatistic:
    """
    Multivariate Ljung-Box / Portmanteau test for residual temporal autocorrelation.
    Checks if residuals at lag k correlate with residuals at lag 0.
    """
    if residuals.ndim == 1:
        residuals = residuals[:, np.newaxis]

    if np.isnan(residuals).any() or np.isinf(residuals).any():
        raise ValueError("Residuals array contains NaN or Inf values.")

    n, p = residuals.shape
    max_lag = max(1, int(max_lag))
    if n < max_lag + 5:
        return TestStatistic(
            test_name="portmanteau_whiteness",
            statistic_value=0.0,
            p_value=1.0,
            threshold=alpha,
            rejected=False,
            details={"reason": "insufficient_samples"}
        )

    # Standardize residuals
    res_centered = residuals - np.mean(residuals, axis=0)
    cov_0 = np.cov(res_centered, rowvar=False)
    if p == 1:
        cov_0 = np.array([[float(cov_0)]])
    cov_0 = cov_0 + np.eye(p) * 1e-6
    inv_cov_0 = np.linalg.pinv(cov_0)

    q_stat = 0.0
    for lag in range(1, max_lag + 1):
        if n - lag <= 0:
            continue
        c_k = np.zeros((p, p))
        for t in range(lag, n):
            c_k += np.outer(res_centered[t], res_centered[t - lag])
        c_k /= n
        trace_val = np.trace(inv_cov_0 @ c_k @ inv_cov_0 @ c_k.T)
        q_stat += (n * (n + 2) / (n - lag)) * max(0.0, float(trace_val))

    dof = max(1, max_lag * (p ** 2))
    p_value = float(1.0 - stats.chi2.cdf(max(0.0, q_stat), dof))
    rejected = p_value < alpha

    return TestStatistic(
        test_name="portmanteau_whiteness",
        statistic_value=float(max(0.0, q_stat)),
        p_value=max(0.0, min(1.0, p_value)),
        threshold=alpha,
        rejected=rejected,
        degrees_of_freedom=dof,
        details={"max_lag": max_lag}
    )
