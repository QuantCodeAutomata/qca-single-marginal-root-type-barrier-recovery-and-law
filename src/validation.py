"""
Validation module for Root-type barrier construction.

Computes:
  1. Empirical survival curve from Monte Carlo stopping times
  2. State-survival quantity P(σ > t, X_t > x) from forward simulation
  3. Barrier error against known true barriers
  4. Survival and value-surface errors with confidence intervals

# Custom — Context7 found no library equivalent for these specific validation metrics
"""

import numpy as np
from typing import Optional, Tuple


def compute_empirical_survival(
    stopping_times: np.ndarray,
    t_grid: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Estimate the empirical survival curve P(σ > t_j) from MC stopping times.

    Parameters
    ----------
    stopping_times : (n_paths,) — stopping times for each path
    t_grid : (J+1,) — evaluation time grid

    Returns
    -------
    g_hat : (J+1,) empirical survival estimates
    ci_lower : (J+1,) 95% CI lower bound (Wilson interval)
    ci_upper : (J+1,) 95% CI upper bound
    """
    n = len(stopping_times)
    g_hat = np.empty(len(t_grid))
    ci_lower = np.empty(len(t_grid))
    ci_upper = np.empty(len(t_grid))

    for j, t in enumerate(t_grid):
        # Count paths not yet stopped by time t
        not_stopped = np.sum(stopping_times > t)
        p_hat = not_stopped / n
        g_hat[j] = p_hat

        # Wilson score CI for a proportion
        z = 1.96  # 95% CI
        denom = 1 + z**2 / n
        center = (p_hat + z**2 / (2 * n)) / denom
        half_width = z * np.sqrt(p_hat * (1 - p_hat) / n + z**2 / (4 * n**2)) / denom
        ci_lower[j] = max(0.0, center - half_width)
        ci_upper[j] = min(1.0, center + half_width)

    return g_hat, ci_lower, ci_upper


def compute_empirical_state_survival(
    paths: np.ndarray,
    stopping_times: np.ndarray,
    t_grid: np.ndarray,
    x_grid: np.ndarray,
) -> np.ndarray:
    """
    Estimate v(t_j, x_l) = P(σ > t_j, X_{t_j} > x_l) from MC paths.

    Parameters
    ----------
    paths : (n_paths, J+1) — Brownian paths
    stopping_times : (n_paths,) — stopping times
    t_grid : (J+1,) — time grid (t_j = j·Δ)
    x_grid : (N_x,) — state grid

    Returns
    -------
    v_hat : (J+1, N_x) — empirical state-survival estimates
    """
    J_plus_1, N_x = len(t_grid), len(x_grid)
    n_paths = len(stopping_times)
    v_hat = np.zeros((J_plus_1, N_x))

    for j in range(J_plus_1):
        not_stopped = stopping_times > t_grid[j]  # (n_paths,)
        x_j = paths[:, j]  # (n_paths,)
        for l, x_l in enumerate(x_grid):
            count = np.sum(not_stopped & (x_j > x_l))
            v_hat[j, l] = count / n_paths

    return v_hat


def compute_value_identity_error(
    u_surface: np.ndarray,
    v_hat: np.ndarray,
    g_values: np.ndarray,
    start_j: int = 1,
) -> dict:
    """
    Compute the value-surface identity error: max|u_j(x) - v̂(t_j, x)|.

    Theory: u^k(t,x) = P(σ_k > t, X_t > x), so u_j(x) should equal v̂(t_j, x_l).

    Parameters
    ----------
    u_surface : (J+1, N_x) — numerically computed value surface
    v_hat : (J+1, N_x) — forward-estimated state-survival
    g_values : (J+1,) — target survival (used for normalizing relative error)
    start_j : first time index to include (skip j=0 boundary)

    Returns
    -------
    dict with sup-norm error, L1 error, and relative error
    """
    diff = np.abs(u_surface[start_j:] - v_hat[start_j:])
    sup_error = diff.max()
    l1_error = diff.mean()

    # Relative error normalized by g(t_j)
    g_mat = g_values[start_j:, np.newaxis]
    g_mat = np.where(g_mat > 1e-10, g_mat, 1e-10)
    rel_diff = diff / g_mat
    rel_sup = rel_diff.max()

    return {
        "sup_error": float(sup_error),
        "l1_error": float(l1_error),
        "rel_sup_error": float(rel_sup),
    }


def compute_survival_error(
    g_hat: np.ndarray,
    g_target: np.ndarray,
    t_grid: np.ndarray,
) -> dict:
    """
    Compute survival fit errors: sup|ĝ(t) - g(t)| and ∫|ĝ(t) - g(t)| dt.

    Parameters
    ----------
    g_hat : (J+1,) empirical survival
    g_target : (J+1,) target survival
    t_grid : (J+1,) time grid

    Returns
    -------
    dict with sup-norm and L1 errors
    """
    diff = np.abs(g_hat - g_target)
    sup_err = diff.max()
    l1_err = np.trapz(diff, t_grid)

    return {
        "sup_error": float(sup_err),
        "l1_error": float(l1_err),
    }


def compute_barrier_error(
    b_recovered: np.ndarray,
    b_true: np.ndarray,
    t_grid: np.ndarray,
    g1_values: Optional[np.ndarray] = None,
    g1_threshold: float = 1e-2,
) -> dict:
    """
    Compare recovered barrier to the known true barrier.

    Only compares time slices where both values are finite AND where the target
    survival g1(t) exceeds g1_threshold.  At late times (g1≈0) the barrier
    carries negligible probability mass so comparing it is not meaningful.

    Parameters
    ----------
    b_recovered : (J+1,) recovered barrier levels (NaN for non-lower sections)
    b_true      : (J+1,) true barrier levels
    t_grid      : (J+1,) time grid
    g1_values   : (J+1,) target survival (optional; disables mass-mask if None)
    g1_threshold: minimum g1 value for a slice to enter the comparison

    Returns
    -------
    dict with sup barrier error and fraction of valid comparisons
    """
    mask = np.isfinite(b_recovered) & np.isfinite(b_true)
    if g1_values is not None:
        mask = mask & (np.asarray(g1_values) >= g1_threshold)
    if mask.sum() == 0:
        return {"sup_error": np.nan, "l1_error": np.nan, "n_valid": 0}

    diff = np.abs(b_recovered[mask] - b_true[mask])
    t_valid = t_grid[mask]
    return {
        "sup_error": float(diff.max()),
        "l1_error": float(np.trapz(diff, t_valid)) if len(t_valid) > 1 else float(diff.mean()),
        "n_valid": int(mask.sum()),
    }


def mc_confidence_interval(
    samples: np.ndarray,
    alpha: float = 0.05,
) -> Tuple[float, float, float]:
    """
    Compute mean and (1-α) confidence interval from MC samples.

    Parameters
    ----------
    samples : 1D array of MC estimates
    alpha : significance level (default 0.05 → 95% CI)

    Returns
    -------
    mean, ci_lower, ci_upper
    """
    n = len(samples)
    mean = float(np.mean(samples))
    se = float(np.std(samples, ddof=1) / np.sqrt(n))
    z = 1.96 if alpha == 0.05 else float(np.quantile(
        np.abs(np.random.standard_normal(10000)), 1 - alpha / 2
    ))
    return mean, mean - z * se, mean + z * se


def stagewise_survival_errors(
    stopping_times_list: list,
    g_list: list,
    t_grid: np.ndarray,
) -> list:
    """
    Compute survival errors for each stage in a multi-stage problem.

    Parameters
    ----------
    stopping_times_list : list of (n_paths,) arrays, one per stage
    g_list : list of (J+1,) target survival arrays, one per stage
    t_grid : (J+1,) time grid

    Returns
    -------
    list of dicts with survival errors per stage
    """
    errors = []
    for k, (sigma_k, g_k) in enumerate(zip(stopping_times_list, g_list)):
        g_hat, ci_lo, ci_hi = compute_empirical_survival(sigma_k, t_grid)
        errs = compute_survival_error(g_hat, g_k, t_grid)
        errs["stage"] = k + 1
        errs["g_hat"] = g_hat
        errs["ci_lower"] = ci_lo
        errs["ci_upper"] = ci_hi
        errors.append(errs)
    return errors
