"""
Diagnostics module.

Provides checks for:
  - Monotonicity of value surfaces in x
  - Stage increment bounds: 0 ≤ u^k - u^{k-1} ≤ w^k
  - Pathwise ordering σ_1 ≤ σ_2 ≤ ... ≤ σ_n
  - Stochastic ordering of target survival functions
  - Convergence metrics across dyadic resolution levels

# Custom — Context7 found no library equivalent for these specific diagnostic checks
"""

import numpy as np
from typing import Dict, List, Optional, Tuple


def check_monotonicity_in_x(
    u_surface: np.ndarray,
    start_j: int = 1,
    tol: float = 1e-6,
) -> Dict:
    """
    Verify that u_j(x) is non-increasing in x for each time j.

    Theory guarantees this; violations indicate numerical issues.

    Parameters
    ----------
    u_surface : (J+1, N_x) value surface
    start_j : first j to check
    tol : tolerance for "violation" (violations smaller than this are ignored)

    Returns
    -------
    dict with max violation and count of violating time steps
    """
    J_plus_1, N_x = u_surface.shape
    max_violation = 0.0
    n_violating = 0

    for j in range(start_j, J_plus_1):
        dx_diff = np.diff(u_surface[j, :])
        pos_diff = np.clip(dx_diff, 0, None)
        max_pos = pos_diff.max() if len(pos_diff) > 0 else 0.0
        if max_pos > tol:
            n_violating += 1
        max_violation = max(max_violation, max_pos)

    return {
        "max_monotone_violation": float(max_violation),
        "n_violating_steps": int(n_violating),
        "is_monotone": max_violation <= tol,
    }


def check_increment_bounds(
    u_k_surface: np.ndarray,
    u_km1_surface: np.ndarray,
    g_k: np.ndarray,
    g_km1: np.ndarray,
    tol: float = 1e-6,
) -> Dict:
    """
    Check: 0 ≤ u^k(t,x) - u^{k-1}(t,x) ≤ w^k(t) for all t, x.

    Parameters
    ----------
    u_k_surface, u_km1_surface : (J+1, N_x) value surfaces
    g_k, g_km1 : (J+1,) survival values
    tol : tolerance

    Returns
    -------
    dict with violation statistics
    """
    increment = u_k_surface - u_km1_surface
    w = (g_k - g_km1)[:, np.newaxis]  # (J+1, 1)

    lb_violations = np.clip(-increment, 0, None)
    ub_violations = np.clip(increment - w, 0, None)

    return {
        "max_lb_violation": float(lb_violations.max()),
        "max_ub_violation": float(ub_violations.max()),
        "lb_ok": float(lb_violations.max()) <= tol,
        "ub_ok": float(ub_violations.max()) <= tol,
    }


def check_stochastic_ordering(
    g_list: List[np.ndarray],
    tol: float = 1e-6,
) -> Dict:
    """
    Check stochastic ordering: g^1(t) ≤ g^2(t) ≤ ... ≤ g^n(t) for all t.

    Because σ_1 ≤ σ_2 ≤ … a.s., the survival functions are non-decreasing
    across stages: P(σ_k > t) ≤ P(σ_{k+1} > t).

    Parameters
    ----------
    g_list : list of survival arrays (indexed 0 = stage 1, 1 = stage 2, …)
    tol : tolerance for "violation"

    Returns
    -------
    dict with ordering statistics
    """
    n_stages = len(g_list)
    max_violation = 0.0
    violations = []

    for k in range(n_stages - 1):
        diff = g_list[k] - g_list[k + 1]  # Should be ≤ 0 (g^k ≤ g^{k+1})
        viol = float(np.clip(diff, 0, None).max())
        violations.append(viol)
        max_violation = max(max_violation, viol)

    return {
        "max_order_violation": max_violation,
        "per_stage_violations": violations,
        "is_stochastically_ordered": max_violation <= tol,
    }


def convergence_table(
    errors_by_level: List[Dict],
    level_names: List[str],
    error_key: str = "sup_error",
) -> np.ndarray:
    """
    Build a convergence table showing errors across refinement levels.

    Parameters
    ----------
    errors_by_level : list of error dicts (one per level)
    level_names : names for each level (e.g., ['m=3', 'm=4', 'm=5'])
    error_key : which error metric to extract

    Returns
    -------
    table : (n_levels, 3) array — [level, error, convergence_rate]
    """
    n_levels = len(errors_by_level)
    errors = np.array([e.get(error_key, np.nan) for e in errors_by_level])
    rates = np.full(n_levels, np.nan)

    for i in range(1, n_levels):
        if errors[i - 1] > 0 and errors[i] > 0:
            rates[i] = np.log2(errors[i - 1] / errors[i])

    return np.column_stack([np.arange(n_levels), errors, rates])


def compute_mc_std_errors(
    n_paths: int,
    g_hat: np.ndarray,
) -> np.ndarray:
    """
    Compute Monte Carlo standard errors for survival estimates.

    SE(ĝ(t)) = √(ĝ(t)(1-ĝ(t)) / n_paths)

    Parameters
    ----------
    n_paths : number of MC paths
    g_hat : (J+1,) empirical survival estimates

    Returns
    -------
    std_errors : (J+1,)
    """
    return np.sqrt(g_hat * (1.0 - g_hat) / n_paths)


def summarize_experiment_results(
    survival_error: Dict,
    value_identity_error: Dict,
    barrier_error: Optional[Dict] = None,
    ordering_result: Optional[Dict] = None,
) -> str:
    """
    Format a summary string for experiment results.

    Parameters
    ----------
    survival_error : dict from compute_survival_error
    value_identity_error : dict from compute_value_identity_error
    barrier_error : optional dict from compute_barrier_error
    ordering_result : optional dict from check_pathwise_ordering

    Returns
    -------
    summary : formatted string
    """
    lines = [
        "=" * 60,
        "Experiment Results Summary",
        "=" * 60,
        f"Survival fit:  sup|ĝ-g|  = {survival_error['sup_error']:.4e}",
        f"               L¹|ĝ-g|   = {survival_error['l1_error']:.4e}",
        f"Value identity: sup|u-v̂| = {value_identity_error['sup_error']:.4e}",
        f"               L¹|u-v̂|   = {value_identity_error['l1_error']:.4e}",
    ]
    if barrier_error is not None and barrier_error.get("n_valid", 0) > 0:
        lines += [
            f"Barrier error:  sup|b-b*| = {barrier_error['sup_error']:.4e}",
            f"               L¹|b-b*|   = {barrier_error['l1_error']:.4e}",
            f"               N valid   = {barrier_error['n_valid']}",
        ]
    if ordering_result is not None:
        lines.append(
            f"Ordering: {ordering_result['ordering_satisfied']} "
            f"(violations={ordering_result['n_ordering_violations']})"
        )
    lines.append("=" * 60)
    return "\n".join(lines)
