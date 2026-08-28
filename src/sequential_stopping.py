"""
Sequential stopping module.

Applies the recovered Root-type barriers to forward Brownian paths,
respecting sequential activation: stage k can only stop after stage k-1 has stopped.

Also implements a NAIVE control (incorrect activation) for negative-control comparison.

# Custom — Context7 found no library equivalent for sequential Root barrier stopping
"""

import numpy as np
from typing import List, Optional, Tuple

from src.barrier_extractor import BarrierSlice


def apply_single_stage_stopping(
    paths: np.ndarray,
    barrier_levels: np.ndarray,
    t_grid: np.ndarray,
    start_j: int = 1,
) -> np.ndarray:
    """
    Apply a single-stage stopping rule to Brownian paths.

    σ₁ = first t_j > 0 such that X_{t_j} ≤ b¹(t_j).

    Parameters
    ----------
    paths : (n_paths, J+1) — Brownian paths
    barrier_levels : (J+1,) — barrier levels b¹(t_j), NaN for non-lower slices
    t_grid : (J+1,) — time grid
    start_j : first j to check (default 1, to avoid spurious stop at t=0)

    Returns
    -------
    stopping_times : (n_paths,) — first-passage times (T_sentinel for paths not stopped)
    """
    n_paths, J_plus_1 = paths.shape
    J = J_plus_1 - 1
    T_sentinel = t_grid[-1] * 2.0

    stopping_times = np.full(n_paths, T_sentinel)

    for j in range(start_j, J + 1):
        b_j = barrier_levels[j]
        if np.isnan(b_j) or np.isinf(b_j):
            continue  # Empty or full barrier — handle separately

        # Stop paths that:
        # 1. Haven't stopped yet
        # 2. Are below or at the barrier
        not_stopped = stopping_times >= T_sentinel
        below_barrier = paths[:, j] <= b_j
        should_stop = not_stopped & below_barrier
        stopping_times[should_stop] = t_grid[j]

    return stopping_times


def apply_sequential_stopping(
    paths: np.ndarray,
    slices_list: List[List[BarrierSlice]],
    t_grid: np.ndarray,
    start_j: int = 1,
) -> List[np.ndarray]:
    """
    Apply the full sequential stopping rule for n stages.

    For stage k, a path can only stop after stage k-1 has stopped.
    If the stage-k barrier is 'full' at t_j, the path stops at the first
    grid time after stage k-1 stops (during the full-barrier period).

    Parameters
    ----------
    paths : (n_paths, J+1) — Brownian paths
    slices_list : list of n_stages barrier slice lists (each of length J+1)
    t_grid : (J+1,) — time grid
    start_j : first j to check for stage 1

    Returns
    -------
    stopping_times_list : list of n_stages arrays of shape (n_paths,)
    """
    n_stages = len(slices_list)
    n_paths = paths.shape[0]
    J = len(t_grid) - 1
    T_sentinel = t_grid[-1] * 2.0

    # Stage 0: degenerate — always stopped at t=0
    prev_sigma = np.zeros(n_paths)  # σ_0 = 0

    stopping_times_list = []

    for k in range(n_stages):
        slices_k = slices_list[k]
        sigma_k = np.full(n_paths, T_sentinel)

        for j in range(start_j if k == 0 else 1, J + 1):
            sl = slices_k[j]
            t_j = t_grid[j]

            # Stage k is active for paths where stage k-1 has already stopped
            activated = prev_sigma < t_j  # Boolean array (n_paths,)
            not_yet_stopped = sigma_k >= T_sentinel

            eligible = activated & not_yet_stopped

            if not np.any(eligible):
                continue

            if sl.btype == "full":
                # Full barrier: all eligible paths stop immediately
                sigma_k[eligible] = t_j

            elif sl.btype == "lower":
                b_j = sl.level
                below_barrier = paths[:, j] <= b_j
                should_stop = eligible & below_barrier
                sigma_k[should_stop] = t_j

            # btype == 'empty': no stopping at this slice

        stopping_times_list.append(sigma_k)
        prev_sigma = sigma_k

    return stopping_times_list


def apply_naive_stopping(
    paths: np.ndarray,
    slices_list: List[List[BarrierSlice]],
    t_grid: np.ndarray,
    start_j: int = 1,
) -> List[np.ndarray]:
    """
    NAIVE (incorrect) stopping rule — negative control.

    Ignores sequential activation: allows stage k to trigger whenever the
    path enters the stage-k barrier region, regardless of whether stage k-1
    has occurred. This produces incorrect law matching and ordering violations.

    Parameters
    ----------
    (same as apply_sequential_stopping)

    Returns
    -------
    stopping_times_list : list of n_stages arrays (will show pathological behavior)
    """
    n_stages = len(slices_list)
    n_paths = paths.shape[0]
    J = len(t_grid) - 1
    T_sentinel = t_grid[-1] * 2.0

    stopping_times_list = []

    for k in range(n_stages):
        slices_k = slices_list[k]
        sigma_k = np.full(n_paths, T_sentinel)

        for j in range(start_j, J + 1):
            sl = slices_k[j]
            t_j = t_grid[j]

            not_yet_stopped = sigma_k >= T_sentinel

            if sl.btype == "full":
                sigma_k[not_yet_stopped] = t_j

            elif sl.btype == "lower":
                b_j = sl.level
                below_barrier = paths[:, j] <= b_j
                should_stop = not_yet_stopped & below_barrier
                sigma_k[should_stop] = t_j

        stopping_times_list.append(sigma_k)

    return stopping_times_list


def check_pathwise_ordering(
    stopping_times_list: List[np.ndarray],
) -> dict:
    """
    Verify pathwise ordering σ_1 ≤ σ_2 ≤ ... ≤ σ_n for each path.

    Parameters
    ----------
    stopping_times_list : list of n stages of (n_paths,) arrays

    Returns
    -------
    dict with ordering statistics
    """
    n_stages = len(stopping_times_list)
    n_paths = len(stopping_times_list[0])

    total_violations = 0
    for k in range(n_stages - 1):
        violations = np.sum(stopping_times_list[k] > stopping_times_list[k + 1] + 1e-12)
        total_violations += violations

    return {
        "n_ordering_violations": int(total_violations),
        "n_paths": n_paths,
        "ordering_satisfied": total_violations == 0,
        "fraction_violations": total_violations / (n_paths * (n_stages - 1)),
    }
