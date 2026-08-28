"""
Barrier geometry module.

Encodes the geometric structure of Root-type barriers in the multi-stage problem.
A barrier slice can be:
  - 'lower': stop if X_t ≤ b (the common Root barrier type)
  - 'full': stop immediately on stage activation (entire line is stopping set)
  - 'empty': no stopping at this time slice

The finite-support geometry from the paper: at non-atom times where w^k(t) = 0,
the barrier section is the whole line; where w^k(t) > 0, it is a lower boundary.

# Custom — Context7 found no library equivalent for Root barrier geometry encoding
"""

import numpy as np
from typing import List, Optional, Tuple
from src.barrier_extractor import BarrierSlice


def build_barrier_geometry(
    barrier_levels: np.ndarray,
    w_values: np.ndarray,
    t_grid: np.ndarray,
    x_grid: np.ndarray,
    eps_bar: float = 1e-4,
    full_barrier_tol: float = 1e-8,
) -> List[BarrierSlice]:
    """
    Build a list of BarrierSlice objects encoding the full barrier geometry.

    Parameters
    ----------
    barrier_levels : (J+1,) — raw barrier levels (NaN for full/empty)
    w_values : (J+1,) — stage increment values w^k(t_j)
    t_grid : (J+1,) — time grid
    x_grid : (N_x,) — state grid
    eps_bar : float — tolerance for finite barrier detection
    full_barrier_tol : float — w values below this are treated as full barrier

    Returns
    -------
    slices : list of BarrierSlice
    """
    J_plus_1 = len(t_grid)
    slices = []

    for j in range(J_plus_1):
        t_j = t_grid[j]
        w_j = w_values[j]
        b_j = barrier_levels[j]

        if j == 0:
            slices.append(BarrierSlice(t_j=t_j, btype="empty", level=np.nan))
            continue

        if w_j < full_barrier_tol:
            # No stage-k mass at this time → full barrier (stop immediately on activation)
            slices.append(BarrierSlice(t_j=t_j, btype="full", level=np.nan))
        elif np.isnan(b_j) or np.isinf(b_j) and b_j < 0:
            # Empty: no x satisfies equality
            slices.append(BarrierSlice(t_j=t_j, btype="empty", level=np.nan))
        elif np.isinf(b_j) and b_j > 0:
            # Whole line: full barrier (should not normally occur with finite w_j)
            slices.append(BarrierSlice(t_j=t_j, btype="full", level=np.nan))
        else:
            slices.append(BarrierSlice(t_j=t_j, btype="lower", level=float(b_j)))

    return slices


def check_barrier_ordering(
    slices_list: List[List[BarrierSlice]],
    t_grid: np.ndarray,
) -> dict:
    """
    Check whether barriers are geometrically ordered or not.

    For each time t_j, compare barrier levels across stages.
    Returns statistics on ordering violations (lower stage barrier above higher).

    Parameters
    ----------
    slices_list : list of barrier slice lists, one per stage
    t_grid : (J+1,) time grid

    Returns
    -------
    dict with ordering statistics
    """
    n_stages = len(slices_list)
    J_plus_1 = len(t_grid)

    n_ordered = 0
    n_non_ordered = 0
    n_partial = 0  # full or empty slices

    for j in range(1, J_plus_1):
        levels = []
        has_partial = False
        for k in range(n_stages):
            sl = slices_list[k][j]
            if sl.btype in ("full", "empty"):
                has_partial = True
                break
            levels.append(sl.level)

        if has_partial:
            n_partial += 1
            continue

        # Check if levels are non-increasing (ordered: b^1 ≥ b^2 ≥ ...)
        is_ordered = all(levels[i] >= levels[i + 1] for i in range(len(levels) - 1))
        if is_ordered:
            n_ordered += 1
        else:
            n_non_ordered += 1

    return {
        "n_ordered": n_ordered,
        "n_non_ordered": n_non_ordered,
        "n_partial": n_partial,
        "fraction_non_ordered": n_non_ordered / max(1, n_ordered + n_non_ordered),
    }


def barrier_to_array(
    slices: List[BarrierSlice],
    default_lower: float = -np.inf,
    default_full: float = np.inf,
) -> np.ndarray:
    """
    Convert barrier slices to a numeric array for plotting.

    Parameters
    ----------
    slices : list of BarrierSlice
    default_lower : value for 'empty' slices (no stopping)
    default_full : value for 'full' slices (full barrier)

    Returns
    -------
    levels : array of shape (J+1,)
    """
    levels = np.empty(len(slices))
    for j, sl in enumerate(slices):
        if sl.btype == "lower":
            levels[j] = sl.level
        elif sl.btype == "full":
            levels[j] = default_full
        else:
            levels[j] = default_lower
    return levels
