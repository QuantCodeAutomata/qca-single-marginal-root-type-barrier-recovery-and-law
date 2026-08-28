"""
Barrier extractor: converts the equality set of the value surface into
a barrier curve b^k(t_j) = sup{x : u_j^k(x) - u_j^{k-1}(x) = w_j^k}.

Also encodes full-barrier (w=0) and empty-barrier (no x satisfies equality)
sections that arise in the multi-stage finite-support geometry.

# Custom — Context7 found no library equivalent for Root-type barrier extraction
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import Optional


@dataclass
class BarrierSlice:
    """
    Encodes a single time-slice of a Root-type barrier.

    Attributes
    ----------
    t_j : float — time of this slice
    btype : str — 'lower', 'full', or 'empty'
        'lower': barrier is a single level b (stop if X_t ≤ b)
        'full' : full barrier — stop immediately on activation (w_j = 0 or near 0)
        'empty': no stopping at this time slice
    level : float or np.nan — barrier level (only meaningful for 'lower')
    """

    t_j: float
    btype: str  # 'lower', 'full', 'empty'
    level: float = np.nan

    def is_full(self) -> bool:
        return self.btype == "full"

    def is_empty(self) -> bool:
        return self.btype == "empty"

    def stop_condition(self, x: float) -> bool:
        """Return True if position x triggers stopping for this slice."""
        if self.btype == "full":
            return True
        if self.btype == "lower":
            return x <= self.level
        return False  # empty — never stop

    def stop_condition_array(self, x_arr: np.ndarray) -> np.ndarray:
        """Vectorized stop condition."""
        if self.btype == "full":
            return np.ones(len(x_arr), dtype=bool)
        if self.btype == "lower":
            return x_arr <= self.level
        return np.zeros(len(x_arr), dtype=bool)


def extract_barrier_from_equality(
    u_k: np.ndarray,
    u_km1: np.ndarray,
    w_j: float,
    x_grid: np.ndarray,
    t_j: float,
    eps_bar: float = 1e-4,
    full_barrier_tol: float = 1e-8,
) -> BarrierSlice:
    """
    Extract a single barrier slice at time t_j from the value-surface equality set.

    The stopping region at stage k is: {x : u_j^k(x) - u_j^{k-1}(x) ≥ w_j^k - ε}
    The barrier level is: b^k(t_j) = sup of this set.

    Special cases:
    - If w_j ≈ 0 (no stage-k mass at this time): full barrier
    - If no x satisfies the equality: empty barrier

    Parameters
    ----------
    u_k : np.ndarray, shape (N_x,)
        Value surface u^k(t_j, ·)
    u_km1 : np.ndarray, shape (N_x,)
        Previous stage u^{k-1}(t_j, ·)
    w_j : float
        Stage-k increment w^k(t_j) = g^k(t_j) - g^{k-1}(t_j)
    x_grid : np.ndarray, shape (N_x,)
        State grid
    t_j : float
        Time of this slice
    eps_bar : float
        Tolerance for equality detection
    full_barrier_tol : float
        If w_j < full_barrier_tol, treat as full barrier

    Returns
    -------
    BarrierSlice
    """
    if w_j < full_barrier_tol:
        return BarrierSlice(t_j=t_j, btype="full", level=np.nan)

    diff = u_k - u_km1
    in_stopping_region = diff >= w_j - eps_bar

    if not np.any(in_stopping_region):
        return BarrierSlice(t_j=t_j, btype="empty", level=np.nan)

    # Check if stopping region covers the entire grid (full barrier)
    if np.all(in_stopping_region):
        return BarrierSlice(t_j=t_j, btype="full", level=np.nan)

    # Lower barrier: barrier at the rightmost x satisfying the stopping condition
    barrier_level = x_grid[in_stopping_region].max()

    # Warn if barrier is at grid edge (grid may need to be widened)
    if barrier_level >= x_grid[-2]:
        import warnings
        warnings.warn(
            f"Barrier at t={t_j:.4f} is at right grid edge "
            f"(b={barrier_level:.4f}, x_max={x_grid[-1]:.4f}). "
            "Consider widening the state grid.",
            stacklevel=2,
        )

    return BarrierSlice(t_j=t_j, btype="lower", level=barrier_level)


def extract_barrier_curve(
    u_k_surface: np.ndarray,
    u_km1_surface: np.ndarray,
    w_values: np.ndarray,
    t_grid: np.ndarray,
    x_grid: np.ndarray,
    eps_bar: float = 1e-4,
) -> tuple[list[BarrierSlice], np.ndarray]:
    """
    Extract the full barrier curve for stage k over all time steps.

    Parameters
    ----------
    u_k_surface : (J+1, N_x) — stage k value surface
    u_km1_surface : (J+1, N_x) — stage k-1 value surface
    w_values : (J+1,) — increment w^k(t_j) = g^k(t_j) - g^{k-1}(t_j)
    t_grid : (J+1,) — time grid
    x_grid : (N_x,) — state grid
    eps_bar : float — equality tolerance

    Returns
    -------
    slices : list of BarrierSlice, length J+1
    barrier_levels : np.ndarray of shape (J+1,)
        Barrier levels (NaN for full/empty/t=0 slices)
    """
    J_plus_1 = len(t_grid)
    slices = []
    barrier_levels = np.full(J_plus_1, np.nan)

    for j in range(J_plus_1):
        if j == 0:
            # t=0: degenerate (process not yet started)
            slices.append(BarrierSlice(t_j=t_grid[0], btype="empty", level=np.nan))
            continue

        sl = extract_barrier_from_equality(
            u_k=u_k_surface[j, :],
            u_km1=u_km1_surface[j, :],
            w_j=w_values[j],
            x_grid=x_grid,
            t_j=t_grid[j],
            eps_bar=eps_bar,
        )
        slices.append(sl)
        if sl.btype == "lower":
            barrier_levels[j] = sl.level

    return slices, barrier_levels
