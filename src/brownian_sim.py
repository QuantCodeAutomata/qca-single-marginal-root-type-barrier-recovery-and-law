"""
Brownian motion simulation module.

Generates sample paths X_t = B_t (standard Brownian motion starting at 0)
on a dyadic time grid t_j = j·Δ, j = 0, 1, ..., J.

# Custom — Context7 found no library equivalent for this specific simulation setup
"""

import numpy as np
from typing import Optional


def simulate_bm_paths(
    n_paths: int,
    J: int,
    delta: float,
    x0: float = 0.0,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Simulate n_paths independent Brownian motion paths on a dyadic grid.

    X_{t_j} = X_{t_{j-1}} + Z_j,  Z_j ~ N(0, Δ) i.i.d.

    Parameters
    ----------
    n_paths : number of sample paths
    J : number of time steps (path length = J+1)
    delta : time step Δ
    x0 : starting position (default 0)
    seed : random seed for reproducibility

    Returns
    -------
    paths : np.ndarray, shape (n_paths, J+1)
        paths[i, j] = X_{t_j} for path i.
    """
    rng = np.random.default_rng(seed)
    # Independent N(0,Δ) increments
    increments = rng.normal(0.0, np.sqrt(delta), size=(n_paths, J))
    paths = np.empty((n_paths, J + 1))
    paths[:, 0] = x0
    paths[:, 1:] = np.cumsum(increments, axis=1) + x0
    return paths


def simulate_bm_fine(
    n_paths: int,
    T: float,
    n_steps_fine: int,
    x0: float = 0.0,
    seed: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Simulate Brownian paths on a fine uniform time grid for reference computation.

    Parameters
    ----------
    n_paths : number of paths
    T : total horizon
    n_steps_fine : number of fine time steps
    x0 : starting position
    seed : random seed

    Returns
    -------
    paths_fine : (n_paths, n_steps_fine + 1)
    t_fine : (n_steps_fine + 1,) time grid
    """
    dt = T / n_steps_fine
    rng = np.random.default_rng(seed)
    increments = rng.normal(0.0, np.sqrt(dt), size=(n_paths, n_steps_fine))
    paths_fine = np.empty((n_paths, n_steps_fine + 1))
    paths_fine[:, 0] = x0
    paths_fine[:, 1:] = np.cumsum(increments, axis=1) + x0
    t_fine = np.linspace(0.0, T, n_steps_fine + 1)
    return paths_fine, t_fine


def first_passage_fine(
    paths_fine: np.ndarray,
    t_fine: np.ndarray,
    barrier_func: "Callable[[np.ndarray], np.ndarray]",
    start_from: int = 1,
) -> np.ndarray:
    """
    Compute first-passage times on a fine grid for a given (lower) barrier function.

    τ = inf{t_j ≥ t_{start_from} : X_{t_j} ≤ barrier_func(t_j)}

    Parameters
    ----------
    paths_fine : (n_paths, n_steps+1)
    t_fine : (n_steps+1,) time grid
    barrier_func : callable mapping time array → barrier levels
    start_from : first time index to check (default 1 to avoid spurious t=0 stop)

    Returns
    -------
    tau : (n_paths,) first-passage times, T+1 for paths that never hit the barrier
    """
    n_paths, n_steps_p1 = paths_fine.shape
    T_val = t_fine[-1]
    tau = np.full(n_paths, T_val * 2.0)  # Sentinel: never stopped

    barrier_levels = barrier_func(t_fine[start_from:])

    for j_idx in range(len(t_fine) - start_from):
        j = j_idx + start_from
        hit = (paths_fine[:, j] <= barrier_levels[j_idx]) & (tau > T_val)
        tau[hit] = t_fine[j]

    return tau
