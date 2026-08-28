"""
Target generation for multi-marginal experiments.

Generates target survival functions g^k(t) by forward simulation of
sequential stopping with known barriers, on a fine grid to avoid inverse crime.

The fine forward grid uses a much smaller time step than the inverse-solver grid.

# Custom — Context7 found no library equivalent for this sequential simulation setup
"""

import numpy as np
from typing import Callable, List, Optional, Tuple
from scipy.stats import norm


def generate_multistage_targets(
    barrier_funcs: List[Callable[[np.ndarray], np.ndarray]],
    T: float,
    n_steps_fine: int,
    n_paths: int,
    seed: int = 42,
    x0: float = 0.0,
    full_barrier_times: Optional[List[Optional[float]]] = None,
) -> Tuple[List[np.ndarray], np.ndarray]:
    """
    Generate target survival functions by forward simulation on a fine grid.

    For stage k, b^{k,*}(t) is the true lower barrier (barrier_funcs[k-1]).
    Optional 'full_barrier_times[k]' specifies an end-time for a full barrier
    on [0, t_full] (as in Example 2.3's stage 2).

    Sequential activation: stage k can only start after stage k-1 has stopped.

    Parameters
    ----------
    barrier_funcs : list of n_stages callables b^k(t) → barrier level
    T : total time horizon
    n_steps_fine : number of fine time steps
    n_paths : number of simulation paths
    seed : random seed (keep SEPARATE from inverse-solver validation seed)
    x0 : starting position (default 0)
    full_barrier_times : list of optional floats; if full_barrier_times[k] = t_f,
        then stage k+1 is a full barrier on [σ_{k}, t_f] and a lower barrier after

    Returns
    -------
    g_list : list of n_stages arrays of shape (n_steps_fine+1,)
        Survival function estimates g^k(t) on the fine time grid.
    t_fine : (n_steps_fine+1,) fine time grid
    """
    n_stages = len(barrier_funcs)
    dt_fine = T / n_steps_fine
    t_fine = np.linspace(0.0, T, n_steps_fine + 1)

    rng = np.random.default_rng(seed)
    increments = rng.normal(0.0, np.sqrt(dt_fine), size=(n_paths, n_steps_fine))
    paths = np.empty((n_paths, n_steps_fine + 1))
    paths[:, 0] = x0
    paths[:, 1:] = np.cumsum(increments, axis=1) + x0

    if full_barrier_times is None:
        full_barrier_times = [None] * n_stages

    # Precompute barrier levels for all stages at fine grid
    barrier_levels = []
    for k in range(n_stages):
        b_levels = barrier_funcs[k](t_fine[1:])  # Shape (n_steps_fine,)
        barrier_levels.append(b_levels)

    stopping_times = [np.full(n_paths, T * 2.0) for _ in range(n_stages)]

    # Stage 0 is degenerate: σ_0 = 0
    prev_stopped_time = np.zeros(n_paths)  # σ_0 = 0

    for k in range(n_stages):
        sigma_k = np.full(n_paths, T * 2.0)  # Sentinel: not stopped
        t_full = full_barrier_times[k]

        for j_idx in range(n_steps_fine):
            j = j_idx + 1  # Time index (j=0 is start)
            t_j = t_fine[j]

            # Stage k can only stop after stage k-1 has stopped
            activated = prev_stopped_time < t_j  # Boolean: stage k is active at t_j

            if t_full is not None and t_j <= t_full:
                # Full barrier on [0, t_full]: stop immediately on activation
                can_stop_full = activated & (sigma_k > T)
                sigma_k = np.where(can_stop_full, t_j, sigma_k)
            else:
                # Lower barrier: stop if X_{t_j} ≤ b^k(t_j)
                b_k_j = barrier_levels[k][j_idx]
                hit_barrier = paths[:, j] <= b_k_j
                can_stop = activated & hit_barrier & (sigma_k > T)
                sigma_k = np.where(can_stop, t_j, sigma_k)

        stopping_times[k] = sigma_k
        prev_stopped_time = sigma_k

    # Compute survival functions on fine grid
    g_list = []
    for k in range(n_stages):
        g_k = np.array([np.mean(stopping_times[k] > t) for t in t_fine])
        g_k = np.clip(g_k, 0.0, 1.0)
        g_list.append(g_k)

    # Verify stochastic order: g^1 ≤ g^2 ≤ ... pointwise
    # (σ_1 ≤ σ_2 a.s. ⟹ P(σ_1>t) ≤ P(σ_2>t) for all t)
    for k in range(n_stages - 1):
        if not np.all(g_list[k + 1] >= g_list[k] - 1e-3):
            import warnings
            warnings.warn(
                f"Stochastic order violated between stages {k+1} and {k+2}: "
                f"g^{k+2} < g^{k+1} at some t. "
                "Check barrier and full_barrier_times specifications.",
                stacklevel=2,
            )

    return g_list, t_fine


def interpolate_survival_to_grid(
    g_fine: np.ndarray,
    t_fine: np.ndarray,
    t_coarse: np.ndarray,
) -> np.ndarray:
    """
    Interpolate a survival function from fine to coarse time grid.

    Uses monotone PCHIP interpolation to preserve non-increasing property.

    Parameters
    ----------
    g_fine : (n_fine+1,) survival values on fine grid
    t_fine : (n_fine+1,) fine time grid
    t_coarse : (J+1,) coarse time grid

    Returns
    -------
    g_coarse : (J+1,) survival values on coarse grid
    """
    from scipy.interpolate import PchipInterpolator  # Context7 confirmed: monotone interpolation
    interp = PchipInterpolator(t_fine, g_fine, extrapolate=False)
    g_coarse = interp(t_coarse)
    g_coarse = np.where(np.isnan(g_coarse), g_fine[-1], g_coarse)
    return np.clip(g_coarse, 0.0, 1.0)


def design_nonordered_barriers(n_stages: int = 2) -> List[Callable]:
    """
    Design synthetic ground-truth barriers that are NOT geometrically ordered.

    For n=2:
      - Stage 1: lower barrier b^{1,*}(t) = -0.5 - 0.2·t  (simple decreasing)
      - Stage 2: lower barrier b^{2,*}(t) = -1.5           (flat at deeper level)
        but with a 'full barrier' on [0, 0.5] (stage 2 stops immediately on activation)

    Non-ordering: at t=0.5, the stage-2 full barrier extends to +∞ > b^{1,*}(0.5),
    so the geometric sets are NOT nested.

    Returns
    -------
    barrier_funcs : list of callables
    full_barrier_times : list of optional floats (end times for full-barrier sections)
    """
    if n_stages == 2:
        def b1(t: np.ndarray) -> np.ndarray:
            return -0.5 - 0.2 * np.asarray(t)

        def b2(t: np.ndarray) -> np.ndarray:
            return -1.5 * np.ones_like(np.asarray(t))

        return [b1, b2], [None, 0.5]  # Stage 2 full barrier on [0, 0.5]

    elif n_stages == 3:
        def b1(t: np.ndarray) -> np.ndarray:
            return -0.5 - 0.1 * np.asarray(t)

        def b2(t: np.ndarray) -> np.ndarray:
            return -1.2 * np.ones_like(np.asarray(t))

        def b3(t: np.ndarray) -> np.ndarray:
            return -2.0 - 0.1 * np.asarray(t)

        return [b1, b2, b3], [None, 0.3, None]

    else:
        raise ValueError(f"n_stages must be 2 or 3, got {n_stages}")
