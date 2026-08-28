"""
Multi-stage backward recursion for Root-type barriers.

Implements the full n-stage dyadic recursion:

  u_j^k(x) = min{ u_j^{k-1}(x) + w_j^k,  E[u_{j-1}^k(x + Z_Δ)] }

where w_j^k = g^k(t_j) - g^{k-1}(t_j) ≥ 0 (incremental survival).

The stage-k barrier is: R^k = {(t_j,x) : u_j^k(x) - u_j^{k-1}(x) = w_j^k}

# Custom — Context7 found no library equivalent for multi-stage Root-type recursion
"""

import numpy as np
from typing import List, Optional, Tuple

from src.backward_solver import BackwardSolver, _enforce_nonincreasing
from src.barrier_extractor import BarrierSlice, extract_barrier_curve


class MultiStageBackwardSolver:
    """
    Solves the n-stage backward recursion for multiple target laws in stochastic order.

    Parameters
    ----------
    x_grid : np.ndarray — uniform state grid
    delta : float — time step Δ
    n_sigma_kernel : float — Gaussian kernel truncation
    eps_bar : float — barrier extraction tolerance
    """

    def __init__(
        self,
        x_grid: np.ndarray,
        delta: float,
        n_sigma_kernel: float = 5.0,
        eps_bar: float = 1e-4,
    ) -> None:
        self.x_grid = np.asarray(x_grid, dtype=float)
        self.N_x = len(x_grid)
        self.dx = (x_grid[-1] - x_grid[0]) / (len(x_grid) - 1)
        self.delta = delta
        self.eps_bar = eps_bar
        # Reuse the single-stage solver's convolution machinery
        self._base_solver = BackwardSolver(x_grid, delta, n_sigma_kernel, eps_bar)

    def solve(
        self,
        g_list: List[np.ndarray],
    ) -> Tuple[List[np.ndarray], List[np.ndarray], List[List[BarrierSlice]]]:
        """
        Solve all n stages of the backward recursion.

        Parameters
        ----------
        g_list : list of n_stages arrays of shape (J+1,)
            g_list[k] = g^{k+1}(t_j) for k=0,...,n-1 (0-indexed)
            Must satisfy g_list[k] ≤ g_list[k+1] pointwise (stochastic ordering:
            σ_1 ≤ σ_2 a.s. ⟹ P(σ_1>t) ≤ P(σ_2>t) ⟹ g^1 ≤ g^2 ≤ …).
            g_list[k][0] = 1.0 for all k.

        Returns
        -------
        u_surfaces : list of (J+1, N_x) arrays — u^k value surfaces
        barrier_levels_list : list of (J+1,) arrays — barrier levels per stage
        barrier_slices_list : list of lists of BarrierSlice — full barrier encoding
        """
        n_stages = len(g_list)
        J = len(g_list[0]) - 1

        # Validate stochastic ordering: σ_1 ≤ σ_2 a.s. ⟹ g^1(t) ≤ g^2(t) ≤ …
        # (later stopping times have *larger* survival probabilities)
        for k in range(n_stages - 1):
            if not np.all(g_list[k + 1] >= g_list[k] - 1e-6):
                raise ValueError(
                    f"Stochastic ordering violated: g^{k+2}(t) < g^{k+1}(t) "
                    f"at some t. Ensure g_list is non-decreasing across stages "
                    f"(μ₁ ≤_st μ₂ ≤_st … means P(σ_1>t) ≤ P(σ_2>t))."
                )

        # u^0: degenerate stage — all zeros (σ_0 = 0 always)
        u_prev = np.zeros((J + 1, self.N_x))

        u_surfaces = []
        barrier_levels_list = []
        barrier_slices_list = []

        for k in range(n_stages):
            g_k = g_list[k]

            if k == 0:
                # Stage 1: predecessor is zero (degenerate σ_0 = 0)
                g_km1 = np.zeros(J + 1)
            else:
                g_km1 = g_list[k - 1]

            u_k, barriers_k = self._solve_stage(g_k, g_km1, u_prev)

            # Increment w^k(t_j) = g^k(t_j) - g^{k-1}(t_j)
            w_values_k = g_k - g_km1

            slices_k, barrier_levels_k = extract_barrier_curve(
                u_k_surface=u_k,
                u_km1_surface=u_prev,
                w_values=w_values_k,
                t_grid=np.arange(J + 1) * self.delta,
                x_grid=self.x_grid,
                eps_bar=self.eps_bar,
            )

            u_surfaces.append(u_k)
            barrier_levels_list.append(barrier_levels_k)
            barrier_slices_list.append(slices_k)

            u_prev = u_k

        return u_surfaces, barrier_levels_list, barrier_slices_list

    def _solve_stage(
        self,
        g_k: np.ndarray,
        g_km1: np.ndarray,
        u_km1_surface: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Solve one stage of the recursion:

          u_j^k(x) = min{ u_j^{k-1}(x) + w_j^k,  E[u_{j-1}^k(x + Z_Δ)] }

        Initial condition: u_0^k(x) = 1_{x < 0} (same for all stages)

        Parameters
        ----------
        g_k : (J+1,) — target survival for stage k
        g_km1 : (J+1,) — target survival for stage k-1 (zeros for k=1)
        u_km1_surface : (J+1, N_x) — previous stage u^{k-1} surface

        Returns
        -------
        u_k_surface : (J+1, N_x)
        barriers_k : (J+1,) — raw barrier levels from equality condition
        """
        J = len(g_k) - 1
        N_x = self.N_x
        x_grid = self.x_grid
        bs = self._base_solver

        u_k = np.zeros((J + 1, N_x))
        barriers_k = np.full(J + 1, np.nan)

        # Initial condition: u_0^k(x) = 1_{x < 0} for all k
        u_k[0, :] = (x_grid < 0.0).astype(float)

        for j in range(1, J + 1):
            w_j = g_k[j] - g_km1[j]  # Stage-k increment

            # Left boundary: u^k(t_{j-1}, x→-∞) = g^k(t_{j-1})
            left_val = g_k[j - 1]
            right_val = 0.0

            # Continuation: E[u_{j-1}^k(x + Z_Δ)]
            continuation = bs._gaussian_expectation(u_k[j - 1, :], left_val, right_val)

            # Stop: u_j^{k-1}(x) + w_j^k
            stop_val = u_km1_surface[j, :] + w_j

            # Backward recursion: min of stop and continue
            u_j = np.minimum(stop_val, continuation)

            # Post-process: enforce non-increasing, clip to [u_{k-1}, u_{k-1} + w_j]
            u_j = _enforce_nonincreasing(u_j)

            # Clip: u^{k-1}(t_j,x) ≤ u^k(t_j,x) ≤ u^{k-1}(t_j,x) + w_j
            lower_bound = u_km1_surface[j, :]
            upper_bound = u_km1_surface[j, :] + w_j
            u_j = np.clip(u_j, lower_bound, upper_bound)

            u_k[j, :] = u_j

            # Extract raw barrier
            diff = u_j - u_km1_surface[j, :]
            in_stopping_region = diff >= w_j - bs.eps_bar
            if np.any(in_stopping_region):
                barriers_k[j] = x_grid[in_stopping_region].max()
            else:
                barriers_k[j] = -np.inf

        return u_k, barriers_k

    def validate_stage_increments(
        self,
        u_surfaces: List[np.ndarray],
        g_list: List[np.ndarray],
    ) -> dict:
        """
        Validate internal consistency of multi-stage value surfaces.

        Checks: 0 ≤ u^k - u^{k-1} ≤ w^k for all k, j, x.

        Returns dict with max violations per check.
        """
        n_stages = len(u_surfaces)
        violations = {}

        u_prev_surf = np.zeros_like(u_surfaces[0])  # u^0 = 0

        for k in range(n_stages):
            u_k = u_surfaces[k]
            g_k = g_list[k]

            if k == 0:
                g_km1 = np.zeros(len(g_k))
            else:
                g_km1 = g_list[k - 1]

            w_k = (g_k - g_km1)[:, np.newaxis]  # (J+1, 1)

            increment = u_k - u_prev_surf
            lb_viol = float(np.clip(-increment, 0, None).max())
            ub_viol = float(np.clip(increment - w_k, 0, None).max())

            violations[f"stage_{k+1}_lb_violation"] = lb_viol
            violations[f"stage_{k+1}_ub_violation"] = ub_viol

            u_prev_surf = u_k

        return violations
