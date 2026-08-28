"""
Backward solver for the single-marginal Root-type barrier.

Implements the dyadic finite-support recursion:

  u_j^1(x) = min{ g¹(t_j),  E[u_{j-1}^1(x + Z_Δ)] }

where Z_Δ ~ N(0,Δ), starting from u_0^1(x) = 1_{x < 0}.

The continuation operator is approximated by deterministic Gaussian convolution
on a uniform state grid.

# Custom — Context7 found no library equivalent for Root-type barrier recursion
# Using scipy.signal convolution — Context7 confirmed
"""

import numpy as np
from scipy.interpolate import PchipInterpolator  # Context7 confirmed: monotone interpolation
from scipy.stats import norm as _scipy_norm  # for exact j=1 CDF formula
from typing import Optional, Tuple
import warnings


class BackwardSolver:
    """
    Dyadic backward recursion for a single target survival function.

    Constructs u^1 on [t_0=0, T] × [x_min, x_max] such that
    u^1(t,x) = P(σ₁ > t, X_t > x) under the stopping rule defined by the
    recovered barrier.

    Parameters
    ----------
    x_grid : np.ndarray
        Uniform state grid, shape (N_x,).
    delta : float
        Time step Δ = 2^{-m}.
    n_sigma_kernel : float
        Truncation for Gaussian kernel (default 5σ).
    eps_bar : float
        Tolerance for barrier extraction: equality within ε_bar is treated as
        equality.
    """

    def __init__(
        self,
        x_grid: np.ndarray,
        delta: float,
        n_sigma_kernel: float = 5.0,
        eps_bar: float = 1e-4,
        min_kernel_half_width: float = 0.0,
    ) -> None:
        if len(x_grid) < 10:
            raise ValueError("x_grid must have at least 10 points.")
        if delta <= 0:
            raise ValueError(f"delta must be positive, got {delta}")

        self.x_grid = np.asarray(x_grid, dtype=float)
        self.N_x = len(x_grid)
        self.dx = (x_grid[-1] - x_grid[0]) / (len(x_grid) - 1)
        self.delta = delta
        self.eps_bar = eps_bar
        self._n_sigma_kernel = n_sigma_kernel
        # Absolute minimum half-width (independent of σ).  For a benchmark
        # whose j=1 barrier lies at distance ~ a from x=0, set this ≥ a to
        # ensure the kernel spans the initial-condition step.
        self._min_kernel_half_width = min_kernel_half_width
        self._kernel, self._M = self._build_kernel()

    def _build_kernel(self) -> Tuple[np.ndarray, int]:
        """
        Precompute the N(0, Δ) kernel on the discrete state grid.

        M is the larger of n_sigma_kernel * σ and min_kernel_half_width.
        Returns kernel[k] = φ_Δ(k·dx) for k = 0,...,2M, and half-width M.
        """
        sigma = np.sqrt(self.delta)
        M_sigma = max(1, int(np.ceil(self._n_sigma_kernel * sigma / self.dx)))
        M_abs = max(1, int(np.ceil(self._min_kernel_half_width / self.dx))) \
            if self._min_kernel_half_width > 0 else 1
        M = max(M_sigma, M_abs)
        k_vals = np.arange(0, 2 * M + 1)
        z_vals = (k_vals - M) * self.dx
        kernel = np.exp(-(z_vals ** 2) / (2.0 * self.delta))
        kernel /= kernel.sum()  # Discrete normalization (sums to 1)
        return kernel, M

    def _gaussian_expectation(
        self, u: np.ndarray, left_val: float, right_val: float = 0.0
    ) -> np.ndarray:
        """
        Compute E[u(x + Z_Δ)] on the state grid via discrete convolution.

        Padding: left tail uses left_val (≈ g(t_{j-1})), right tail uses 0.

        Parameters
        ----------
        u : shape (N_x,), value function at previous time step
        left_val : boundary value as x → -∞
        right_val : boundary value as x → +∞ (default 0)

        Returns
        -------
        continuation : shape (N_x,), E[u(x + Z_Δ)]
        """
        M = self._M
        # Pad with boundary values
        u_padded = np.concatenate(
            [np.full(M, left_val), u, np.full(M, right_val)]
        )
        # Discrete correlation: result[l] = Σ_k u_padded[l+k] * kernel[k]
        # This equals E[u(x_l + Z_Δ)] where Z_Δ ~ N(0,Δ) discretized
        result = np.correlate(u_padded, self._kernel, mode="valid")
        assert len(result) == self.N_x, (
            f"Convolution size mismatch: expected {self.N_x}, got {len(result)}"
        )
        return result

    def solve(
        self,
        g1_values: np.ndarray,
        u_prev_surface: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Solve the stage-1 (single-marginal) backward recursion.

        Recursion: u_j^1(x) = min{ g¹(t_j),  E[u_{j-1}^1(x + Z_Δ)] }

        Initial condition: u_0^1(x) = 1_{x < 0}  (process starts at 0)

        Parameters
        ----------
        g1_values : array of shape (J+1,)
            Target survival values g¹(t_j) for j=0,...,J.
            g1_values[0] = 1.0 (survival at t=0).
        u_prev_surface : optional array of shape (J+1, N_x)
            Previous-stage value surface u^{k-1}. For stage 1, this is 0.
            If None, defaults to zeros (stage 1 from degenerate σ_0=0).

        Returns
        -------
        u_surface : np.ndarray, shape (J+1, N_x)
            Value surface u^1(t_j, x_l).
        barriers : np.ndarray, shape (J+1,)
            Recovered barrier levels b¹(t_j). NaN for t=0.
        """
        J = len(g1_values) - 1
        N_x = self.N_x
        x_grid = self.x_grid

        if u_prev_surface is None:
            # Stage 1: predecessor is degenerate stopping at t=0
            # u^0(t,x) = 0 for all t > 0 (σ_0 = 0 always)
            u_prev_surface = np.zeros((J + 1, N_x))

        u_surface = np.zeros((J + 1, N_x))
        barriers = np.full(J + 1, np.nan)

        # Initial condition at j=0: u_0^1(x) = 1_{x < 0}
        # The process starts at 0; P(σ_1 > 0, X_0 > x) = 1 if x < 0 else 0
        u_surface[0, :] = (x_grid < 0.0).astype(float)

        sigma = np.sqrt(self.delta)

        for j in range(1, J + 1):
            w_j = g1_values[j]  # = g¹(t_j)

            # Left boundary: u(t_{j-1}, x→-∞) = g¹(t_{j-1})
            left_val = g1_values[j - 1]
            # Right boundary: u(t_{j-1}, x→+∞) = 0
            right_val = 0.0

            # Continuation value: E[u_{j-1}(x + Z_Δ)]
            if j == 1:
                # u_0 = 1_{x<0}, so E[u_0(x+Z)] = P(x+Z < 0) = Φ(-x/σ) exactly.
                # Using the exact CDF avoids the kernel-truncation error at j=1
                # when the barrier lies far in the tail of the kernel.
                continuation = _scipy_norm.cdf(-x_grid / sigma)
            else:
                continuation = self._gaussian_expectation(
                    u_surface[j - 1, :], left_val, right_val
                )

            # Stop value: u_j^{k-1}(x) + w_j = 0 + g¹(t_j) for stage 1
            stop_val = u_prev_surface[j, :] + w_j

            # Backward recursion: minimum of stop and continue
            u_j = np.minimum(stop_val, continuation)

            # Enforce non-increasing in x via PCHIP isotonic correction
            # (small numerical violations can occur; theory guarantees monotonicity)
            u_j = _enforce_nonincreasing(u_j)

            # Clip to valid range [0, w_j]
            u_j = np.clip(u_j, 0.0, w_j)

            u_surface[j, :] = u_j

            # Extract barrier: find sup{x : continuation(x) - u_prev_j(x) = w_j}
            # Use the RAW continuation (before the min/clip) for sub-grid interpolation.
            # After clipping, diff is flat at w_j in the stopping region and cannot be
            # interpolated; the raw continuation is smooth and crosses w_j cleanly.
            if w_j > 1e-6:
                # f(x) = continuation(x) - u_prev_j(x) - w_j
                # stopping region: f ≥ 0, continuation region: f < 0
                u_prev_j = u_prev_surface[j, :]
                f = continuation - u_prev_j - w_j
                if f[0] < 0:
                    # No stopping region on this grid
                    barriers[j] = -np.inf
                elif f[-1] >= -self.eps_bar:
                    # Stopping region reaches right edge — grid too narrow
                    barriers[j] = x_grid[-1]
                else:
                    # Find rightmost sign change f ≥ 0 → f < 0
                    transitions = np.where((f[:-1] >= 0) & (f[1:] < 0))[0]
                    if len(transitions) == 0:
                        barriers[j] = x_grid[f >= -self.eps_bar].max() if np.any(f >= -self.eps_bar) else -np.inf
                    else:
                        idx = transitions[-1]
                        x0, x1 = x_grid[idx], x_grid[idx + 1]
                        f0, f1 = f[idx], f[idx + 1]
                        denom = f1 - f0
                        barriers[j] = x0 - f0 * (x1 - x0) / denom if abs(denom) > 1e-15 else (x0 + x1) / 2.0
            else:
                barriers[j] = np.nan  # Too little mass — barrier not extractable

        return u_surface, barriers

    def validate_internal_consistency(
        self, u_surface: np.ndarray, g1_values: np.ndarray
    ) -> dict:
        """
        Check internal consistency conditions implied by theory:
          1. 0 ≤ u_j(x) ≤ g¹(t_j)
          2. u_j(x) is non-increasing in x
          3. Left limit ≈ g¹(t_j), right limit ≈ 0

        Parameters
        ----------
        u_surface : (J+1, N_x) value surface
        g1_values : (J+1,) survival values

        Returns
        -------
        dict with check results and max violations
        """
        J_plus_1, N_x = u_surface.shape
        J = J_plus_1 - 1

        violations_bounds = []
        violations_monotone = []
        left_limit_errors = []
        right_limit_errors = []

        for j in range(1, J + 1):
            u_j = u_surface[j, :]
            w_j = g1_values[j]

            # Check 1: bounds
            lb_viol = max(0.0, -u_j.min())
            ub_viol = max(0.0, (u_j - w_j).max())
            violations_bounds.append(max(lb_viol, ub_viol))

            # Check 2: monotonicity
            diff_x = np.diff(u_j)
            mono_viol = max(0.0, diff_x.max())
            violations_monotone.append(mono_viol)

            # Check 3: boundary limits
            left_limit_errors.append(abs(u_j[0] - w_j))
            right_limit_errors.append(abs(u_j[-1] - 0.0))

        return {
            "max_bounds_violation": max(violations_bounds),
            "max_monotone_violation": max(violations_monotone),
            "max_left_limit_error": max(left_limit_errors),
            "max_right_limit_error": max(right_limit_errors),
        }


def _enforce_nonincreasing(u: np.ndarray) -> np.ndarray:
    """
    Post-process a 1D array to be non-increasing (isotonic regression for -u).

    Uses a simple pool-adjacent-violators algorithm.
    Theory guarantees the result should be non-increasing; this corrects
    small numerical violations from discrete convolution.

    # Custom — Context7 found no library equivalent for this specific post-processing
    """
    u = u.copy()
    N = len(u)
    # Pool-adjacent violators (PAV) for non-increasing constraint
    # We want u[0] >= u[1] >= ... >= u[N-1]
    i = 0
    while i < N - 1:
        if u[i] < u[i + 1]:
            # Violation: pool until the constraint is satisfied
            j = i + 1
            pool_sum = u[i] + u[j]
            pool_count = 2
            while j < N - 1 and pool_sum / pool_count < u[j + 1]:
                j += 1
                pool_sum += u[j]
                pool_count += 1
            pool_mean = pool_sum / pool_count
            u[i : j + 1] = pool_mean
            i = max(0, i - 1)  # Back up to check previous
        else:
            i += 1
    return u
