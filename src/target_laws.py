"""
Target laws module: survival functions for Root-type barrier benchmark problems.

Provides analytical and numerical survival functions used as target distributions
for the dyadic backward recursion. All survival functions g(t) = P(τ > t) satisfy:
  - g(0) = 1, g(∞) = 0, g non-increasing
  - g is the distribution of a first-passage time of Brownian motion

# Custom — Context7 found no library equivalent for Root-type barrier targets
"""

import numpy as np
from scipy.stats import norm
from scipy.integrate import quad
from typing import Callable, Optional


def ig_barrier_survival(t: np.ndarray, a: float, c: float) -> np.ndarray:
    """
    Survival function for first passage of BM to affine lower barrier b*(t) = ct - a.

    For B_t standard Brownian motion starting at 0, τ = inf{t ≥ 0: B_t ≤ ct - a}
    is equivalent to the first passage of Z_t = ct - B_t (BM with drift c) to level a > 0.

    Formula: P(τ > t) = Φ((a - ct)/√t) - exp(-2ac) · Φ(-(a + ct)/√t)

    Parameters
    ----------
    t : array-like, non-negative times
    a : positive offset (barrier at t=0 is -a)
    c : positive drift of the affine barrier

    Returns
    -------
    np.ndarray of survival probabilities in [0, 1]
    """
    t = np.asarray(t, dtype=float)
    if a <= 0 or c <= 0:
        raise ValueError(f"Parameters must satisfy a > 0 and c > 0, got a={a}, c={c}")
    result = np.where(
        t > 1e-15,
        norm.cdf((a - c * t) / np.sqrt(t)) - np.exp(-2.0 * a * c) * norm.cdf(-(a + c * t) / np.sqrt(t)),
        1.0,
    )
    return np.clip(result, 0.0, 1.0)


def ig_barrier_density(t: np.ndarray, a: float, c: float) -> np.ndarray:
    """
    Density of first-passage time to affine lower barrier b*(t) = ct - a.

    f(t) = a / sqrt(2π t³) · exp(-(a - ct)² / (2t))

    Parameters
    ----------
    t : array-like, positive times
    a, c : positive parameters (same as ig_barrier_survival)
    """
    t = np.asarray(t, dtype=float)
    return np.where(
        t > 1e-15,
        (a / np.sqrt(2.0 * np.pi * t ** 3)) * np.exp(-((a - c * t) ** 2) / (2.0 * t)),
        0.0,
    )


def ig_barrier_true_barrier(t: np.ndarray, a: float, c: float) -> np.ndarray:
    """
    True affine lower barrier: b*(t) = ct - a.

    Parameters
    ----------
    t : array-like of non-negative times
    a, c : positive parameters
    """
    t = np.asarray(t, dtype=float)
    return c * t - a


def example23_g1(t: np.ndarray) -> np.ndarray:
    """
    Survival function from Example 2.3: g¹(t) = 2Φ(1/√t) - 1.

    This is the survival function of the first-passage time of |B_t| to level 1,
    i.e., τ₁ = inf{t: B_t ≤ -1} when B starts at 0 (one-sided, lower boundary -1).

    Note: more precisely, 2Φ(1/√t)-1 = P(τ_{-1} > t) where τ_{-1} = inf{t: B_t = -1}
    and by reflection: P(B_s > -1 for all s ≤ t) = 2Φ(1/√t) - 1.

    Parameters
    ----------
    t : array-like of positive times
    """
    t = np.asarray(t, dtype=float)
    return np.where(t > 1e-15, 2.0 * norm.cdf(1.0 / np.sqrt(t)) - 1.0, 1.0)


def example23_g1_density(t: np.ndarray) -> np.ndarray:
    """
    Density of σ₁ in Example 2.3: f¹(t) = -dg¹/dt.

    d/dt [2Φ(1/√t) - 1] = 2 φ(1/√t) · (-1/2) t^{-3/2} = -φ(1/√t) / t^{3/2}

    So f¹(t) = φ(1/√t) / t^{3/2}
    """
    t = np.asarray(t, dtype=float)
    return np.where(t > 1e-15, norm.pdf(1.0 / np.sqrt(t)) / (t ** 1.5), 0.0)


def example23_g2_numerical(
    t: np.ndarray, dt_quad: float = 0.001, t_min_conv: float = 1.0
) -> np.ndarray:
    """
    Survival function g²(t) for Example 2.3 via numerical integration.

    g²(t) = g¹(t)                                           for 0 < t ≤ 1
    g²(t) = g¹(t) + ∫₁ᵗ g¹(t-s) d(1-g¹)(s)               for t > 1

    The integral ∫₁ᵗ g¹(t-s) f¹(s) ds represents paths where σ₁ = s ∈ (1,t]
    and the BM from position -1 (at time s) hasn't hit -2 by time t.

    Parameters
    ----------
    t : array-like of positive times
    dt_quad : quadrature step size for the integral
    t_min_conv : lower limit of the convolution integral (= 1.0 per Example 2.3)
    """
    t = np.asarray(t, dtype=float)
    g2 = np.empty_like(t)

    for i, ti in enumerate(t):
        if ti <= t_min_conv:
            g2[i] = example23_g1(np.array([ti]))[0]
        else:
            # Numerical integration: ∫₁^ti g¹(ti - s) f¹(s) ds
            s_vals = np.arange(t_min_conv + dt_quad / 2, ti, dt_quad)
            if len(s_vals) == 0:
                integral = 0.0
            else:
                integrand = example23_g1(ti - s_vals) * example23_g1_density(s_vals)
                integral = np.trapz(integrand, s_vals)
            g2[i] = example23_g1(np.array([ti]))[0] + integral

    return np.clip(g2, 0.0, 1.0)


def exponential_survival(t: np.ndarray, lam: float) -> np.ndarray:
    """
    Exponential survival: g(t) = exp(-λt).

    Useful as a simple target for testing the solver.
    Note: exponential law does not correspond to a true Brownian first-passage,
    but serves as a test distribution for the optimizer.

    Parameters
    ----------
    t : non-negative times
    lam : rate parameter λ > 0
    """
    t = np.asarray(t, dtype=float)
    return np.exp(-lam * t)


def lognormal_survival(t: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    """
    Log-normal survival: 1 - Φ((log t - μ) / σ).

    Useful as a target law concentrated on ℝ₊.

    Parameters
    ----------
    t : positive times
    mu, sigma : log-normal parameters (mean and std of log)
    """
    t = np.asarray(t, dtype=float)
    return np.where(t > 1e-15, 1.0 - norm.cdf((np.log(t) - mu) / sigma), 1.0)


def make_stochastic_order_pair(
    g1_func: Callable[[np.ndarray], np.ndarray],
    t_grid: np.ndarray,
    spread: float = 0.3,
) -> Callable[[np.ndarray], np.ndarray]:
    """
    Construct g²(t) ≥ g¹(t) for all t (stochastic ordering μ₁ ≤_st μ₂).

    σ₁ ≤ σ₂ a.s. ⟹ P(σ₁>t) ≤ P(σ₂>t), so stage-2 survival sits *above*
    stage-1 survival.  Creates g² by inflating g¹ toward 1:

        g²(t) = 1 − (1 − g¹(t)) · (1 − spread · (1 − exp(−t)))

    which satisfies g²(t) ≥ g¹(t) with equality at t = 0.

    Parameters
    ----------
    g1_func : callable g¹(t)
    t_grid : reference time grid (unused, kept for API compatibility)
    spread : controls how much g² is lifted above g¹ (must be in (0,1))

    Returns
    -------
    Callable g²(t) with g²(t) ≥ g¹(t) for all t ≥ 0
    """
    if not 0 < spread < 1:
        raise ValueError(f"spread must be in (0,1), got {spread}")

    def g2_func(t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        g1 = g1_func(t)
        # Deflate the complementary CDF (1-g1) so that g2 > g1
        deflation = 1.0 - spread * (1.0 - np.exp(-t))
        return np.clip(1.0 - (1.0 - g1) * deflation, 0.0, 1.0)

    return g2_func
