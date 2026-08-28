import numpy as np
import pytest
from src.validation import (
    compute_empirical_survival, compute_survival_error,
    compute_barrier_error, compute_value_identity_error
)

def test_empirical_survival_all_never_stopped():
    n = 100; T_sent = 100.0
    stopping_times = np.full(n, T_sent)
    t_grid = np.linspace(0, 5, 20)
    g_hat, _, _ = compute_empirical_survival(stopping_times, t_grid)
    assert np.all(g_hat >= 0.99)

def test_empirical_survival_all_at_zero():
    n = 100
    stopping_times = np.zeros(n)
    t_grid = np.linspace(0, 5, 20)
    g_hat, _, _ = compute_empirical_survival(stopping_times, t_grid)
    # All stopped at 0, so P(sigma > t) = 0 for all t > 0
    assert np.all(g_hat[1:] <= 0.01)

def test_empirical_survival_in_range():
    stopping_times = np.random.default_rng(1).uniform(0, 5, 200)
    t_grid = np.linspace(0, 5, 30)
    g_hat, ci_lo, ci_hi = compute_empirical_survival(stopping_times, t_grid)
    assert np.all(g_hat >= 0.0) and np.all(g_hat <= 1.0)
    assert np.all(ci_lo >= 0.0) and np.all(ci_hi <= 1.0)

def test_survival_error_perfect_match():
    t_grid = np.linspace(0, 5, 30)
    g = np.exp(-0.5 * t_grid)
    err = compute_survival_error(g, g, t_grid)
    assert err['sup_error'] < 1e-10
    assert err['l1_error'] < 1e-10

def test_barrier_error_exact():
    t_grid = np.linspace(0, 5, 30)
    b = -0.5 - 0.1*t_grid
    err = compute_barrier_error(b, b, t_grid)
    assert err['sup_error'] < 1e-10

def test_barrier_error_with_nans():
    t_grid = np.linspace(0, 5, 10)
    b_rec = np.array([np.nan, -1.0, -1.1, np.nan, -1.3, -1.4, np.nan, -1.6, -1.7, -1.8])
    b_true = np.array([np.nan, -1.0, -1.1, np.nan, -1.3, -1.4, np.nan, -1.6, -1.7, -1.8])
    err = compute_barrier_error(b_rec, b_true, t_grid)
    assert err['sup_error'] < 1e-10
    assert err['n_valid'] > 0

def test_value_identity_error_shape():
    J, N_x = 10, 20
    u_surf = np.random.default_rng(0).random((J+1, N_x)) * 0.5
    # Make non-increasing in x
    for j in range(J+1):
        u_surf[j] = np.sort(u_surf[j])[::-1]
    v_hat = u_surf + 0.01*np.random.default_rng(1).random((J+1, N_x))
    v_hat = np.clip(v_hat, 0, 1)
    g_vals = np.linspace(1, 0, J+1)
    err = compute_value_identity_error(u_surf, v_hat, g_vals)
    assert isinstance(err['sup_error'], float)
    assert isinstance(err['l1_error'], float)
    assert err['sup_error'] >= 0.0
