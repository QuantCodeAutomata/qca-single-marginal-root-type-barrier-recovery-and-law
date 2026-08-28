import numpy as np
import pytest
from src.brownian_sim import simulate_bm_paths

def test_simulate_shapes():
    paths = simulate_bm_paths(n_paths=50, J=20, delta=0.1)
    assert paths.shape == (50, 21)

def test_simulate_starts_at_zero():
    paths = simulate_bm_paths(n_paths=100, J=10, delta=0.05)
    assert np.allclose(paths[:, 0], 0.0)

def test_simulate_reproducible():
    p1 = simulate_bm_paths(n_paths=10, J=5, delta=0.1, seed=42)
    p2 = simulate_bm_paths(n_paths=10, J=5, delta=0.1, seed=42)
    assert np.allclose(p1, p2)

def test_simulate_different_seeds():
    p1 = simulate_bm_paths(n_paths=10, J=5, delta=0.1, seed=1)
    p2 = simulate_bm_paths(n_paths=10, J=5, delta=0.1, seed=2)
    assert not np.allclose(p1, p2)

def test_simulate_variance():
    # Var[B_t] = t; check at several time points
    n_paths = 50000; J = 10; delta = 0.1
    paths = simulate_bm_paths(n_paths=n_paths, J=J, delta=delta, seed=0)
    for j in [2, 5, 10]:
        empirical_var = np.var(paths[:, j])
        theoretical_var = j * delta
        assert abs(empirical_var - theoretical_var) < 0.05, \
            f'Variance mismatch at j={j}: got {empirical_var:.3f}, expected {theoretical_var:.3f}'

def test_simulate_with_x0():
    x0 = 2.5
    paths = simulate_bm_paths(n_paths=20, J=5, delta=0.1, x0=x0)
    assert np.allclose(paths[:, 0], x0)
