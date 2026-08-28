import numpy as np
import pytest
from scipy.stats import norm
from src.target_laws import (
    ig_barrier_survival, ig_barrier_density, ig_barrier_true_barrier,
    example23_g1, example23_g2_numerical, lognormal_survival
)

def test_ig_survival_boundary_conditions():
    # Near t=0: should be ~1
    val_near_zero = ig_barrier_survival(np.array([1e-14]), a=1.0, c=0.5)[0]
    assert abs(val_near_zero - 1.0) < 0.01
    # Large t: should be ~0
    val_large = ig_barrier_survival(np.array([200.0]), a=1.0, c=0.5)[0]
    assert val_large < 0.01

def test_ig_survival_is_nonincreasing():
    t = np.linspace(0.01, 10.0, 100)
    g = ig_barrier_survival(t, a=1.0, c=0.5)
    diffs = np.diff(g)
    assert np.all(diffs <= 1e-10), f'Not non-increasing, max increase: {diffs.max():.4e}'

def test_ig_survival_range():
    t = np.linspace(0.0, 20.0, 200)
    g = ig_barrier_survival(t, a=1.0, c=0.5)
    assert np.all(g >= 0.0) and np.all(g <= 1.0)

def test_ig_survival_mean():
    # E[tau] = a/c holds for the inverse-Gaussian density (not the survival function,
    # which represents a different stopping time).  Verify via int t*f(t) dt.
    t = np.linspace(1e-4, 50.0, 5000)
    f = ig_barrier_density(t, a=1.0, c=0.5)
    mean_est = np.trapz(t * f, t)
    assert abs(mean_est - 1.0/0.5) < 0.1  # a/c = 2.0

def test_ig_survival_invalid_params():
    with pytest.raises(ValueError):
        ig_barrier_survival(np.array([1.0]), a=0.0, c=0.5)
    with pytest.raises(ValueError):
        ig_barrier_survival(np.array([1.0]), a=1.0, c=-0.1)

def test_ig_density_integrates_to_one():
    t = np.linspace(1e-4, 30.0, 3000)
    f = ig_barrier_density(t, a=1.0, c=0.5)
    integral = np.trapz(f, t)
    assert abs(integral - 1.0) < 0.05

def test_example23_g1_is_valid_survival():
    t = np.linspace(0.01, 10.0, 200)
    g = example23_g1(t)
    assert np.all(g >= 0.0) and np.all(g <= 1.0)
    assert np.all(np.diff(g) <= 1e-8)

def test_example23_g1_specific_value():
    # g1(1) = 2*Phi(1) - 1 = 2*0.8413 - 1 = 0.6827
    g1_at_1 = example23_g1(np.array([1.0]))[0]
    expected = 2.0*norm.cdf(1.0) - 1.0
    assert abs(g1_at_1 - expected) < 1e-6

def test_example23_g2_equals_g1_for_t_leq_1():
    t = np.array([0.1, 0.5, 0.9, 1.0])
    g1 = example23_g1(t)
    g2 = example23_g2_numerical(t, dt_quad=0.005)
    assert np.allclose(g1, g2, atol=1e-4)

def test_example23_g2_geq_g1_for_t_gt_1():
    t = np.array([1.5, 2.0, 3.0])
    g1 = example23_g1(t)
    g2 = example23_g2_numerical(t, dt_quad=0.005)
    assert np.all(g2 >= g1 - 1e-4), f'g2 < g1 at some t>1: min diff={np.min(g2-g1):.4e}'

def test_lognormal_survival_properties():
    t = np.linspace(0.01, 20.0, 100)
    g = lognormal_survival(t, mu=0.5, sigma=0.5)
    assert np.all(g >= 0.0) and np.all(g <= 1.0)
    assert np.all(np.diff(g) <= 1e-8)
