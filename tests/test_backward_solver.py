import numpy as np
import pytest
from src.backward_solver import BackwardSolver, _enforce_nonincreasing
from src.target_laws import ig_barrier_survival

@pytest.fixture
def small_solver():
    x_grid = np.linspace(-4, 4, 81)
    return BackwardSolver(x_grid, delta=0.25, eps_bar=1e-4)

def test_solver_init_too_few_points():
    with pytest.raises(ValueError):
        BackwardSolver(np.linspace(-1,1,5), delta=0.1)

def test_solver_init_bad_delta():
    with pytest.raises(ValueError):
        BackwardSolver(np.linspace(-4,4,81), delta=0.0)
    with pytest.raises(ValueError):
        BackwardSolver(np.linspace(-4,4,81), delta=-0.1)

def test_gaussian_expectation_constant(small_solver):
    # E[c] = c for any constant function
    c = 0.42
    u_const = np.full(small_solver.N_x, c)
    result = small_solver._gaussian_expectation(u_const, left_val=c, right_val=c)
    assert result.shape == u_const.shape
    assert np.allclose(result, c, atol=1e-6)

def test_gaussian_expectation_shape(small_solver):
    u = np.random.default_rng(0).standard_normal(small_solver.N_x)
    result = small_solver._gaussian_expectation(u, left_val=0.0, right_val=0.0)
    assert result.shape == (small_solver.N_x,)

def test_solve_returns_correct_shapes(small_solver):
    J = 8; delta = 0.25
    t_grid = np.arange(J+1)*delta
    g1 = ig_barrier_survival(t_grid, a=1.0, c=0.5); g1[0]=1.0
    u_surf, barriers = small_solver.solve(g1)
    assert u_surf.shape == (J+1, small_solver.N_x)
    assert barriers.shape == (J+1,)

def test_u_surface_bounds(small_solver):
    J = 8; delta = 0.25
    t_grid = np.arange(J+1)*delta
    g1 = ig_barrier_survival(t_grid, a=1.0, c=0.5); g1[0]=1.0
    u_surf, _ = small_solver.solve(g1)
    for j in range(1, J+1):
        assert u_surf[j].min() >= -1e-6, f'u[{j}] has negative values: {u_surf[j].min():.4e}'
        assert u_surf[j].max() <= g1[j]+1e-6, f'u[{j}] exceeds g1: {u_surf[j].max():.4e} > {g1[j]:.4e}'

def test_u_surface_initial_condition(small_solver):
    J = 4
    g1 = np.ones(J+1)*0.8; g1[0]=1.0
    u_surf, _ = small_solver.solve(g1)
    # u[0, x<0] = 1.0, u[0, x>=0] = 0.0
    x_grid = small_solver.x_grid
    assert np.allclose(u_surf[0, x_grid < 0], 1.0)
    assert np.allclose(u_surf[0, x_grid >= 0], 0.0)

def test_barriers_finite_proportion():
    x_grid = np.linspace(-5, 5, 201)
    solver = BackwardSolver(x_grid, delta=0.125)
    J = 16
    t_grid = np.arange(J+1)*0.125
    g1 = ig_barrier_survival(t_grid, a=1.0, c=0.5); g1[0]=1.0
    _, barriers = solver.solve(g1)
    finite_count = np.sum(np.isfinite(barriers[1:]) & (barriers[1:] > x_grid[0]) & (barriers[1:] < x_grid[-1]))
    fraction_finite = finite_count / J
    assert fraction_finite >= 0.5, f'Only {fraction_finite:.1%} of barriers are in-grid finite'

def test_internal_consistency():
    x_grid = np.linspace(-5, 5, 201)
    solver = BackwardSolver(x_grid, delta=0.125)
    J = 16
    t_grid = np.arange(J+1)*0.125
    g1 = ig_barrier_survival(t_grid, a=1.0, c=0.5); g1[0]=1.0
    u_surf, _ = solver.solve(g1)
    result = solver.validate_internal_consistency(u_surf, g1)
    assert result['max_bounds_violation'] < 0.05
    assert result['max_monotone_violation'] < 0.05

def test_enforce_nonincreasing():
    # Basic test
    arr = np.array([3.0, 1.0, 2.0, 0.5])
    result = _enforce_nonincreasing(arr)
    assert len(result) == len(arr)
    assert np.all(np.diff(result) <= 1e-10), f'Not non-increasing: {result}'

def test_enforce_nonincreasing_edge_cases():
    # Single element
    single = _enforce_nonincreasing(np.array([5.0]))
    assert len(single) == 1
    # Already sorted
    sorted_arr = np.array([4.0, 3.0, 2.0, 1.0])
    result = _enforce_nonincreasing(sorted_arr)
    assert np.allclose(result, sorted_arr)
    # All equal
    equal_arr = np.full(5, 2.0)
    result = _enforce_nonincreasing(equal_arr)
    assert np.allclose(result, equal_arr)
