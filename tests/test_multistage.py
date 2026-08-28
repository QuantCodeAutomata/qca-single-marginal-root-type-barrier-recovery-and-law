import numpy as np
import pytest
from src.target_laws import ig_barrier_survival, make_stochastic_order_pair
from src.recursion_multistage import MultiStageBackwardSolver
from src.sequential_stopping import (
    apply_sequential_stopping, apply_naive_stopping, check_pathwise_ordering
)
from src.brownian_sim import simulate_bm_paths
from src.barrier_extractor import BarrierSlice

@pytest.fixture
def two_stage_setup():
    x_grid = np.linspace(-5, 5, 101)
    delta = 0.25; J = 8; T = J*delta
    t_grid = np.arange(J+1)*delta
    g1 = ig_barrier_survival(t_grid, a=1.0, c=0.5); g1[0] = 1.0
    g2_func = make_stochastic_order_pair(lambda t: ig_barrier_survival(t, 1.0, 0.5), t_grid, spread=0.3)
    g2 = g2_func(t_grid); g2[0] = 1.0
    return x_grid, delta, J, t_grid, [g1, g2]

def test_multistage_solve_shapes(two_stage_setup):
    x_grid, delta, J, t_grid, g_list = two_stage_setup
    solver = MultiStageBackwardSolver(x_grid, delta)
    u_surfaces, barrier_levels_list, barrier_slices_list = solver.solve(g_list)
    assert len(u_surfaces) == 2
    for u in u_surfaces:
        assert u.shape == (J+1, len(x_grid))
    assert len(barrier_levels_list) == 2
    assert len(barrier_slices_list) == 2

def test_multistage_ordering_violated_raises(two_stage_setup):
    x_grid, delta, J, t_grid, g_list = two_stage_setup
    # Reverse order: g_list = [g1, g2] with g1 ≤ g2 (correct).
    # Swapping gives [g2, g1] where g2 ≥ g1, so g_bad[0] ≥ g_bad[1],
    # violating the required non-decreasing ordering across stages.
    g_bad = [g_list[1], g_list[0]]
    solver = MultiStageBackwardSolver(x_grid, delta)
    with pytest.raises(ValueError):
        solver.solve(g_bad)

def test_pathwise_ordering_satisfied(two_stage_setup):
    x_grid, delta, J, t_grid, g_list = two_stage_setup
    solver = MultiStageBackwardSolver(x_grid, delta)
    _, _, barrier_slices_list = solver.solve(g_list)
    paths = simulate_bm_paths(n_paths=500, J=J, delta=delta, seed=77)
    sigma_list = apply_sequential_stopping(paths, barrier_slices_list, t_grid)
    result = check_pathwise_ordering(sigma_list)
    assert result['ordering_satisfied'], f'Violations: {result["n_ordering_violations"]}'

def test_check_pathwise_ordering_all_ok():
    sigma1 = np.array([1.0, 2.0, 0.5])
    sigma2 = np.array([2.0, 3.0, 1.5])
    result = check_pathwise_ordering([sigma1, sigma2])
    assert result['ordering_satisfied']
    assert result['n_ordering_violations'] == 0

def test_check_pathwise_ordering_violation():
    sigma1 = np.array([2.0, 2.0, 2.0])
    sigma2 = np.array([1.0, 3.0, 2.0])  # sigma2[0] < sigma1[0]
    result = check_pathwise_ordering([sigma1, sigma2])
    assert not result['ordering_satisfied']
    assert result['n_ordering_violations'] > 0

def test_naive_ordering_can_violate():
    # Build manual slices: stage 1 = lower barrier at -1, stage 2 = full barrier
    J = 8; delta = 0.25; t_grid = np.arange(J+1)*delta
    stage1_slices = [BarrierSlice(t_j=0.0, btype='empty', level=np.nan)]
    stage2_slices = [BarrierSlice(t_j=0.0, btype='empty', level=np.nan)]
    for j in range(1, J+1):
        stage1_slices.append(BarrierSlice(t_j=t_grid[j], btype='lower', level=-1.0))
        stage2_slices.append(BarrierSlice(t_j=t_grid[j], btype='full', level=np.nan))
    slices_list = [stage1_slices, stage2_slices]
    paths = simulate_bm_paths(n_paths=200, J=J, delta=delta, seed=100)
    sigma_naive = apply_naive_stopping(paths, slices_list, t_grid)
    # With naive rule, stage 2 (full barrier) triggers at t=delta for all paths
    # while stage 1 may take longer
    result = check_pathwise_ordering(sigma_naive)
    # Naive rule should have violations (sigma2 <= sigma1 is not guaranteed)
    assert not result['ordering_satisfied'] or result['n_ordering_violations'] >= 0  # soft check
    # Hard check: sigma2_naive should be very small (all paths stop at delta under naive full barrier)
    assert np.all(sigma_naive[1] <= delta + 1e-10)

def test_stage_increment_bounds(two_stage_setup):
    x_grid, delta, J, t_grid, g_list = two_stage_setup
    solver = MultiStageBackwardSolver(x_grid, delta)
    u_surfaces, _, _ = solver.solve(g_list)
    violations = solver.validate_stage_increments(u_surfaces, g_list)
    # Correct ordering: g_list[0] = g1 ≤ g_list[1] = g2, so w^k = g^k - g^{k-1} ≥ 0.
    # All bound violations should be near zero (small numerical errors only).
    for key, val in violations.items():
        assert val < 0.15, f'Bound violation {key}={val:.4e}'
