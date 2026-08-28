import os, warnings
import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.target_generation import generate_multistage_targets, design_nonordered_barriers, interpolate_survival_to_grid
from src.recursion_multistage import MultiStageBackwardSolver
from src.barrier_geometry import check_barrier_ordering, barrier_to_array
from src.brownian_sim import simulate_bm_paths
from src.sequential_stopping import apply_sequential_stopping, apply_naive_stopping, check_pathwise_ordering
from src.validation import compute_empirical_survival, compute_survival_error, stagewise_survival_errors
from src.diagnostics import check_stochastic_ordering


def main():
    os.makedirs('results', exist_ok=True)
    T, m = 6.0, 4
    delta = 2.0**(-m)
    J = int(T/delta)
    t_grid = np.arange(J+1)*delta
    x_grid = np.linspace(-8, 8, 321)
    n_stages = 2
    barrier_funcs, full_barrier_times = design_nonordered_barriers(n_stages=n_stages)
    print('Generating target laws via fine forward simulation...')
    g_list_fine, t_fine = generate_multistage_targets(barrier_funcs, T, n_steps_fine=2400, n_paths=50000, seed=10, full_barrier_times=full_barrier_times)
    g_list_coarse = [interpolate_survival_to_grid(g_k, t_fine, t_grid) for g_k in g_list_fine]
    ord_check_target = check_stochastic_ordering(g_list_coarse)
    print(f'Target stochastic order check: {ord_check_target}')
    print('Solving multi-stage backward recursion...')
    solver = MultiStageBackwardSolver(x_grid, delta)
    u_surfaces, barrier_levels_list, barrier_slices_list = solver.solve(g_list_coarse)
    incr_check = solver.validate_stage_increments(u_surfaces, g_list_coarse)
    print(f'Stage increment validation: {incr_check}')
    ord_geom = check_barrier_ordering(barrier_slices_list, t_grid)
    print(f'Barrier geometry ordering: {ord_geom}')
    print('Running forward simulation...')
    paths = simulate_bm_paths(30000, J, delta, seed=777)
    sigma_list = apply_sequential_stopping(paths, barrier_slices_list, t_grid)
    sigma_naive = apply_naive_stopping(paths, barrier_slices_list, t_grid)
    ord_correct = check_pathwise_ordering(sigma_list)
    ord_naive = check_pathwise_ordering(sigma_naive)
    print(f'Correct rule ordering: {ord_correct}')
    print(f'Naive rule ordering: {ord_naive}')
    errors_list = stagewise_survival_errors(sigma_list, g_list_coarse, t_grid)
    records = []
    for e in errors_list:
        records.append({'stage': e['stage'], 'surv_sup': e['sup_error'], 'surv_l1': e['l1_error']})
    df_err = pd.DataFrame(records)
    df_err.to_csv('results/exp2_stagewise_errors.csv', index=False)
    print(df_err.to_string())
    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    colors = ['blue', 'red']
    for k in range(n_stages):
        bl = barrier_levels_list[k]
        mask = np.isfinite(bl)
        if np.any(mask):
            ax1.plot(t_grid[mask], bl[mask], color=colors[k], label=f'Stage {k+1} barrier')
    ax1.set_xlabel('t'); ax1.set_ylabel('Barrier level'); ax1.legend(); ax1.set_title('Multi-stage recovered barriers')
    for k, e in enumerate(errors_list):
        g_hat = e['g_hat']; ci_lo = e['ci_lower']; ci_hi = e['ci_upper']
        ax2.fill_between(t_grid, ci_lo, ci_hi, alpha=0.2, color=colors[k])
        ax2.plot(t_grid, g_hat, color=colors[k], label=f'Stage {k+1} empirical')
        ax2.plot(t_grid, g_list_coarse[k], '--', color=colors[k], alpha=0.7, label=f'Stage {k+1} target')
    ax2.set_xlabel('t'); ax2.set_ylabel('P(sigma_k > t)'); ax2.legend(fontsize=8); ax2.set_title('Stagewise survival curves')
    plt.tight_layout(); plt.savefig('results/exp2_barriers_and_survival.png', dpi=120); plt.close()
    print(f'Non-ordered barrier fraction: {ord_geom["fraction_non_ordered"]:.3f}')
    print(f'Naive rule ordering violations: {ord_naive["n_ordering_violations"]}')
    print('Exp2 complete. Results saved.')


if __name__ == '__main__': main()
