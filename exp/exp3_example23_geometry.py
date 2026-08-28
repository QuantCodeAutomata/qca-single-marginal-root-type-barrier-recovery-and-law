import os
import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.target_laws import example23_g1, example23_g2_numerical
from src.brownian_sim import simulate_bm_paths
from src.validation import compute_empirical_survival


def main():
    os.makedirs('results', exist_ok=True)
    T = 5.0; delta = 1.0/64; J = int(T/delta); n_paths = 20000; seed = 42
    t_grid = np.arange(J+1)*delta
    g1_vals = example23_g1(t_grid); g1_vals[0] = 1.0
    print('Computing g2 numerically...')
    g2_vals = example23_g2_numerical(t_grid, dt_quad=0.02); g2_vals[0] = 1.0
    paths = simulate_bm_paths(n_paths, J, delta, seed=seed)
    T_sent = T*2.0
    # Correct sequential rule
    # Stage 1
    sigma1 = np.full(n_paths, T_sent)
    for j in range(1, J+1):
        not_stopped = sigma1 >= T_sent
        sigma1[not_stopped & (paths[:,j] <= -1.0)] = t_grid[j]
    # Stage 2 (correct)
    sigma2_correct = np.full(n_paths, T_sent)
    for i in range(n_paths):
        s1 = sigma1[i]
        if s1 >= T_sent: continue  # stage 1 never fired
        if s1 <= 1.0:
            sigma2_correct[i] = s1  # immediate second stop (full barrier active at s1)
        else:
            # lower barrier at -2 for t>1, starting from s1
            for j in range(1, J+1):
                if t_grid[j] >= s1 and paths[i,j] <= -2.0:
                    sigma2_correct[i] = t_grid[j]; break
    # NAIVE rule
    sigma2_naive = np.full(n_paths, T_sent)
    for j in range(1, J+1):
        not_stopped = sigma2_naive >= T_sent
        t_j = t_grid[j]
        if t_j <= 1.0:
            sigma2_naive[not_stopped] = t_j  # full barrier regardless of stage 1
        elif paths.shape[0] > 0:
            sigma2_naive[not_stopped & (paths[:,j] <= -2.0)] = t_j
    # Compare ordering
    violations_correct = int(np.sum(sigma2_correct < sigma1 - 1e-10))
    violations_naive = int(np.sum(sigma2_naive < sigma1 - 1e-10))
    print(f'Correct rule sigma2<sigma1 violations: {violations_correct} (expected 0)')
    print(f'Naive rule sigma2<sigma1 violations: {violations_naive}')
    g1_hat, _, _ = compute_empirical_survival(sigma1, t_grid)
    g2_hat_correct, _, _ = compute_empirical_survival(sigma2_correct, t_grid)
    g2_hat_naive, _, _ = compute_empirical_survival(sigma2_naive, t_grid)
    # Plot 1: geometry
    fig, ax = plt.subplots(figsize=(10,6))
    ax.axhline(y=-1.0, color='blue', linewidth=2, label='Stage 1 barrier (x=-1)')
    ax.axhspan(-6, -1.0, xmin=0, xmax=1.0/T, alpha=0.15, color='red', label='R2 full slab [0,1]')
    ax.plot([1.0, T], [-2.0, -2.0], 'r-', linewidth=2, label='Stage 2 lower barrier (x=-2, t>1)')
    ax.axvline(x=1.0, color='gray', linestyle=':', linewidth=1)
    rng_vis = np.random.default_rng(99)
    idx_sample = rng_vis.choice(n_paths, size=min(10, n_paths), replace=False)
    for i, idx in enumerate(idx_sample):
        s1 = sigma1[idx]; color = 'green' if s1 <= T else 'orange'
        ax.plot(t_grid, paths[idx, :], color=color, alpha=0.5, linewidth=0.8)
    ax.set_xlim([0, T]); ax.set_ylim([-5, 3])
    ax.set_xlabel('t'); ax.set_ylabel('X_t'); ax.legend(fontsize=8); ax.set_title('Example 2.3 Barrier Geometry')
    plt.tight_layout(); plt.savefig('results/exp3_geometry.png', dpi=120); plt.close()
    # Plot 2: survival comparison
    fig, ax = plt.subplots(figsize=(10,6))
    ax.plot(t_grid, g1_vals, 'b--', label='g1 target')
    ax.plot(t_grid, g2_vals, 'r--', label='g2 target')
    ax.plot(t_grid, g1_hat, 'b-', label='g1 empirical (correct)')
    ax.plot(t_grid, g2_hat_correct, 'r-', label='g2 empirical (correct rule)')
    ax.plot(t_grid, g2_hat_naive, 'k:', label='g2 empirical (NAIVE rule)')
    ax.set_xlabel('t'); ax.set_ylabel('P(sigma > t)'); ax.legend(); ax.set_title('Example 2.3: Survival curves')
    plt.tight_layout(); plt.savefig('results/exp3_survival_comparison.png', dpi=120); plt.close()
    summary = pd.DataFrame([{'rule': 'correct', 'sigma2<sigma1_violations': violations_correct, 'fraction': violations_correct/n_paths}, {'rule': 'naive', 'sigma2<sigma1_violations': violations_naive, 'fraction': violations_naive/n_paths}])
    summary.to_csv('results/exp3_summary.csv', index=False)
    print(summary.to_string())
    print('Exp3 complete. Results saved.')


if __name__ == '__main__': main()
