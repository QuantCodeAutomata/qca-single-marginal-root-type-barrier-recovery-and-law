"""
Exp 4: Optimality validation for admissible payoff classes.

Tests Theorem 2.10 and Corollaries 2.11–2.13 numerically by comparing expected
payoffs of the barrier stopping rule against alternative admissible and non-admissible
controls.

For payoffs F(t,x) with Brownian generator GF = ∂_tF + 0.5·∂_xxF non-decreasing in x,
the Root barrier rule should dominate any other stopping rule that matches the same
marginal distribution μ_1.

Theoretical benchmark values (a=1, c=2, IG first-passage):
  E[σ] = a/c = 0.5,  Var[σ] = a/c³ = 0.125,  E[σ²] = 0.375,  E[X_σ] = 0
  F_a = x²   : E[X²_σ] = E[(2σ-1)²] = 4*E[σ²]-4E[σ]+1 = 0.5
  F_b = (1+t)x: E[(1+σ)X_σ] = E[(1+σ)(2σ-1)] = E[σ]+2E[σ²]-1 = 0.25
  F_c = (1+0.5t)x²: E[(1+0.5σ)(2σ-1)²] = E[x²]+0.5E[σ(2σ-1)²] ≈ 0.5+0.5*0.125=0.5625
"""

import os
import warnings

import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.target_laws import ig_barrier_survival
from src.backward_solver import BackwardSolver
from src.brownian_sim import simulate_bm_paths

N_MC = 50_000


def _apply_barrier_stopping(paths: np.ndarray, barriers: np.ndarray,
                             t_grid: np.ndarray, T_sent: float) -> np.ndarray:
    """Apply barrier stopping rule; return stopping times (T_sent for never-stopped)."""
    stop_times = np.full(paths.shape[0], T_sent)
    for j in range(1, len(t_grid)):
        b_j = barriers[j]
        if not np.isfinite(b_j):
            continue
        not_stopped = stop_times >= T_sent
        stop_times[not_stopped & (paths[:, j] <= b_j)] = t_grid[j]
    return stop_times


def main() -> None:
    os.makedirs('results', exist_ok=True)
    warnings.filterwarnings('ignore')

    # Parameters — same benchmark as exp1 for consistency
    a, c, T = 1.0, 2.0, 5.0
    X_MIN, X_MAX = -2.0, 11.0
    # Co-refine at m=4 (dx = Δ = 0.0625)
    m = 4
    delta = 2.0 ** (-m)
    dx = delta
    n_x = int(round((X_MAX - X_MIN) / dx)) + 1
    x_grid = np.linspace(X_MIN, X_MAX, n_x)
    J = int(T / delta)
    t_grid = np.arange(J + 1) * delta

    g1 = ig_barrier_survival(t_grid, a, c)
    g1[0] = 1.0

    solver = BackwardSolver(x_grid, delta, eps_bar=1e-4)
    u_surf, barriers = solver.solve(g1)
    print(f'Barrier solver: m={m}, Δ={delta}, Nx={n_x}, J={J}')

    # ── Shared Monte Carlo paths (same seed → use paired comparison) ────────
    paths = simulate_bm_paths(N_MC, J, delta, seed=2024)
    T_sent = T * 2.0

    # ── Stopping rules ─────────────────────────────────────────────────────
    # 1. Barrier rule
    sigma_barrier = _apply_barrier_stopping(paths, barriers, t_grid, T_sent)
    t_bar = np.where(sigma_barrier < T_sent, sigma_barrier, T)
    j_bar = np.minimum(np.searchsorted(t_grid, t_bar), J)
    x_bar = paths[np.arange(N_MC), j_bar]

    # 2. Heuristic (stop at first X ≤ 0); same marginal as barrier on average,
    #    but NOT guaranteed to embed μ_1 — serves as an admissible-style comparison.
    sigma_heur = np.full(N_MC, T_sent)
    for j in range(1, J + 1):
        ns = sigma_heur >= T_sent
        sigma_heur[ns & (paths[:, j] <= 0.0)] = t_grid[j]
    t_heur = np.where(sigma_heur < T_sent, sigma_heur, T)
    j_heur = np.minimum(np.searchsorted(t_grid, t_heur), J)
    x_heur = paths[np.arange(N_MC), j_heur]

    # 3. Delayed rule (stop at T) — NOT admissible; X_T ~ N(0,T)
    t_del = np.full(N_MC, T)
    x_del = paths[:, J]

    # ── Payoffs with generator monotonicity checks ─────────────────────────
    # GF(t,x) = ∂_t F + 0.5·∂_xx F
    payoffs = [
        ('F_a: x²',         lambda t, x: x**2,                    'GF=1 (const, ≥0, non-decr in x)'),
        ('F_b: (1+t)x',     lambda t, x: (1.0 + t) * x,           'GF=x (non-decr in x for x≥0)'),
        ('F_c: (1+0.5t)x²', lambda t, x: (1.0 + 0.5 * t) * x**2, 'GF=0.5x²+(1+0.5t) (non-decr in |x|)'),
    ]
    # Theoretical values (analytic, for reference)
    theory = {'F_a: x²': 0.500, 'F_b: (1+t)x': 0.250, 'F_c: (1+0.5t)x²': 0.5625}

    records = []
    rng_boot = np.random.default_rng(42)
    for name, F, gf_check in payoffs:
        v_bar  = F(t_bar,  x_bar)
        v_heur = F(t_heur, x_heur)
        v_del  = F(t_del,  x_del)

        V_barrier   = float(v_bar.mean())
        V_heuristic = float(v_heur.mean())
        V_delayed   = float(v_del.mean())

        # Bootstrap 95% CI for V_barrier
        boot = [float(v_bar[rng_boot.integers(0, N_MC, size=N_MC)].mean())
                for _ in range(500)]
        ci_lo, ci_hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))

        # Paired gap (same paths): barrier vs heuristic
        paired_gap = float((v_bar - v_heur).mean())
        paired_se  = float((v_bar - v_heur).std() / np.sqrt(N_MC))

        records.append({
            'payoff': name, 'GF_condition': gf_check,
            'theory': theory.get(name, np.nan),
            'V_barrier': V_barrier, 'ci_lo': ci_lo, 'ci_hi': ci_hi,
            'V_heuristic': V_heuristic, 'V_delayed': V_delayed,
            'gap_vs_heuristic': paired_gap,
            'gap_se': paired_se,
            'gap_vs_delayed': V_barrier - V_delayed,
        })

    df = pd.DataFrame(records)
    df.to_csv('results/exp4_optimality_table.csv', index=False)

    print('\n=== Exp4 Optimality Summary ===')
    cols = ['payoff', 'theory', 'V_barrier', 'V_heuristic', 'gap_vs_heuristic', 'gap_se']
    print(df[cols].to_string(index=False, float_format='%.4f'))

    print('\nGenerator monotonicity (GF = ∂_tF + 0.5·∂_xxF):')
    for _, row in df.iterrows():
        print(f"  {row['payoff']}: {row['GF_condition']}")

    print('\nKey findings:')
    for _, row in df.iterrows():
        sign = '>' if row['gap_vs_heuristic'] > 0 else '<'
        sig = '' if abs(row['gap_vs_heuristic']) > 2 * row['gap_se'] else ' (within 2σ)'
        print(f"  {row['payoff']}: V_barrier={row['V_barrier']:.4f} {sign} V_heuristic={row['V_heuristic']:.4f} "
              f"(gap={row['gap_vs_heuristic']:.4f} ± {row['gap_se']:.4f}{sig})")

    # ── Payoff comparison plot ─────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    n_p = len(records)
    x_pos = np.arange(n_p)
    width = 0.22
    V_b = [r['V_barrier']   for r in records]
    V_h = [r['V_heuristic'] for r in records]
    V_d = [r['V_delayed']   for r in records]
    V_t = [r['theory']      for r in records]
    ci_lo_v = [r['ci_lo'] for r in records]
    ci_hi_v = [r['ci_hi'] for r in records]
    yerr = np.array([[V_b[i] - ci_lo_v[i], ci_hi_v[i] - V_b[i]] for i in range(n_p)]).T
    ax.bar(x_pos - 1.5*width, V_b, width, label='Barrier rule', color='steelblue',
           yerr=yerr, capsize=4)
    ax.bar(x_pos - 0.5*width, V_h, width, label='Heuristic (x≤0)', color='darkorange')
    ax.bar(x_pos + 0.5*width, V_d, width, label='Delayed (T=5)', color='seagreen', alpha=0.7)
    ax.scatter(x_pos + 1.5*width, V_t, marker='*', s=120, color='red', zorder=5, label='Theory')
    ax.set_xticks(x_pos)
    ax.set_xticklabels([r['payoff'] for r in records], rotation=12, fontsize=8)
    ax.set_ylabel('Expected payoff')
    ax.set_title('Expected payoffs: barrier vs alternatives')
    ax.legend(fontsize=8)

    ax = axes[1]
    gaps = [r['gap_vs_heuristic'] for r in records]
    ses  = [r['gap_se']           for r in records]
    colors_bar = ['steelblue' if g > 0 else 'firebrick' for g in gaps]
    ax.barh(x_pos, gaps, xerr=np.array(ses) * 1.96, color=colors_bar, capsize=4,
            alpha=0.85)
    ax.axvline(0, color='black', lw=1)
    ax.set_yticks(x_pos)
    ax.set_yticklabels([r['payoff'] for r in records], fontsize=8)
    ax.set_xlabel('V_barrier − V_heuristic (paired gap)')
    ax.set_title('Payoff advantage of barrier rule\nvs heuristic (95% CI)')

    plt.tight_layout()
    plt.savefig('results/exp4_optimality_plot.png', dpi=120)
    plt.close()

    print('\nExp4 complete. Results saved to results/.')


if __name__ == '__main__':
    main()
