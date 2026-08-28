# Project: Root-Type Barrier Construction

## Repository Layout
- `src/` — core library (do NOT modify)
- `exp/` — standalone experiment scripts (run from project root)
- `results/` — all outputs (CSV, PNG) written here
- `tests/` — test suite

## Key src/ Module API Notes

### `src/validation.py`
- `stagewise_survival_errors` lives here (NOT in `src/diagnostics`)
- Returns list of dicts with keys: `stage`, `sup_error`, `l1_error`, `g_hat`, `ci_lower`, `ci_upper`

### `src/diagnostics.py`
- Contains: `check_monotonicity_in_x`, `check_stochastic_ordering`, `summarize_experiment_results`, `convergence_table`, `check_increment_bounds`
- Does NOT contain `stagewise_survival_errors` — that's in `src/validation.py`

### `src/backward_solver.py`
- `BackwardSolver(x_grid, delta, eps_bar=1e-4).solve(g1_values)` → `(u_surface, barriers)`
- `barriers[j]` is NaN at j=0, `-inf` for empty sections, finite float for lower sections

### `src/recursion_multistage.py`
- `MultiStageBackwardSolver(x_grid, delta).solve(g_list)` → `(u_surfaces, barrier_levels_list, barrier_slices_list)`

### `src/barrier_extractor.py`
- `BarrierSlice` dataclass: `t_j`, `btype` ∈ {'lower','full','empty'}, `level`

## Test Suite (tests/)

Run with `cd /workspace/project && python -m pytest tests/ -v` — 42 tests, all pass.

| File | Coverage |
|------|---------|
| `test_target_laws.py` | `ig_barrier_survival`, `ig_barrier_density`, `ig_barrier_true_barrier`, `example23_g1/g2`, `lognormal_survival` |
| `test_backward_solver.py` | `BackwardSolver` (init, convolution, solve, validate), `_enforce_nonincreasing` |
| `test_brownian_sim.py` | `simulate_bm_paths` (shapes, seed, variance, x0) |
| `test_validation.py` | `compute_empirical_survival`, `compute_survival_error`, `compute_barrier_error`, `compute_value_identity_error` |
| `test_multistage.py` | `MultiStageBackwardSolver`, `apply_sequential_stopping`, `apply_naive_stopping`, `check_pathwise_ordering`, `BarrierSlice` |

### Critical gotchas discovered during test authoring

1. **`ig_barrier_survival` vs `ig_barrier_density` represent different stopping times.**
   - `ig_barrier_density(t, a, c)` is the inverse-Gaussian density with mean **a/c**:  
     `∫ t·f(t) dt = a/c` ✓
   - `ig_barrier_survival(t, a, c)` is the survival of τ = inf{t: B_t ≤ ct − a};  
     its integral `∫ S(t) dt ≈ 3.73` (for a=1, c=0.5), NOT a/c = 2.0.
   - `-dS/dt ≠ f(t)` — confirmed numerically. Do not assume they are paired.

2. **`MultiStageBackwardSolver` stochastic-ordering convention: `g_list[k] ≥ g_list[k+1]`.**
   - This means σ₁ stops *later* on average than σ₂ (opposite of naïve expectation).
   - Consequently `w² = g² − g¹ ≤ 0`, so `validate_stage_increments` will report  
     `stage_2_lb_violation ≈ |g2 − g1|` (~0.13 for spread=0.3). Tolerance should be > 0.13.

3. **`np.clip` with a_min > a_max (array bounds):** when upper_bound < lower_bound,  
   numpy 1.26 silently returns the upper_bound value (not lower_bound). Keep this in mind  
   when debugging stage-2 inequality post-clipping.

## Exp Scripts (exp/)
All scripts use `matplotlib.use('Agg')` before importing pyplot and write to `results/` via `os.makedirs('results', exist_ok=True)`. Run from project root:
```
cd /workspace/project && python exp/exp1_single_marginal.py
```

| File | Purpose | Key Outputs |
|------|---------|-------------|
| `exp1_single_marginal.py` | Root barrier convergence study (dyadic levels m=3,4,5) | `exp1_convergence.csv`, `exp1_barrier_and_survival.png`, `exp1_convergence.png` |
| `exp2_multi_marginal.py` | Multi-stage barrier with non-ordered geometry | `exp2_stagewise_errors.csv`, `exp2_barriers_and_survival.png` |
| `exp3_example23_geometry.py` | Example 2.3 correct-vs-naive stopping negative control | `exp3_summary.csv`, `exp3_geometry.png`, `exp3_survival_comparison.png` |
| `exp4_optimality_validation.py` | Payoff optimality comparison (barrier vs heuristic vs delayed) | `exp4_optimality_table.csv`, `exp4_optimality_plot.png` |
