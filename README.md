# Root-Type Barrier Recovery: Multi-Marginal Skorokhod Embedding

A Python implementation of the numerical construction and validation of Root-type
barriers for the multi-marginal Skorokhod embedding problem, as described in recent
optimal-stopping theory for Brownian motion.

## Overview

This repository implements four experiments:

1. **exp_1**: Single-marginal Root-type barrier recovery and law-matching validation
2. **exp_2**: Multi-marginal sequential barrier construction and non-ordered barrier recovery
3. **exp_3**: Example 2.3 geometry replication as a qualitative negative-control test
4. **exp_4**: Optimality validation for admissible payoff classes

## Mathematical Setting

Brownian motion `X` starts at 0. Given target laws `μ₁ ≤_st ... ≤_st μₙ` on ℝ₊,
the construction finds Root-type lower barriers `R¹,...,Rⁿ` such that sequentially
activated first-hitting times `σ₁ ≤ ... ≤ σₙ` satisfy `σₖ ~ μₖ`.

The dyadic backward recursion for stage k:
```
u_j^k(x) = min{ u_j^{k-1}(x) + w_j^k,  E[u_{j-1}^k(x + Z_Δ)] }
```
where `Z_Δ ~ N(0,Δ)`, `w_j^k = g^k(t_j) - g^{k-1}(t_j)`, `Δ = 2^{-m}`.

## Repository Structure

```
├── data/                  # Synthetic data (no live API data committed)
├── src/
│   ├── target_laws.py     # Survival functions and target distributions
│   ├── backward_solver.py # Dyadic backward recursion
│   ├── barrier_extractor.py # Equality-set to barrier conversion
│   ├── brownian_sim.py    # Forward Brownian path simulation
│   ├── validation.py      # Law-fit and value-identity tests
│   ├── target_generation.py # Multi-marginal target law generation
│   ├── recursion_multistage.py # Multi-stage backward induction
│   ├── barrier_geometry.py    # Full/empty/lower-boundary encoding
│   ├── sequential_stopping.py # Active-stage forward simulation
│   └── diagnostics.py     # Monotonicity, ordering, error metrics
├── exp/
│   ├── exp1_single_marginal.py
│   ├── exp2_multi_marginal.py
│   ├── exp3_example23_geometry.py
│   └── exp4_optimality_validation.py
├── tests/
│   ├── test_target_laws.py
│   ├── test_backward_solver.py
│   ├── test_multi_marginal.py
│   ├── test_example23.py
│   └── test_optimality.py
├── results/
│   └── RESULTS.md
└── README.md
```

## Installation

```bash
pip install numpy scipy pandas matplotlib numba cvxpy
```

## Running Experiments

```bash
# Run individual experiments
python exp/exp1_single_marginal.py
python exp/exp2_multi_marginal.py
python exp/exp3_example23_geometry.py
python exp/exp4_optimality_validation.py
```

## Running Tests

```bash
pytest tests/ -v
```

## Key Parameters

- Dyadic levels: `m ∈ {3, 4, 5, 6}` → `Δ = 2^{-m}`
- Horizon: `T ∈ {4, 8, 16}`
- State grid: `x ∈ [-L, L]` with `L ∈ {3, 5, 8}`
- Monte Carlo paths: `N = 50_000` for forward validation

## Results

See `results/RESULTS.md` for experiment outcomes, metric tables, and figures.

## Notes

- All data is synthetic (no external market data required)
- Barrier extraction uses tolerance `ε_bar = 1e-4`
- Gaussian convolution uses 5-sigma truncation for efficiency
- Monotone interpolation via `scipy.interpolate.PchipInterpolator`
