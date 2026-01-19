# Tasks for Arnav

## Overview

You're building **convex optimization versions** of the deconvolution model. The current PyTorch model works but uses gradient descent on a non-convex problem. Your goal is to formulate convex alternatives that may be faster, more interpretable, or have theoretical guarantees.

**Tools to use:** CVXPY, scipy.optimize, or PyTorch with specialized solvers

---

## Background: The Deconvolution Problem

**Given:**
- `B` = bulk expression matrix, shape `(n_samples, n_genes)`
- `S` = single-cell reference matrix, shape `(n_cells, n_genes)`  
- `G` = cell-to-type assignment matrix, shape `(n_cells, n_types)` where `G[j,t] = 1` if cell j is type t

**Find:**
- `A` = mixing matrix, shape `(n_samples, n_cells)` — how much each cell contributes to each bulk sample

**Core equation:**
```
B ≈ A @ S
```

**Current model (non-convex):**
```
A[i,j] = scale[i] × p[type(j)] × W[i,j]
```
This enforces shared proportions across samples via softmax constraints, making it non-convex.

---

## Task 1: Shared Proportions Model (Due: January 23)

### Mathematical Formulation

```
minimize_{A≥0, α≥0}  ||B - AS||² + λ||A||₁

subject to:  A @ G = 1 · αᵀ
```

### Variable Definitions

| Variable | Shape | Description |
|----------|-------|-------------|
| `A` | (n_samples, n_cells) | Mixing matrix |
| `α` | (n_types,) | **Shared proportions** — same for all samples |
| `G` | (n_cells, n_types) | Cell-to-type indicator matrix (given) |
| `1` | (n_samples,) | Column vector of ones |
| `λ` | scalar | L1 regularization strength |

### Constraint Explanation

```
A @ G = 1 · αᵀ
```

- `A @ G` has shape `(n_samples, n_types)` — sums cells by type for each sample
- `1 · αᵀ` has shape `(n_samples, n_types)` — each row equals `αᵀ`
- **Meaning:** Every sample has the SAME cell type proportions `α`

### Implementation

```python
import cvxpy as cp
import numpy as np

def solve_shared_proportions(B, S, G, lambda_=0.01):
    n_samples, n_genes = B.shape
    n_cells, n_types = G.shape
    
    A = cp.Variable((n_samples, n_cells), nonneg=True)
    alpha = cp.Variable(n_types, nonneg=True)
    
    ones = np.ones((n_samples, 1))
    
    objective = cp.Minimize(
        cp.sum_squares(B - A @ S) + lambda_ * cp.norm1(A)
    )
    
    constraints = [
        A @ G == ones @ cp.reshape(alpha, (1, n_types))
    ]
    
    problem = cp.Problem(objective, constraints)
    problem.solve()
    
    proportions = alpha.value / alpha.value.sum()
    return proportions, A.value
```

---

## Task 2: Nuclear Norm Regularization (Due: January 30)

### Mathematical Formulation

```
minimize_{A≥0}  ||B - AS||² + λ||A||₁ + γ||Z||_*

subject to:  A @ G = Z
```

### Variable Definitions

| Variable | Shape | Description |
|----------|-------|-------------|
| `A` | (n_samples, n_cells) | Mixing matrix |
| `Z` | (n_samples, n_types) | **Free variable** — per-sample proportions |
| `||Z||_*` | scalar | Nuclear norm of Z (sum of singular values) |
| `γ` | scalar | Nuclear norm regularization strength |

### What This Does

- `Z` is the matrix of **per-sample proportions** (each sample can differ)
- Nuclear norm `||Z||_*` encourages `Z` to be **low-rank**
- If `Z` is rank-1, all rows are scalar multiples → similar to shared proportions
- Higher rank allows more variation between samples

### Implementation

```python
def solve_nuclear_norm(B, S, G, lambda_=0.01, gamma=0.1):
    n_samples, n_genes = B.shape
    n_cells, n_types = G.shape
    
    A = cp.Variable((n_samples, n_cells), nonneg=True)
    Z = cp.Variable((n_samples, n_types))
    
    objective = cp.Minimize(
        cp.sum_squares(B - A @ S) + 
        lambda_ * cp.norm1(A) + 
        gamma * cp.normNuc(Z)
    )
    
    constraints = [A @ G == Z]
    
    problem = cp.Problem(objective, constraints)
    problem.solve()
    
    # Average proportions across samples
    proportions = Z.value.mean(axis=0)
    proportions = proportions / proportions.sum()
    return proportions, A.value, Z.value
```

---

## Task 3: Per-Sample Scaling (Due: February 6)

### Mathematical Formulation

```
minimize_{A≥0, α≥0, r≥0}  ||B - AS||² + λ||A||₁

subject to:  A @ G = r · αᵀ
```

### Variable Definitions

| Variable | Shape | Description |
|----------|-------|-------------|
| `A` | (n_samples, n_cells) | Mixing matrix |
| `α` | (n_types,) | **Shared proportions template** |
| `r` | (n_samples,) | **Per-sample scaling factors** (cellularity) |
| `r · αᵀ` | (n_samples, n_types) | Outer product |

### ⚠️ Non-Convexity Warning

This problem is **NOT convex** because of the product `r · αᵀ`.

**Solution: Alternating Minimization**

```python
def solve_alternating(B, S, G, lambda_=0.01, max_iters=100, tol=1e-6):
    n_samples, n_genes = B.shape
    n_cells, n_types = G.shape
    
    # Initialize
    alpha = np.ones(n_types) / n_types
    r = np.ones(n_samples)
    
    for iteration in range(max_iters):
        # Step 1: Fix alpha, solve for A and r
        A, r_new = solve_for_A_and_r(B, S, G, alpha, lambda_)
        
        # Step 2: Fix r, solve for A and alpha  
        A, alpha_new = solve_for_A_and_alpha(B, S, G, r_new, lambda_)
        
        # Check convergence
        if np.abs(alpha_new - alpha).max() < tol:
            break
        
        alpha = alpha_new
        r = r_new
    
    return alpha / alpha.sum(), r, A
```

---

## Testing Your Implementations

```python
from tests.test_algorithms import AlgorithmTester

def my_convex_solver(bulk, reference, cell_type_labels, **kwargs):
    # Build G matrix
    n_cells = len(cell_type_labels)
    n_types = max(cell_type_labels) + 1
    G = np.zeros((n_cells, n_types))
    for j, t in enumerate(cell_type_labels):
        G[j, t] = 1
    
    # Your solver
    proportions, A = solve_shared_proportions(bulk, reference, G)
    return proportions, {'A': A}

tester = AlgorithmTester(my_convex_solver)
result = tester.benchmark(n_runs=10)
print(f"L1 Error: {result['mean_l1']:.4f} ± {result['std_l1']:.4f}")
```

---

## Deliverables

### January 23
- [ ] Task 1 implementation in `solvers/convex_shared.py`
- [ ] Tests passing on synthetic data
- [ ] Comparison table vs. baseline

### January 30
- [ ] Task 2 implementation in `solvers/convex_nuclear.py`
- [ ] Analysis of Z's rank at different γ values
- [ ] Comparison to Task 1

### February 6
- [ ] Task 3 implementation in `solvers/convex_alternating.py`
- [ ] Convergence analysis
- [ ] Final comparison of all 3 methods
