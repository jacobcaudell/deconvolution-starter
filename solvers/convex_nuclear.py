"""
Task 2: Nuclear Norm Regularization (Convex)

Mathematical Formulation:
    minimize_{A≥0}  ||B - AS||² + λ||A||₁ + γ||Z||_*
    subject to:  A @ G = Z

where:
    - B: bulk expression (n_samples, n_genes)
    - S: single-cell reference (n_cells, n_genes)
    - A: mixing matrix (n_samples, n_cells) 
    - G: cell-to-type indicator (n_cells, n_types)
    - Z: per-sample proportions (n_samples, n_types) - FREE VARIABLE
    - ||Z||_*: nuclear norm (sum of singular values)
    - λ: L1 regularization strength
    - γ: nuclear norm regularization strength

Key insight: Nuclear norm encourages Z to be low-rank, meaning samples
should be similar but not identical. If Z is rank-1, all samples are
scalar multiples (similar to shared proportions). Higher rank allows
more variation between samples.

This is a CONVEX optimization problem solvable with CVXPY.
"""

import cvxpy as cp
import numpy as np
from typing import Tuple, Dict, Optional


def solve_nuclear_norm(
    B: np.ndarray,
    S: np.ndarray, 
    G: np.ndarray,
    lambda_: float = 0.01,
    gamma: float = 0.1,
    solver: str = 'SCS',
    verbose: bool = False,
    max_iters: int = 10000,
    eps: float = 1e-6
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]:
    """
    Solve the nuclear norm regularized deconvolution problem using CVXPY.
    
    Parameters
    ----------
    B : np.ndarray, shape (n_samples, n_genes)
        Bulk expression matrix
    S : np.ndarray, shape (n_cells, n_genes)
        Single-cell reference matrix
    G : np.ndarray, shape (n_cells, n_types)
        Cell-to-type assignment matrix where G[j,t] = 1 if cell j is type t
    lambda_ : float, default=0.01
        L1 regularization strength for sparsity
    gamma : float, default=0.1
        Nuclear norm regularization strength (encourages low-rank Z)
    solver : str, default='SCS'
        CVXPY solver to use (SCS works best for nuclear norm problems)
    verbose : bool, default=False
        Print solver output
    max_iters : int, default=10000
        Maximum iterations for the solver
    eps : float, default=1e-6
        Solver precision
        
    Returns
    -------
    proportions : np.ndarray, shape (n_types,)
        Average normalized cell type proportions across samples (sums to 1)
    A : np.ndarray, shape (n_samples, n_cells)
        Mixing matrix
    Z : np.ndarray, shape (n_samples, n_types)
        Per-sample proportions (can vary between samples)
    info : dict
        Additional information including:
        - 'Z_raw': unnormalized Z matrix
        - 'Z_rank': effective rank of Z matrix
        - 'Z_singular_values': singular values of Z
        - 'status': solver status
        - 'objective': final objective value
        - 'reconstruction_error': ||B - AS||²
        - 'nuclear_norm': ||Z||_*
    """
    n_samples, n_genes = B.shape
    n_cells, _ = S.shape
    n_types = G.shape[1]
    
    # Validate inputs
    assert S.shape == (n_cells, n_genes), f"S shape mismatch: {S.shape} vs expected ({n_cells}, {n_genes})"
    assert G.shape == (n_cells, n_types), f"G shape mismatch: {G.shape}"
    assert np.allclose(G.sum(axis=1), 1), "Each cell must belong to exactly one type"
    
    # Define variables
    A = cp.Variable((n_samples, n_cells), nonneg=True)
    Z = cp.Variable((n_samples, n_types))  # Note: Z is NOT constrained to be nonneg
    
    # Objective: reconstruction error + L1 regularization + nuclear norm
    reconstruction_error = cp.sum_squares(B - A @ S)
    l1_penalty = lambda_ * cp.norm1(A)
    nuclear_norm = gamma * cp.normNuc(Z)
    objective = cp.Minimize(reconstruction_error + l1_penalty + nuclear_norm)
    
    # Constraint: A @ G = Z
    # This links the mixing matrix to per-sample proportions
    constraints = [
        A @ G == Z
    ]
    
    # Solve
    problem = cp.Problem(objective, constraints)
    
    solver_kwargs = {
        'verbose': verbose,
        'max_iters': max_iters,
        'eps': eps
    }
    
    try:
        result = problem.solve(solver=solver, **solver_kwargs)
    except Exception as e:
        # Try fallback solvers
        if solver != 'SCS':
            if verbose:
                print(f"Solver {solver} failed, trying SCS...")
            result = problem.solve(solver='SCS', **solver_kwargs)
        else:
            # Try CVXOPT as last resort
            try:
                if verbose:
                    print(f"Solver SCS failed, trying CVXOPT...")
                result = problem.solve(solver='CVXOPT', verbose=verbose)
            except:
                raise e
    
    # Extract results
    if problem.status not in ['optimal', 'optimal_inaccurate']:
        print(f"Warning: Solver status is '{problem.status}'")
    
    Z_value = Z.value
    A_value = A.value
    
    # Handle case where solver fails
    if Z_value is None or A_value is None:
        raise RuntimeError(f"Solver failed with status: {problem.status}")
    
    # Compute Z properties
    U, s, Vt = np.linalg.svd(Z_value, full_matrices=False)
    
    # Effective rank (number of singular values > threshold)
    threshold = 1e-6 * s[0] if s[0] > 0 else 1e-6
    effective_rank = np.sum(s > threshold)
    
    # Average proportions across samples
    # Take mean of Z rows, then normalize
    proportions_raw = Z_value.mean(axis=0)
    
    # Handle negative values (shouldn't happen but can due to numerical issues)
    proportions_raw = np.maximum(proportions_raw, 0)
    
    # Normalize
    if proportions_raw.sum() > 0:
        proportions = proportions_raw / proportions_raw.sum()
    else:
        # Fallback: uniform distribution
        proportions = np.ones(n_types) / n_types
        print("Warning: All proportions near zero, using uniform distribution")
    
    # Package info
    info = {
        'Z_raw': Z_value,
        'Z_rank': effective_rank,
        'Z_singular_values': s,
        'status': problem.status,
        'objective': result if result is not None else float('inf'),
        'reconstruction_error': np.linalg.norm(B - A_value @ S, 'fro')**2,
        'l1_norm': np.abs(A_value).sum(),
        'nuclear_norm': np.sum(s),
        'gamma': gamma,
        'lambda': lambda_,
        'solver': solver
    }
    
    return proportions, A_value, Z_value, info


def build_G_matrix(cell_type_labels: np.ndarray) -> np.ndarray:
    """
    Build cell-to-type indicator matrix from labels.
    
    Parameters
    ----------
    cell_type_labels : np.ndarray, shape (n_cells,)
        Integer labels indicating cell type for each cell
        
    Returns
    -------
    G : np.ndarray, shape (n_cells, n_types)
        Indicator matrix where G[j,t] = 1 if cell j is type t
    """
    cell_type_labels = np.asarray(cell_type_labels)
    n_cells = len(cell_type_labels)
    n_types = int(cell_type_labels.max()) + 1
    
    G = np.zeros((n_cells, n_types))
    for j, t in enumerate(cell_type_labels):
        G[j, int(t)] = 1
        
    return G


def deconvolve_nuclear_norm(
    bulk: np.ndarray,
    reference: np.ndarray,
    cell_type_labels: list,
    lambda_: float = 0.01,
    gamma: float = 0.1,
    **kwargs
) -> Tuple[np.ndarray, Dict]:
    """
    High-level API compatible with AlgorithmTester framework.
    
    Parameters
    ----------
    bulk : np.ndarray, shape (n_samples, n_genes)
        Bulk expression matrix
    reference : np.ndarray, shape (n_cells, n_genes)
        Single-cell reference matrix
    cell_type_labels : list or np.ndarray, shape (n_cells,)
        Cell type labels (integers 0 to n_types-1)
    lambda_ : float, default=0.01
        L1 regularization strength
    gamma : float, default=0.1
        Nuclear norm regularization strength
    **kwargs : dict
        Additional arguments passed to solve_nuclear_norm
        
    Returns
    -------
    proportions : np.ndarray, shape (n_types,)
        Average cell type proportions across samples
    metadata : dict
        Additional outputs including mixing matrix A, Z matrix, and rank info
    """
    # Build G matrix
    G = build_G_matrix(cell_type_labels)
    
    # Solve
    proportions, A, Z, info = solve_nuclear_norm(
        bulk, reference, G, lambda_=lambda_, gamma=gamma, **kwargs
    )
    
    # Package outputs
    metadata = {
        'A': A,
        'Z': Z,
        'G': G,
        **info
    }
    
    return proportions, metadata


def analyze_rank_vs_gamma(
    B: np.ndarray,
    S: np.ndarray,
    G: np.ndarray,
    gamma_values: np.ndarray,
    lambda_: float = 0.01,
    verbose: bool = False
) -> Dict:
    """
    Analyze how Z's rank changes with different gamma values.
    
    This function sweeps through different nuclear norm regularization
    strengths to understand the trade-off between model flexibility
    (higher rank = more sample variation) and simplicity (lower rank =
    samples are more similar).
    
    Parameters
    ----------
    B, S, G : np.ndarray
        Data matrices (see solve_nuclear_norm)
    gamma_values : np.ndarray
        Array of gamma values to test
    lambda_ : float
        L1 regularization (kept constant)
    verbose : bool
        Print progress
        
    Returns
    -------
    results : dict
        Contains arrays of:
        - 'gammas': tested gamma values
        - 'ranks': effective rank of Z for each gamma
        - 'singular_values': list of singular value arrays
        - 'reconstruction_errors': reconstruction error for each gamma
        - 'nuclear_norms': nuclear norm ||Z||_* for each gamma
        - 'objectives': total objective values
        - 'proportions': list of proportion arrays
        - 'Z_matrices': list of Z matrices
    """
    results = {
        'gammas': gamma_values,
        'ranks': [],
        'singular_values': [],
        'reconstruction_errors': [],
        'nuclear_norms': [],
        'objectives': [],
        'proportions': [],
        'Z_matrices': []
    }
    
    for i, gamma in enumerate(gamma_values):
        if verbose:
            print(f"Testing gamma = {gamma:.6f} ({i+1}/{len(gamma_values)})...", end=' ')
        
        props, A, Z, info = solve_nuclear_norm(
            B, S, G, lambda_=lambda_, gamma=gamma, verbose=False
        )
        
        results['ranks'].append(info['Z_rank'])
        results['singular_values'].append(info['Z_singular_values'])
        results['reconstruction_errors'].append(info['reconstruction_error'])
        results['nuclear_norms'].append(info['nuclear_norm'])
        results['objectives'].append(info['objective'])
        results['proportions'].append(props)
        results['Z_matrices'].append(Z)
        
        if verbose:
            print(f"rank={info['Z_rank']}, ||Z||_*={info['nuclear_norm']:.4f}, "
                  f"recon_err={info['reconstruction_error']:.4f}")
    
    # Convert to arrays where appropriate
    results['ranks'] = np.array(results['ranks'])
    results['reconstruction_errors'] = np.array(results['reconstruction_errors'])
    results['nuclear_norms'] = np.array(results['nuclear_norms'])
    results['objectives'] = np.array(results['objectives'])
    
    return results
