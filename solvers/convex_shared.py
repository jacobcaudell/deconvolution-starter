"""
Task 1: Shared Proportions Model (Convex)

Mathematical Formulation:
    minimize_{A≥0, α≥0}  ||B - AS||² + λ||A||₁
    subject to:  A @ G = 1 · αᵀ

where:
    - B: bulk expression (n_samples, n_genes)
    - S: single-cell reference (n_cells, n_genes)
    - A: mixing matrix (n_samples, n_cells) 
    - G: cell-to-type indicator (n_cells, n_types)
    - α: shared proportions (n_types,)
    - λ: L1 regularization strength

This is a CONVEX optimization problem solvable with CVXPY.
"""

import cvxpy as cp
import numpy as np
from typing import Tuple, Dict, Optional


def solve_shared_proportions(
    B: np.ndarray,
    S: np.ndarray, 
    G: np.ndarray,
    lambda_: float = 0.01,
    solver: str = 'ECOS',
    verbose: bool = False
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """
    Solve the shared proportions deconvolution problem using CVXPY.
    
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
    solver : str, default='ECOS'
        CVXPY solver to use (ECOS, SCS, MOSEK, etc.)
    verbose : bool, default=False
        Print solver output
        
    Returns
    -------
    proportions : np.ndarray, shape (n_types,)
        Normalized cell type proportions (sums to 1)
    A : np.ndarray, shape (n_samples, n_cells)
        Mixing matrix
    info : dict
        Additional information including:
        - 'alpha_raw': unnormalized proportions
        - 'status': solver status
        - 'objective': final objective value
        - 'solve_time': time taken to solve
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
    alpha = cp.Variable(n_types, nonneg=True)
    
    # Constraint: A @ G = 1 · αᵀ
    # This means each sample has the same cell type proportions
    ones = np.ones((n_samples, 1))
    alpha_matrix = ones @ cp.reshape(alpha, (1, n_types), order='C')
    
    # Objective: reconstruction error + L1 regularization
    reconstruction_error = cp.sum_squares(B - A @ S)
    l1_penalty = lambda_ * cp.norm1(A)
    objective = cp.Minimize(reconstruction_error + l1_penalty)
    
    # Constraints
    constraints = [
        A @ G == alpha_matrix
    ]
    
    # Solve
    problem = cp.Problem(objective, constraints)
    
    try:
        result = problem.solve(solver=solver, verbose=verbose)
    except Exception as e:
        # Try fallback solver
        if solver != 'SCS':
            if verbose:
                print(f"Solver {solver} failed, trying SCS...")
            result = problem.solve(solver='SCS', verbose=verbose)
        else:
            raise e
    
    # Extract results
    if problem.status not in ['optimal', 'optimal_inaccurate']:
        print(f"⚠️  Warning: Solver status is '{problem.status}'")
    
    alpha_value = alpha.value
    A_value = A.value
    
    # Handle case where solver fails
    if alpha_value is None or A_value is None:
        raise RuntimeError(f"Solver failed with status: {problem.status}")
    
    # Normalize proportions
    proportions = alpha_value / alpha_value.sum()
    
    # Package info
    info = {
        'alpha_raw': alpha_value,
        'status': problem.status,
        'objective': result,
        'reconstruction_error': np.linalg.norm(B - A_value @ S, 'fro')**2,
        'l1_norm': np.abs(A_value).sum(),
        'solver': solver
    }
    
    return proportions, A_value, info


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


def deconvolve_shared_proportions(
    bulk: np.ndarray,
    reference: np.ndarray,
    cell_type_labels: list,
    lambda_: float = 0.01,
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
    **kwargs : dict
        Additional arguments passed to solve_shared_proportions
        
    Returns
    -------
    proportions : np.ndarray, shape (n_types,)
        Cell type proportions
    metadata : dict
        Additional outputs including mixing matrix A
    """
    # Build G matrix
    G = build_G_matrix(cell_type_labels)
    
    # Solve
    proportions, A, info = solve_shared_proportions(
        bulk, reference, G, lambda_=lambda_, **kwargs
    )
    
    # Package outputs
    metadata = {
        'A': A,
        'G': G,
        **info
    }
    
    return proportions, metadata

