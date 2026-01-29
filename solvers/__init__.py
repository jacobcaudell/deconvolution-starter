"""
Convex optimization solvers for cell type deconvolution.

Available solvers:
    - Task 1 (convex_shared): Shared proportions across all samples
    - Task 2 (convex_nuclear): Nuclear norm regularization for per-sample variation
"""

from .convex_shared import (
    solve_shared_proportions,
    deconvolve_shared_proportions,
    build_G_matrix as build_G_matrix_shared
)

from .convex_nuclear import (
    solve_nuclear_norm,
    deconvolve_nuclear_norm,
    build_G_matrix as build_G_matrix_nuclear,
    analyze_rank_vs_gamma
)

__all__ = [
    # Task 1: Shared Proportions
    'solve_shared_proportions',
    'deconvolve_shared_proportions',
    
    # Task 2: Nuclear Norm
    'solve_nuclear_norm',
    'deconvolve_nuclear_norm',
    'analyze_rank_vs_gamma',
    
    # Utilities
    'build_G_matrix_shared',
    'build_G_matrix_nuclear',
]
