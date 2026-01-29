"""Test Task 2: Nuclear Norm Regularization"""

import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from solvers.convex_nuclear import deconvolve_nuclear_norm, solve_nuclear_norm, build_G_matrix
from solvers.convex_shared import deconvolve_shared_proportions
from tests.test_algorithms import AlgorithmTester
from generate_data import generate_synthetic_data


def test_nuclear_norm():
    """Test nuclear norm solver using AlgorithmTester."""
    
    def solver(bulk, reference, cell_type_labels, **kwargs):
        return deconvolve_nuclear_norm(bulk, reference, cell_type_labels, 
                                       lambda_=0.01, gamma=0.1)
    
    tester = AlgorithmTester(solver)
    
    # Single test
    result = tester.test_on_synthetic(seed=42)
    print(f"L1 Error: {result['l1_error']:.4f}")
    print(f"Predicted: {np.round(result['proportions'], 4)}")
    print(f"True:      {np.round(result['true_proportions'], 4)}")
    
    # Benchmark
    benchmark = tester.benchmark(n_runs=5, seed=42)
    print(f"\nBenchmark (5 runs): {benchmark['mean_l1']:.4f} +/- {benchmark['std_l1']:.4f}")
    
    assert result['l1_error'] < 0.3, f"L1 error too high: {result['l1_error']}"
    print("PASSED")


def test_rank_analysis():
    """Analyze Z's rank at different gamma values."""
    
    data = generate_synthetic_data(n_genes=100, n_types=3, n_bulk_samples=10, 
                                   mode="stochastic", seed=42)
    G = build_G_matrix(data.cell_type_labels)
    
    print("\nRank analysis:")
    print(f"{'gamma':<10} {'rank':<6} {'nuclear_norm':<15} {'recon_error':<15}")
    print("-" * 50)
    
    for gamma in [0.001, 0.01, 0.1, 1.0, 10.0]:
        props, A, Z, info = solve_nuclear_norm(data.bulk, data.reference, G,
                                               lambda_=0.01, gamma=gamma)
        print(f"{gamma:<10.3f} {info['Z_rank']:<6} {info['nuclear_norm']:<15.2f} "
              f"{info['reconstruction_error']:<15.2f}")


def test_vs_task1():
    """Compare to Task 1 (shared proportions)."""
    
    def task1_solver(bulk, reference, cell_type_labels, **kwargs):
        return deconvolve_shared_proportions(bulk, reference, cell_type_labels, lambda_=0.01)
    
    def task2_solver(bulk, reference, cell_type_labels, **kwargs):
        return deconvolve_nuclear_norm(bulk, reference, cell_type_labels, 
                                       lambda_=0.01, gamma=0.1)
    
    tester1 = AlgorithmTester(task1_solver)
    tester2 = AlgorithmTester(task2_solver)
    
    b1 = tester1.benchmark(n_runs=5, seed=42)
    b2 = tester2.benchmark(n_runs=5, seed=42)
    
    print(f"\nComparison:")
    print(f"Task 1 (Shared):  {b1['mean_l1']:.4f} +/- {b1['std_l1']:.4f}")
    print(f"Task 2 (Nuclear): {b2['mean_l1']:.4f} +/- {b2['std_l1']:.4f}")


if __name__ == '__main__':
    print("=" * 50)
    print("Task 2: Nuclear Norm Tests")
    print("=" * 50)
    
    test_nuclear_norm()
    test_rank_analysis()
    test_vs_task1()
    
    print("\n" + "=" * 50)
    print("All tests complete")
    print("=" * 50)
