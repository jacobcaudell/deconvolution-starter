#!/usr/bin/env python3
"""
Test script for 1/23/26 deliverable: Shared Proportions Model

This script:
1. Tests the convex solver on synthetic data
2. Compares it with the baseline PyTorch solver
3. Generates a comparison table

Due: January 23rd 
"""

import numpy as np
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from solvers.convex_shared import deconvolve_shared_proportions
from deconvolve import deconvolve
from tests.test_algorithms import AlgorithmTester
from generate_data import generate_synthetic_data
import time


def test_basic_functionality():
    """Test that the solver works on a simple example."""
    print("=" * 70)
    print("TEST 1: Basic Functionality")
    print("=" * 70)
    
    # Generate simple data
    data = generate_synthetic_data(
        n_genes=50, 
        n_types=3, 
        n_bulk_samples=5,
        mode="deterministic",
        seed=42
    )
    
    print(f"Data shape:")
    print(f"  Bulk: {data.bulk.shape}")
    print(f"  Reference: {data.reference.shape}")
    print(f"  Cell types: {data.n_types}")
    
    # Run solver
    start = time.time()
    props, metadata = deconvolve_shared_proportions(
        data.bulk, 
        data.reference, 
        data.cell_type_labels,
        lambda_=0.01
    )
    elapsed = time.time() - start
    
    true_props = data.true_proportions.mean(0)
    l1_error = np.abs(props - true_props).sum()
    
    print(f"\nResults:")
    print(f"  True proportions:      {np.round(true_props, 4)}")
    print(f"  Predicted proportions: {np.round(props, 4)}")
    print(f"  L1 Error: {l1_error:.4f}")
    print(f"  Solve time: {elapsed:.3f}s")
    print(f"  Solver status: {metadata['status']}")
    print(f"  Reconstruction error: {metadata['reconstruction_error']:.4f}")
    
    assert l1_error < 0.5, f"L1 error too high: {l1_error:.4f}"
    print("\n✓ Basic functionality test PASSED")
    return l1_error


def test_multiple_runs():
    """Test on multiple synthetic datasets."""
    print("\n" + "=" * 70)
    print("TEST 2: Multiple Runs (n=10)")
    print("=" * 70)
    
    tester = AlgorithmTester(deconvolve_shared_proportions)
    benchmark = tester.benchmark(n_runs=10, seed=42)
    
    print(f"\nResults:")
    print(f"  Mean L1: {benchmark['mean_l1']:.4f} ± {benchmark['std_l1']:.4f}")
    print(f"  Min L1:  {benchmark['min_l1']:.4f}")
    print(f"  Max L1:  {benchmark['max_l1']:.4f}")
    
    assert benchmark['mean_l1'] < 1.0, f"Mean L1 too high: {benchmark['mean_l1']:.4f}"
    print("\n✓ Multiple runs test PASSED")
    return benchmark


def compare_with_baseline():
    """Compare with the PyTorch baseline"""
    print("\n" + "=" * 70)
    print("Test 3: Comparison with baseline torch solver")
    print("=" * 70)
    
    def baseline(bulk, reference, cell_type_labels, **kwargs):
        props, loss = deconvolve(
            bulk, reference, cell_type_labels, 
            norm="per_row", 
            max_iters=3000, 
            verbose=False
        )
        return props, {'loss_history': loss, 'method': 'pytorch'}
    
    # test both of the methods on the same data
    n_runs = 10
    print(f"\nRunning {n_runs} trials for each method...\n")
    
    baseline_results = []
    convex_results = []
    baseline_times = []
    convex_times = []
    
    for i in range(n_runs):
        data = generate_synthetic_data(
            n_genes=100, 
            n_types=3, 
            n_bulk_samples=10,
            mode="stochastic",
            seed=42 + i
        )
        true_props = data.true_proportions.mean(0)
        
        # Baseline
        start = time.time()
        props_base, _ = baseline(data.bulk, data.reference, data.cell_type_labels)
        baseline_times.append(time.time() - start)
        baseline_results.append(np.abs(props_base - true_props).sum())
        
        # Convex
        start = time.time()
        props_cvx, _ = deconvolve_shared_proportions(
            data.bulk, data.reference, data.cell_type_labels, lambda_=0.01
        )
        convex_times.append(time.time() - start)
        convex_results.append(np.abs(props_cvx - true_props).sum())
        
        print(f"  Run {i+1}/{n_runs}: "
              f"Baseline L1={baseline_results[-1]:.4f} ({baseline_times[-1]:.2f}s), "
              f"Convex L1={convex_results[-1]:.4f} ({convex_times[-1]:.2f}s)")
    
    # Summary
    print("\n" + "=" * 70)
    print("COMPARISON TABLE")
    print("=" * 70)
    print(f"{'Metric':<25} {'Baseline (PyTorch)':<25} {'Convex (CVXPY)':<25}")
    print("-" * 70)
    print(f"{'Mean L1 Error':<25} {np.mean(baseline_results):.4f} ± {np.std(baseline_results):.4f}      "
          f"{np.mean(convex_results):.4f} ± {np.std(convex_results):.4f}")
    print(f"{'Median L1 Error':<25} {np.median(baseline_results):.4f}                  "
          f"{np.median(convex_results):.4f}")
    print(f"{'Mean Solve Time (s)':<25} {np.mean(baseline_times):.3f} ± {np.std(baseline_times):.3f}          "
          f"{np.mean(convex_times):.3f} ± {np.std(convex_times):.3f}")
    print("=" * 70)
    
    # Improvement
    improvement = (np.mean(baseline_results) - np.mean(convex_results)) / np.mean(baseline_results) * 100
    speedup = np.mean(baseline_times) / np.mean(convex_times)
    
    print(f"\nSummary:")
    if improvement > 0:
        print(f"  ✓ Convex solver is {improvement:.1f}% MORE accurate")
    else:
        print(f"  ✗ Convex solver is {-improvement:.1f}% LESS accurate")
    
    if speedup > 1:
        print(f"  ✓ Convex solver is {speedup:.2f}x FASTER")
    else:
        print(f"  ✗ Convex solver is {1/speedup:.2f}x SLOWER")
    
    print("\n✓ Comparison test PASSED")
    
    return {
        'baseline': {'l1': baseline_results, 'times': baseline_times},
        'convex': {'l1': convex_results, 'times': convex_times}
    }


def test_edge_cases():
    """Test edge cases."""
    print("\n" + "=" * 70)
    print("TEST 4: Edge Cases")
    print("=" * 70)
    
    # Test 1: Equal proportions
    print("\n[1/3] Equal proportions...")
    data = generate_synthetic_data(
        n_genes=50, n_types=3, n_bulk_samples=5,
        proportions=np.array([1/3, 1/3, 1/3]),
        mode="deterministic", seed=42
    )
    props, _ = deconvolve_shared_proportions(
        data.bulk, data.reference, data.cell_type_labels, lambda_=0.01
    )
    l1 = np.abs(props - data.true_proportions.mean(0)).sum()
    print(f"  L1 Error: {l1:.4f}")
    assert l1 < 0.3, f"Equal proportions test failed: {l1:.4f}"
    
    # Test 2: Skewed proportions
    print("\n[2/3] Skewed proportions...")
    data = generate_synthetic_data(
        n_genes=50, n_types=3, n_bulk_samples=5,
        proportions=np.array([0.7, 0.2, 0.1]),
        mode="deterministic", seed=42
    )
    props, _ = deconvolve_shared_proportions(
        data.bulk, data.reference, data.cell_type_labels, lambda_=0.01
    )
    l1 = np.abs(props - data.true_proportions.mean(0)).sum()
    print(f"  L1 Error: {l1:.4f}")
    assert l1 < 0.5, f"Skewed proportions test failed: {l1:.4f}"
    
    # Test 3: Many cell types
    print("\n[3/3] Many cell types (n=5)...")
    data = generate_synthetic_data(
        n_genes=100, n_types=5, n_bulk_samples=5,
        mode="deterministic", seed=42
    )
    props, _ = deconvolve_shared_proportions(
        data.bulk, data.reference, data.cell_type_labels, lambda_=0.01
    )
    l1 = np.abs(props - data.true_proportions.mean(0)).sum()
    print(f"  L1 Error: {l1:.4f}")
    assert l1 < 1.0, f"Many cell types test failed: {l1:.4f}"
    
    print("\n✓ Edge cases test PASSED")


def main():
    """Run all tests for task 1"""
    print("\n" + "=" * 70)
    print(" TASK 1: SHARED PROPORTIONS MODEL - TEST SUITE")
    print(" Due: January 23, 2026")
    print("=" * 70)
    
    try:
        # Run tests
        test_basic_functionality()
        test_multiple_runs()
        compare_with_baseline()
        test_edge_cases()
        
        # Final summary
        print("\n" + "=" * 70)
        print("ALL TESTS PASSED!")
        print("=" * 70)
        print("\nTask 1 Deliverables:")
        print("Implementation in solvers/convex_shared.py")
        print("Tests passing on synthetic data")
        print("Comparison table vs. baseline")
        print("=" * 70 + "\n")
        
        return 0
        
    except Exception as e:
        print(f"\nTEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    exit(main())

