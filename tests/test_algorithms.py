"""Test framework for new convex/sharper algorithms."""

import pytest
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from deconvolve import deconvolve
from generate_data import generate_synthetic_data


class AlgorithmTester:
    """Base class for testing new deconvolution algorithms."""
    
    def __init__(self, algorithm_func):
        """
        Args:
            algorithm_func: Function(bulk, reference, cell_type_labels, **kwargs)
                          -> (proportions, metadata_dict)
        """
        self.algorithm = algorithm_func
    
    def test_on_synthetic(self, mode="deterministic", seed=42):
        """Test algorithm on synthetic data."""
        data = generate_synthetic_data(
            n_genes=100, n_types=3, n_bulk_samples=10,
            mode=mode, seed=seed
        )
        props, metadata = self.algorithm(data.bulk, data.reference, data.cell_type_labels)
        true = data.true_proportions.mean(0)
        l1_error = np.abs(props - true).sum()
        return {'l1_error': l1_error, 'proportions': props, 'true_proportions': true, 'metadata': metadata}
    
    def test_on_toy(self, n_types=3, n_genes=50, seed=42):
        """Test algorithm on simple toy data."""
        data = generate_synthetic_data(
            n_genes=n_genes, n_types=n_types, n_bulk_samples=5,
            mode="deterministic", seed=seed
        )
        props, metadata = self.algorithm(data.bulk, data.reference, data.cell_type_labels)
        true = data.true_proportions.mean(0)
        l1_error = np.abs(props - true).sum()
        return {'l1_error': l1_error, 'proportions': props, 'true_proportions': true, 'metadata': metadata}
    
    def benchmark(self, n_runs=10, seed=42):
        """Run multiple tests and compute statistics."""
        results = [self.test_on_synthetic(seed=seed + i)['l1_error'] for i in range(n_runs)]
        return {
            'mean_l1': np.mean(results), 'std_l1': np.std(results),
            'min_l1': np.min(results), 'max_l1': np.max(results), 'all_errors': results
        }


def test_baseline_algorithm():
    """Test the baseline PyTorch algorithm as reference."""
    def baseline(bulk, reference, cell_type_labels, **kwargs):
        props, loss = deconvolve(bulk, reference, cell_type_labels, norm="per_row", max_iters=3000, verbose=False)
        return props, {'loss_history': loss}
    
    tester = AlgorithmTester(baseline)
    result = tester.test_on_synthetic()
    assert result['l1_error'] < 0.2, f"Baseline L1 too high: {result['l1_error']:.4f}"
    
    benchmark = tester.benchmark(n_runs=5)
    print(f"\nBaseline: Mean L1 = {benchmark['mean_l1']:.4f} ± {benchmark['std_l1']:.4f}")


def example_nnls_algorithm(bulk, reference, cell_type_labels, **kwargs):
    """Example NNLS algorithm for testing the framework."""
    from scipy.optimize import nnls
    n_types = max(cell_type_labels) + 1
    signature = np.array([
        reference[[i for i, t in enumerate(cell_type_labels) if t == typ]].mean(0)
        for typ in range(n_types)
    ])
    props_list = []
    for b in bulk:
        x, _ = nnls(signature.T, b)
        x = x / x.sum() if x.sum() > 0 else np.ones(n_types) / n_types
        props_list.append(x)
    return np.array(props_list).mean(0), {'algorithm': 'nnls'}


def test_example_nnls():
    """Test example NNLS algorithm."""
    tester = AlgorithmTester(example_nnls_algorithm)
    result = tester.test_on_synthetic()
    print(f"\nNNLS Example: L1 = {result['l1_error']:.4f}")
    assert result['l1_error'] < 1.0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
