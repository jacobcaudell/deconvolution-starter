"""Tests on synthetic/toy data."""

import pytest
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from deconvolve import deconvolve
from generate_data import generate_synthetic_data


class TestSyntheticData:
    """Test deconvolution on synthetic data."""
    
    def test_deterministic_mode(self):
        """Test deterministic mode (exact ground truth)."""
        data = generate_synthetic_data(
            n_genes=100, n_types=3, n_bulk_samples=10,
            mode="deterministic", seed=42
        )
        props, loss = deconvolve(
            data.bulk, data.reference, data.cell_type_labels,
            norm="per_row", max_iters=3000, verbose=False
        )
        true = data.true_proportions.mean(0)
        l1_error = np.abs(props - true).sum()
        assert l1_error < 0.15, f"L1 error too high: {l1_error:.4f}"
    
    def test_stochastic_mode(self):
        """Test stochastic mode (noisy data)."""
        data = generate_synthetic_data(
            n_genes=100, n_types=3, n_bulk_samples=10,
            mode="stochastic", seed=42
        )
        props, loss = deconvolve(
            data.bulk, data.reference, data.cell_type_labels,
            norm="per_row", max_iters=3000, verbose=False
        )
        true = data.true_proportions.mean(0)
        l1_error = np.abs(props - true).sum()
        assert l1_error < 0.3, f"L1 error too high: {l1_error:.4f}"
    
    def test_exact_cells_mode(self):
        """Test exact cells mode."""
        data = generate_synthetic_data(
            n_genes=100, n_types=3, n_bulk_samples=5,
            mode="exact_cells", seed=42
        )
        props, loss = deconvolve(
            data.bulk, data.reference, data.cell_type_labels,
            norm="per_row", max_iters=3000, verbose=False
        )
        true = data.true_proportions.mean(0)
        l1_error = np.abs(props - true).sum()
        assert l1_error < 0.2, f"L1 error too high: {l1_error:.4f}"
    
    def test_global_normalization(self):
        """Test global normalization mode."""
        data = generate_synthetic_data(
            n_genes=100, n_types=3, n_bulk_samples=10,
            mode="deterministic", seed=42
        )
        props, loss = deconvolve(
            data.bulk, data.reference, data.cell_type_labels,
            norm="global", max_iters=3000, verbose=False
        )
        true = data.true_proportions.mean(0)
        l1_error = np.abs(props - true).sum()
        assert l1_error < 0.15, f"L1 error too high: {l1_error:.4f}"
    
    def test_convergence(self):
        """Test that optimization converges."""
        data = generate_synthetic_data(
            n_genes=50, n_types=2, n_bulk_samples=5,
            mode="deterministic", seed=42
        )
        props, loss = deconvolve(
            data.bulk, data.reference, data.cell_type_labels,
            norm="per_row", max_iters=1000, tol=1e-6, verbose=False
        )
        assert loss[0] > loss[-1], "Loss should decrease"
        assert loss[-1] < 10.0, f"Final loss too high: {loss[-1]:.4f}"
    
    def test_proportions_sum_to_one(self):
        """Test that predicted proportions sum to 1."""
        data = generate_synthetic_data(
            n_genes=50, n_types=3, n_bulk_samples=5,
            mode="deterministic", seed=42
        )
        props, _ = deconvolve(
            data.bulk, data.reference, data.cell_type_labels,
            norm="per_row", max_iters=1000, verbose=False
        )
        assert np.allclose(props.sum(), 1.0, atol=1e-5)
    
    def test_proportions_non_negative(self):
        """Test that predicted proportions are non-negative."""
        data = generate_synthetic_data(
            n_genes=50, n_types=3, n_bulk_samples=5,
            mode="deterministic", seed=42
        )
        props, _ = deconvolve(
            data.bulk, data.reference, data.cell_type_labels,
            norm="per_row", max_iters=1000, verbose=False
        )
        assert np.all(props >= 0), "Proportions should be non-negative"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
