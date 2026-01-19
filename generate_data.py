"""Synthetic data generation for deconvolution experiments."""

import numpy as np
from dataclasses import dataclass
from typing import Literal, Optional


@dataclass
class SyntheticData:
    """Container for generated data."""
    bulk: np.ndarray              # (n_samples, n_genes)
    reference: np.ndarray         # (n_cells, n_genes)
    cell_type_labels: list[int]   # type for each cell
    true_proportions: np.ndarray  # (n_samples, n_types)
    signature: np.ndarray         # (n_types, n_genes) mean per type
    
    @property
    def n_types(self) -> int:
        return max(self.cell_type_labels) + 1
    
    @property
    def cell_types(self) -> list[str]:
        return [f"Type_{i}" for i in range(self.n_types)]


def generate_synthetic_data(
    n_genes: int = 100,
    n_types: int = 3,
    n_ref_cells: int = 500,
    n_bulk_samples: int = 10,
    n_cells_per_bulk: int = 500,
    mode: Literal["stochastic", "deterministic", "exact_cells"] = "stochastic",
    proportions: Optional[np.ndarray] = None,
    type_separation: float = 1.0,
    noise_level: float = 0.3,
    seed: Optional[int] = None,
) -> SyntheticData:
    """
    Generate synthetic bulk + reference data with known ground truth.
    
    Args:
        n_genes, n_types, n_ref_cells: reference dimensions
        n_bulk_samples, n_cells_per_bulk: bulk dimensions
        mode: "stochastic" (sample cells), "deterministic" (B = p @ sig), or "exact_cells"
        proportions: custom proportions, or None for random Dirichlet
        type_separation: how distinct cell types are (higher = easier)
        noise_level: per-cell expression noise
        seed: random seed
    """
    rng = np.random.default_rng(seed)
    
    # Generate signature: each type high in different genes
    sig = np.zeros((n_types, n_genes))
    gptype = n_genes // n_types
    for t in range(n_types):
        sig[t] = rng.exponential(0.1, n_genes)
        sig[t, t*gptype:(t+1)*gptype] += type_separation * rng.exponential(1.0, gptype)
    
    # Generate reference cells
    cells_per_type = [n_ref_cells // n_types] * n_types
    cells_per_type[-1] += n_ref_cells - sum(cells_per_type)
    
    ref, labels = [], []
    for t in range(n_types):
        cells = sig[t] + noise_level * rng.exponential(0.5, (cells_per_type[t], n_genes))
        ref.append(np.abs(cells))
        labels.extend([t] * cells_per_type[t])
    ref = np.vstack(ref)
    
    # Generate proportions
    if proportions is None:
        proportions = rng.dirichlet([1.0] * n_types, size=n_bulk_samples)
    elif proportions.ndim == 1:
        proportions = np.tile(proportions, (n_bulk_samples, 1))
    proportions = proportions / proportions.sum(axis=1, keepdims=True)
    
    # Generate bulk
    if mode == "deterministic":
        bulk = n_cells_per_bulk * proportions @ sig
    elif mode == "exact_cells":
        # Sample specific cells for each bulk (with replacement if needed)
        by_type = {t: [i for i, l in enumerate(labels) if l == t] for t in range(n_types)}
        bulk = np.zeros((n_bulk_samples, n_genes))
        for i in range(n_bulk_samples):
            counts = rng.multinomial(n_cells_per_bulk, proportions[i])
            for t in range(n_types):
                if counts[t] > 0:
                    # Use replacement if counts exceed population
                    replace = counts[t] > len(by_type[t])
                    idx = rng.choice(by_type[t], counts[t], replace=replace)
                    bulk[i] += ref[idx].sum(0)
    else:  # stochastic
        by_type = {t: [i for i, l in enumerate(labels) if l == t] for t in range(n_types)}
        bulk = np.zeros((n_bulk_samples, n_genes))
        for i in range(n_bulk_samples):
            counts = rng.multinomial(n_cells_per_bulk, proportions[i])
            for t in range(n_types):
                if counts[t] > 0:
                    idx = rng.choice(by_type[t], counts[t], replace=True)
                    bulk[i] += ref[idx].sum(0)
    
    return SyntheticData(bulk, ref, labels, proportions, sig)


def generate_bulk_exact_cells(ref: np.ndarray, labels: list[int], 
                               cell_indices: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
    """Generate bulk by summing exact specified cells. Returns (bulk, proportions)."""
    n_types = max(labels) + 1
    bulk = np.array([ref[idx].sum(0) for idx in cell_indices])
    props = np.array([[sum(labels[i] == t for i in idx) for t in range(n_types)] for idx in cell_indices])
    return bulk, props / props.sum(axis=1, keepdims=True)
