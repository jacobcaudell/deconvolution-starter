# Cell Type Deconvolution Starter Kit

Estimate cell type proportions from bulk RNA-seq using single-cell references.

## Quick Start

```bash
pip install -r requirements.txt
pytest tests/test_synthetic.py -v  # Verify installation
```

```python
from deconvolve import deconvolve
from generate_data import generate_synthetic_data

data = generate_synthetic_data(n_types=3, mode="deterministic", seed=42)
proportions, loss = deconvolve(data.bulk, data.reference, data.cell_type_labels)
print(f"L1 Error: {abs(proportions - data.true_proportions.mean(0)).sum():.4f}")
```

## The Model

```
B ≈ A @ S,  where A[i,j] = scale[i] × p[type(j)] × W[i,j]
```

- `p` = proportions (softmax → sums to 1)
- `scale` = per-sample cellularity (softplus → positive)
- `W` = within-type cell weights (per-type softmax)

**Normalization:** `norm="per_row"` (default, robust) or `norm="global"` (works for GBM)

## Synthetic Data

```python
# Three modes
data = generate_synthetic_data(mode="deterministic")  # B = A @ S exactly
data = generate_synthetic_data(mode="stochastic")     # Poisson noise
data = generate_synthetic_data(mode="exact_cells")    # Specific cell combinations

# Adjust difficulty
data = generate_synthetic_data(type_separation=2.0)   # Easy (distinct types)
data = generate_synthetic_data(type_separation=0.1)   # Hard (overlapping types)
```

## Testing New Algorithms

```python
from tests.test_algorithms import AlgorithmTester

def my_algorithm(bulk, reference, cell_type_labels, **kwargs):
    # Your implementation...
    return proportions, {'info': 'metadata'}

tester = AlgorithmTester(my_algorithm)
result = tester.test_on_synthetic()           # Single test
benchmark = tester.benchmark(n_runs=10)       # Multiple runs
print(f"L1: {benchmark['mean_l1']:.4f} ± {benchmark['std_l1']:.4f}")
```

## Real Datasets

```bash
# Update Google Drive IDs in download_data.py, then:
python download_data.py --all
python test_all_datasets.py
```

| Dataset | per_row L1 | global L1 | Best |
|---------|------------|-----------|------|
| GBM | 0.15 | **0.13** | global |
| HNSCC | **0.68** | 1.21 | per_row |
| OV | **1.37** | 1.38 | per_row |
| SKCM | **0.84** | 1.01 | per_row |

## Files

| File | Description |
|------|-------------|
| `deconvolve.py` | PyTorch model (104 lines) |
| `generate_data.py` | Synthetic data generation |
| `tests/test_synthetic.py` | 7 tests on synthetic data |
| `tests/test_algorithms.py` | `AlgorithmTester` framework |
| `tests/test_real_datasets.py` | Real dataset tests |
| `download_data.py` | Data downloader |
| `run_experiments.py` | Run all experiments |

## Commands

```bash
pytest tests/ -v                      # Run all tests
pytest tests/test_synthetic.py -v     # Synthetic only (~12s)
python run_experiments.py             # Full experiment suite
```

## For Arnav

See **[TASKS_FOR_ARNAV.md](TASKS_FOR_ARNAV.md)** for:
- Three convex optimization formulations to implement
- Detailed math and variable definitions
- Implementation guidance with CVXPY code
- Deadlines: Jan 23, Jan 30, Feb 6
