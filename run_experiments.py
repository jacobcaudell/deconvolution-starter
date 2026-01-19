#!/usr/bin/env python3
"""Run comprehensive experiments on synthetic data."""

import numpy as np
import json
from datetime import datetime

from deconvolve import deconvolve
from generate_data import generate_synthetic_data


def run_synthetic_experiments():
    """Run experiments on synthetic data."""
    print("="*70)
    print("SYNTHETIC DATA EXPERIMENTS")
    print("="*70)
    
    results = {}
    for mode in ['deterministic', 'stochastic', 'exact_cells']:
        results[mode] = {}
        for norm in ['per_row', 'global']:
            print(f"\n{mode} + {norm}...")
            data = generate_synthetic_data(n_genes=100, n_types=3, n_bulk_samples=10, mode=mode, seed=42)
            props, loss = deconvolve(data.bulk, data.reference, data.cell_type_labels, norm=norm, max_iters=3000, verbose=False)
            true = data.true_proportions.mean(0)
            l1_error = np.abs(props - true).sum()
            results[mode][norm] = {'l1_error': float(l1_error), 'final_loss': float(loss[-1]), 'n_iterations': len(loss)}
            print(f"  L1: {l1_error:.4f}, Loss: {loss[-1]:.4f}, Iters: {len(loss)}")
    return results


def main():
    """Run all experiments and save results."""
    print("="*70)
    print("DECONVOLUTION EXPERIMENTS")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*70)
    
    synthetic_results = run_synthetic_experiments()
    
    all_results = {'synthetic': synthetic_results, 'timestamp': datetime.now().isoformat()}
    
    output_file = 'experiment_results.json'
    with open(output_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\n✓ Results saved to {output_file}")


if __name__ == '__main__':
    main()
