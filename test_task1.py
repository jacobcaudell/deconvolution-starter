#!/usr/bin/env python3
"""
Test script for Task 1 (Jan 23): Shared Proportions Model

Goal: Run synthetic-data evaluation consistently via AlgorithmTester.
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from deconvolve import deconvolve
from solvers.convex_shared import deconvolve_shared_proportions
from tests.test_algorithms import AlgorithmTester


def _baseline(bulk, reference, cell_type_labels, **kwargs):
    props, loss = deconvolve(
        bulk,
        reference,
        cell_type_labels,
        norm="per_row",
        max_iters=3000,
        verbose=False,
    )
    return props, {"loss_history": loss, "method": "pytorch"}


def test_single_run(seed: int = 42):
    print("=" * 60)
    print("Task 1: Shared Proportions - single run")
    print("=" * 60)

    tester = AlgorithmTester(deconvolve_shared_proportions)
    t0 = time.time()
    res = tester.test_on_synthetic(seed=seed)
    dt = time.time() - t0

    print(f"L1 error:  {res['l1_error']:.4f}")
    print(f"pred:      {np.round(res['proportions'], 4)}")
    print(f"true:      {np.round(res['true_proportions'], 4)}")
    print(f"runtime:   {dt:.2f}s")

    assert res["l1_error"] < 0.5, f"L1 error too high: {res['l1_error']:.4f}"


def test_benchmark(n_runs: int = 10, seed: int = 42):
    print("\n" + "=" * 60)
    print(f"Task 1: Shared Proportions - benchmark (n={n_runs})")
    print("=" * 60)

    tester = AlgorithmTester(deconvolve_shared_proportions)
    bench = tester.benchmark(n_runs=n_runs, seed=seed)

    print(f"mean L1: {bench['mean_l1']:.4f} +/- {bench['std_l1']:.4f}")
    print(f"min L1:  {bench['min_l1']:.4f}")
    print(f"max L1:  {bench['max_l1']:.4f}")

    assert bench["mean_l1"] < 1.0, f"Mean L1 too high: {bench['mean_l1']:.4f}"
    return bench


def compare_with_baseline(n_runs: int = 10, seed: int = 42):
    print("\n" + "=" * 60)
    print(f"Task 1 vs baseline (n={n_runs})")
    print("=" * 60)

    tester_base = AlgorithmTester(_baseline)
    tester_cvx = AlgorithmTester(deconvolve_shared_proportions)

    base_l1, cvx_l1 = [], []
    base_t, cvx_t = [], []

    for i in range(n_runs):
        s = seed + i

        t0 = time.time()
        r0 = tester_base.test_on_synthetic(seed=s)
        base_t.append(time.time() - t0)
        base_l1.append(r0["l1_error"])

        t0 = time.time()
        r1 = tester_cvx.test_on_synthetic(seed=s)
        cvx_t.append(time.time() - t0)
        cvx_l1.append(r1["l1_error"])

        print(
            f"run {i+1}/{n_runs}: "
            f"baseline L1={base_l1[-1]:.4f} ({base_t[-1]:.2f}s), "
            f"convex L1={cvx_l1[-1]:.4f} ({cvx_t[-1]:.2f}s)"
        )

    print("\n" + "-" * 60)
    print(f"{'metric':<20} {'baseline (pytorch)':<20} {'convex (cvxpy)':<20}")
    print("-" * 60)
    print(
        f"{'mean L1':<20} "
        f"{np.mean(base_l1):.4f} +/- {np.std(base_l1):.4f}   "
        f"{np.mean(cvx_l1):.4f} +/- {np.std(cvx_l1):.4f}"
    )
    print(
        f"{'mean time (s)':<20} "
        f"{np.mean(base_t):.3f} +/- {np.std(base_t):.3f}   "
        f"{np.mean(cvx_t):.3f} +/- {np.std(cvx_t):.3f}"
    )

    return {
        "baseline": {"l1": base_l1, "times": base_t},
        "convex": {"l1": cvx_l1, "times": cvx_t},
    }


def main():
    test_single_run(seed=42)
    test_benchmark(n_runs=10, seed=42)
    compare_with_baseline(n_runs=10, seed=42)
    print("\nAll Task 1 tests complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

