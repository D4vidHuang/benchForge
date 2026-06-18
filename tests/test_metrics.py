"""Unit tests for the Chen et al. (2021) pass@k estimator + bootstrap CI.

These are pure-CPU, numpy-only, and run anywhere (laptop / login node / CI) — the
same property the aggregate recompute kernel relies on. They lock the contract's
two non-negotiables: the estimator is the UNBIASED one (not "any-of-k"), and
pass@k is REFUSED (raises) when any problem has fewer than k samples.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from benchforge.metrics import bootstrap_ci, estimate_pass_at_k, pass_at_k


# --------------------------------------------------------------------------- #
# pass_at_k — single-problem unbiased estimator
# --------------------------------------------------------------------------- #
def test_pass_at_k_endpoints():
    # No correct sample -> 0; all correct -> 1, for any k <= n.
    assert pass_at_k(5, 0, 1) == 0.0
    assert pass_at_k(5, 0, 5) == 0.0
    assert pass_at_k(5, 5, 1) == 1.0
    assert pass_at_k(10, 10, 10) == 1.0


def test_pass_at_k_known_closed_form():
    # 1 - C(n-c, k) / C(n, k). For n=2, c=1, k=1: 1 - C(1,1)/C(2,1) = 0.5.
    assert math.isclose(pass_at_k(2, 1, 1), 0.5, abs_tol=1e-12)
    # n=4, c=1, k=2: 1 - C(3,2)/C(4,2) = 1 - 3/6 = 0.5.
    assert math.isclose(pass_at_k(4, 1, 2), 0.5, abs_tol=1e-12)
    # n=5, c=2, k=1: simply c/n = 0.4.
    assert math.isclose(pass_at_k(5, 2, 1), 0.4, abs_tol=1e-12)


def test_pass_at_k_collapses_to_one_when_failures_below_k():
    # If n - c < k then every size-k subset must contain a correct sample -> 1.0.
    assert pass_at_k(5, 4, 2) == 1.0  # n-c = 1 < k = 2


def test_pass_at_k_monotone_nondecreasing_in_k():
    # For fixed (n, c), pass@k is NON-DECREASING as k grows: drawing more samples
    # can only raise the chance of hitting a correct one. e.g. pass@1=0.3 -> pass@2=0.533.
    vals = [pass_at_k(10, 3, k) for k in range(1, 11)]
    for earlier, later in zip(vals, vals[1:]):
        assert later + 1e-12 >= earlier
    assert math.isclose(vals[0], 0.3, abs_tol=1e-12)  # pass@1 == c/n


def test_pass_at_k_refuses_when_k_gt_n():
    # Contract: REFUSE (raise) rather than silently return when n < k.
    with pytest.raises(ValueError):
        pass_at_k(3, 1, 5)


def test_pass_at_k_validates_inputs():
    with pytest.raises(ValueError):
        pass_at_k(5, 6, 1)  # c > n
    with pytest.raises(ValueError):
        pass_at_k(0, 0, 1)  # n < 1
    with pytest.raises(ValueError):
        pass_at_k(5, 1, 0)  # k < 1


# --------------------------------------------------------------------------- #
# estimate_pass_at_k — per-problem vector
# --------------------------------------------------------------------------- #
def test_estimate_pass_at_k_vector():
    out = estimate_pass_at_k([2, 2], [1, 2], 1)
    assert out == [0.5, 1.0]


def test_estimate_pass_at_k_refuses_short_problems():
    # Any problem with n < k -> refuse the whole aggregate (no silent dropping).
    with pytest.raises(ValueError):
        estimate_pass_at_k([10, 3], [1, 1], 5)


def test_estimate_pass_at_k_length_mismatch():
    with pytest.raises(ValueError):
        estimate_pass_at_k([5, 5], [1], 1)


# --------------------------------------------------------------------------- #
# bootstrap_ci — over-problems percentile CI
# --------------------------------------------------------------------------- #
def test_bootstrap_ci_brackets_mean():
    vals = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0]  # mean = 0.5
    lo, hi = bootstrap_ci(vals, iters=3000, seed=1)
    assert 0.0 <= lo <= 0.5 <= hi <= 1.0


def test_bootstrap_ci_is_seed_deterministic():
    vals = [0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0]
    a = bootstrap_ci(vals, iters=2000, seed=42)
    b = bootstrap_ci(vals, iters=2000, seed=42)
    assert a == b
    # A different seed should (almost surely) move the endpoints.
    c = bootstrap_ci(vals, iters=2000, seed=43)
    assert a != c or len(set(vals)) == 1


def test_bootstrap_ci_single_problem_collapses():
    lo, hi = bootstrap_ci([0.7], iters=500, seed=1)
    assert lo == hi == 0.7


def test_bootstrap_ci_empty_is_nan():
    lo, hi = bootstrap_ci([], iters=500, seed=1)
    assert math.isnan(lo) and math.isnan(hi)
