"""Scoring statistics: the unbiased Chen et al. (2021) pass@k estimator and a
bootstrap-over-problems confidence interval.

These run on the CPU (in the aggregate stage) over the raw per-sample results,
NEVER as a running tally — the leaderboard is RECOMPUTED from raw at publish
time, and this module is the recompute kernel. numpy-only (no torch/scipy needed
for the hot path), so it imports and runs anywhere.

Definitions (LOCKED by the contract):
  * Headline = greedy temperature=0.0 pass@1 across the matrix.
  * pass@k for k in {5, 10} ONLY when n_samples >= k; REFUSE (raise) when n < k.
  * The pass@k estimator is the UNBIASED Chen et al. estimator, not the naive
    "any of k passed" which is biased upward for n != k.
  * Every aggregate carries a bootstrap-over-problems 95% CI.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np


# --------------------------------------------------------------------------- #
# pass@k — Chen et al. 2021, unbiased
# --------------------------------------------------------------------------- #
def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k for a single problem (Chen et al. 2021, "Codex" paper).

    Given ``n`` total generated samples for a problem of which ``c`` are correct,
    the probability that at least one of a randomly chosen subset of ``k``
    samples is correct is the unbiased estimator::

        pass@k = 1 - C(n - c, k) / C(n, k)

    which we evaluate in the numerically stable product form from the paper::

        pass@k = 1 - prod_{i = n-c+1}^{n} (1 - k / i)

    so we never materialize large binomial coefficients. Behaviour:

      * If ``c == 0`` -> 0.0 (no correct sample, no subset can contain one).
      * If ``n - c < k`` -> 1.0 (every size-k subset must include a correct
        sample, so the term product collapses; the loop range is empty and we
        return ``1 - 0 = 1.0``).
      * Requires ``k <= n`` (cannot draw k of n); raises ``ValueError`` otherwise,
        enforcing the contract's "REFUSE when n < k".

    Args:
        n: total number of samples generated for the problem (n >= 1).
        c: number of correct samples (0 <= c <= n).
        k: subset size to estimate pass@k for (1 <= k <= n).
    """
    if k < 1:
        raise ValueError(f"pass@k requires k >= 1, got k={k}")
    if n < 1:
        raise ValueError(f"pass@k requires n >= 1, got n={n}")
    if not (0 <= c <= n):
        raise ValueError(f"pass@k requires 0 <= c <= n, got c={c}, n={n}")
    if k > n:
        # Contract: REFUSE when n < k rather than silently returning a value.
        raise ValueError(
            f"pass@{k} is undefined for n={n} samples (need n >= k). "
            f"Generate at least k samples or drop this k."
        )
    if c == 0:
        return 0.0
    if n - c < k:
        return 1.0
    # Stable product form: 1 - prod_{i=n-c+1}^{n} (1 - k/i).
    prod = 1.0
    for i in range(n - c + 1, n + 1):
        prod *= 1.0 - k / i
    return 1.0 - prod


def estimate_pass_at_k(
    num_samples: List[int],
    num_correct: List[int],
    k: int,
) -> List[float]:
    """Per-problem unbiased pass@k for a list of problems.

    Args:
        num_samples: per-problem total sample counts ``n_i``.
        num_correct: per-problem correct counts ``c_i`` (same length / order).
        k: the k to estimate.

    Returns:
        A list of per-problem pass@k values (one float per problem), in the input
        order. The aggregate pass@k is ``mean`` of this list — but we return the
        per-problem vector (not the mean) because :func:`bootstrap_ci` resamples
        over PROBLEMS, so it needs the per-problem values, and the CLI/aggregate
        layer takes the mean for the headline number.

    Raises:
        ValueError: if the two lists differ in length, or if ANY problem has
            ``n_i < k`` (contract: REFUSE when n < k — we do not silently drop
            short problems, because that would bias the aggregate).
    """
    if len(num_samples) != len(num_correct):
        raise ValueError(
            f"num_samples and num_correct must be the same length; got "
            f"{len(num_samples)} and {len(num_correct)}."
        )
    short = [i for i, n in enumerate(num_samples) if n < k]
    if short:
        raise ValueError(
            f"pass@{k} refused: {len(short)} problem(s) have fewer than k "
            f"samples (first offending problem index: {short[0]}). Per the "
            f"contract, pass@k is only computed when every problem has n >= k."
        )
    return [pass_at_k(int(n), int(c), k) for n, c in zip(num_samples, num_correct)]


# --------------------------------------------------------------------------- #
# Bootstrap CI over problems
# --------------------------------------------------------------------------- #
def bootstrap_ci(
    per_problem_values: Sequence[float],
    iters: int = 10000,
    alpha: float = 0.05,
    seed: int = 1234,
) -> Tuple[float, float]:
    """Percentile bootstrap CI for the MEAN of a per-problem metric vector.

    Resamples the problems WITH REPLACEMENT ``iters`` times, takes the mean of
    each resample, and returns the ``[alpha/2, 1 - alpha/2]`` percentiles of the
    resampled-mean distribution. This is the standard bootstrap-over-problems CI
    the contract requires on every aggregate (pass@1, pass@k, any per-problem
    rate), and it quantifies the run-to-run variance that vLLM's non-bitwise-
    deterministic batched decode introduces — the reason SCORES (not tokens) are
    our reproducible quantity.

    Determinism: a fixed ``seed`` (default 1234 = run.seed) makes the CI exactly
    reproducible from the same per-problem vector, so re-publishing the
    leaderboard from the same raw results yields identical interval endpoints.

    Args:
        per_problem_values: one value per problem (e.g. per-problem pass@k, or
            0/1 greedy correctness for the pass@1 headline).
        iters: number of bootstrap resamples (default 10000).
        alpha: two-sided significance (default 0.05 -> 95% CI).
        seed: RNG seed for reproducibility.

    Returns:
        ``(lo, hi)`` percentile endpoints of the bootstrapped mean.

    Edge cases:
        * Empty input -> ``(nan, nan)`` (no problems to bootstrap; the caller
          surfaces this as "no data" rather than a misleading [0, 0]).
        * A single problem -> every resample mean equals that value, so the CI
          collapses to ``(v, v)`` — honestly reflecting that one problem carries
          no variance information.
    """
    vals = np.asarray(per_problem_values, dtype=np.float64)
    n = vals.shape[0]
    if n == 0:
        return (float("nan"), float("nan"))
    if iters < 1:
        raise ValueError(f"bootstrap_ci requires iters >= 1, got {iters}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"bootstrap_ci requires 0 < alpha < 1, got {alpha}")

    rng = np.random.default_rng(seed)
    # Vectorized: draw an (iters, n) matrix of indices, gather, mean over axis 1.
    idx = rng.integers(0, n, size=(iters, n))
    means = vals[idx].mean(axis=1)
    lo = float(np.percentile(means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(means, 100.0 * (1.0 - alpha / 2.0)))
    return (lo, hi)
