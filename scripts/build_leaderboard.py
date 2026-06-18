#!/usr/bin/env python
"""Login-node thin wrapper that RECOMPUTES the aggregate leaderboard from raw.

Usage:
    python scripts/build_leaderboard.py --config configs/default.yaml \\
        [--out PATH] [--results-dir DIR] [--dry-run]

Why this exists
---------------
LOCKED DECISION: the benchforge-leaderboard dataset is RECOMPUTED from the
per-sample results at publish time — it is NEVER a hand-maintained tally and the
Gradio Space NEVER edits it. This script is the single, auditable entry point that
re-derives `leaderboard.parquet` (one row per model x benchmark) so the Space's
`load_dataset()` always reflects a deterministic recomputation of the raw
per-sample artifacts:

  * pass@1 headline from greedy temperature=0.0 samples (Chen et al. unbiased estimator),
  * pass@k for k in {5, 10} ONLY where n_samples >= k (REFUSE when n < k),
  * a bootstrap-over-problems 95% CI on every aggregate.

It is a THIN wrapper over benchforge.aggregate.aggregate(cfg, dry_run, force) (the
core implementation owns the math via benchforge.metrics: pass_at_k /
estimate_pass_at_k / bootstrap_ci, and owns the output paths derived from cfg). This
file deliberately holds NO statistics and NO path logic of its own — it only resolves
the config (env-interpolated + ~/.benchforge.env folded in), calls the library, and
echoes where the recomputed publish layout (including leaderboard.parquet) landed so
the publish step can upload it. Run on a LOGIN/STAGING node (all I/O is local scratch
reads + local parquet writes; the upload itself is `python -m benchforge.cli publish`).
"""
import argparse
import os
import sys


def _add_repo_to_path():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    return repo_root


def main():
    ap = argparse.ArgumentParser(
        description="Recompute the benchforge leaderboard parquet from per-sample results (thin wrapper over benchforge.aggregate).",
    )
    ap.add_argument("--config", default="configs/default.yaml",
                    help="config yaml (env-interpolated, deep-merged onto default.yaml)")
    ap.add_argument("--dry-run", action="store_true",
                    help="recompute aggregates in-memory and report them WITHOUT writing Parquet "
                         "(metric math is pure-Python, so this works off-cluster)")
    ap.add_argument("--force", action="store_true",
                    help="overwrite an existing publish layout instead of skipping")
    args = ap.parse_args()

    _add_repo_to_path()

    # Import lazily so --help works even before the venv has benchforge installed,
    # and so a missing core module yields a precise, actionable error.
    try:
        from benchforge.config import load_config, apply_env_overrides, cfg_get
        from benchforge.aggregate import aggregate as bf_aggregate
        from benchforge.manifest import run_dir
    except Exception as e:  # pragma: no cover - environment / packaging issue
        sys.stderr.write(
            "build_leaderboard.py: cannot import benchforge.* "
            f"({type(e).__name__}: {e}).\n"
            "  Activate the env first:  source scripts/activate_env.sh\n"
        )
        sys.exit(2)

    cfg = apply_env_overrides(load_config(args.config))
    rd = run_dir(cfg)
    namespace = cfg_get(cfg, "publish.namespace", "D4vidHuang")
    leaderboard_repo = cfg_get(cfg, "publish.leaderboard_repo", f"{namespace}/benchforge-leaderboard")
    score_dir = os.path.join(str(rd), "score")
    out_layout = os.path.join(str(rd), "publish", "benchforge-leaderboard")

    print(f"[build_leaderboard] run_dir        = {rd}")
    print(f"[build_leaderboard] raw results in = {score_dir}")
    print(f"[build_leaderboard] publish layout = {out_layout}")
    print(f"[build_leaderboard] target repo    = {leaderboard_repo} (RECOMPUTED from raw, never a tally)")

    if not os.path.isdir(score_dir):
        sys.stderr.write(
            f"build_leaderboard.py: per-sample results dir not found: {score_dir}\n"
            "  Run the score stage first:  python -m benchforge.cli score --config "
            f"{args.config}\n"
        )
        sys.exit(3)

    # Single, auditable entry point. benchforge.aggregate.aggregate owns BOTH the
    # statistics (pass@1 + pass@k where n>=k via the Chen et al. estimator, bootstrap
    # 95% CIs) AND the cfg-derived output paths; it writes the publish-ready Parquet
    # layout (including the one-row-per model x benchmark leaderboard). dry_run keeps
    # everything in-memory so the numbers can be sanity-checked off-cluster.
    summary = bf_aggregate(cfg, dry_run=args.dry_run, force=args.force)

    if args.dry_run:
        print("[build_leaderboard] --dry-run: computed in-memory, nothing written.")
    print(f"[build_leaderboard] aggregate summary: {summary}")
    if not args.dry_run:
        print("[build_leaderboard] next: python -m benchforge.cli publish --config "
              f"{args.config}   # uploads the publish/ layout to {namespace}/* from a login node")


if __name__ == "__main__":
    main()
