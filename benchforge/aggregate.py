"""Recompute pass@k + bootstrap CI FROM RAW results; emit per-sample + leaderboard Parquet."""

from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from benchforge.config import cfg_get
from benchforge.manifest import ShardEntry, read_manifest, run_dir
from benchforge.metrics import bootstrap_ci, estimate_pass_at_k, pass_at_k
from benchforge.utils import atomic_write_text, ensure_dir, now_iso, read_jsonl

# ---------------------------------------------------------------------------
# Aggregation contract
# ---------------------------------------------------------------------------
# The leaderboard is RECOMPUTED FROM RAW per-sample results at publish time, NEVER a
# running tally. This module:
#   1. reads every score/<id>/results.jsonl,
#   2. groups by (benchmark, model, scenario, problem),
#   3. headline = greedy temp=0.0 pass@1; pass@k (k in {5,10}) ONLY where n>=k via the
#      unbiased Chen et al. estimator (REFUSE otherwise -> emit null, not a guess),
#   4. bootstrap-over-problems 95% CI on every aggregate,
#   5. sets livecodebench contamination_flag from the per-model date window,
#   6. writes the per-sample Parquet in Hive layout
#         data/benchmark=<b>/model=<org__model>/part-*.parquet
#      + an aggregate leaderboard.parquet (one row per model x benchmark) + manifest.json.
#
# pyarrow is LAZY-IMPORTED (only needed at aggregate/publish). All metric math uses the
# core metrics.* APIs so the numbers match the published recompute exactly.
# ---------------------------------------------------------------------------


def _publish_dir(cfg: dict) -> Path:
    return ensure_dir(run_dir(cfg) / "publish")


def _model_dir_token(model_id: str) -> str:
    """org/model -> org__model (HF Hive partition value; '/' is illegal in a path key)."""
    return model_id.replace("/", "__")


def _iter_result_rows(cfg: dict):
    """Yield every per-sample result row across all score shards, tagged with model/scenario.

    Joins each result row to its score shard (via shard_id in the row, falling back to
    the manifest) so the row carries model_id + scenario + sampling_profile for grouping.
    """
    manifest_path = run_dir(cfg) / "shards" / "manifest.jsonl"
    entries = {e.shard_id: e for e in read_manifest(manifest_path)}
    score_root = run_dir(cfg) / "score"
    if not score_root.exists():
        return
    for shard_dir in sorted(score_root.iterdir()):
        results = shard_dir / "results.jsonl"
        if not results.exists():
            continue
        for row in read_jsonl(results):
            sid = row.get("shard_id")
            entry = entries.get(sid)
            if entry is not None:
                row.setdefault("model_id", entry.model_id)
                row.setdefault("benchmark", entry.benchmark)
                row.setdefault("scenario", entry.scenario)
                row.setdefault("sampling_profile", entry.sampling_profile)
                row.setdefault("model_revision", entry.model_revision)
                row.setdefault("benchmark_version", entry.benchmark_version)
            yield row


def _group_per_problem(rows) -> Dict[Tuple, Dict[str, List[int]]]:
    """Group rows into per-(cell, problem) (n_attempts, n_correct) tallies.

    cell key = (benchmark, model_id, scenario, sampling_profile).
    Returns: cell -> {problem_id -> [n, c]} where n is attempts and c is # passed.
    Sampled profiles contribute multiple completions per problem (n>1); greedy n==1.
    """
    grouped: Dict[Tuple, Dict[str, List[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for row in rows:
        cell = (
            row.get("benchmark"),
            row.get("model_id"),
            row.get("scenario"),
            row.get("sampling_profile"),
        )
        problem = row.get("task_id") or row.get("problem_id")
        if problem is None:
            continue
        tally = grouped[cell][problem]
        tally[0] += 1
        if bool(row.get("passed")):
            tally[1] += 1
    return grouped


def _contamination_flag(cfg: dict, model_id: str, benchmark: str) -> Optional[bool]:
    """LiveCodeBench contamination flag from the per-model date window.

    Only meaningful for livecodebench. A problem released before the model's training
    cutoff is potentially contaminated. We surface a CELL-level flag = True if the
    configured per-model date window indicates overlap, else False; None for other
    benchmarks. The precise window comparison is config-driven:
      benchmarks_config.livecodebench.date_window == "per-model" + a per-model cutoff
      map (model_date_windows.<model_id>) -> {start, end, model_cutoff}.
    """
    if benchmark != "livecodebench":
        return None
    windows = cfg_get(cfg, "model_date_windows", {}) or {}
    win = windows.get(model_id)
    if not win:
        # No window configured: cannot certify clean -> flag as unknown/True (conservative).
        return True
    # If the benchmark release window starts before the model's training cutoff, some
    # problems may be contaminated.
    start = win.get("start")
    cutoff = win.get("model_cutoff")
    if start is None or cutoff is None:
        return True
    return str(start) < str(cutoff)


def _aggregate_cell(
    cfg: dict, cell: Tuple, per_problem: Dict[str, List[int]]
) -> dict:
    """Compute the leaderboard row for one (benchmark, model, scenario, profile) cell.

    pass@1 headline (greedy), pass@k for k in run.pass_at_k_values (default {5,10}) ONLY
    when every problem has n>=k (else null + a reason), and a bootstrap 95% CI over the
    per-problem pass@1 values.
    """
    benchmark, model_id, scenario, profile = cell
    problems = sorted(per_problem.keys())
    num_samples = [per_problem[p][0] for p in problems]
    num_correct = [per_problem[p][1] for p in problems]
    n_problems = len(problems)

    # pass@1 per problem (unbiased estimator collapses to c/n at k=1).
    per_problem_pass1 = estimate_pass_at_k(num_samples, num_correct, 1) if n_problems else []
    pass1 = sum(per_problem_pass1) / n_problems if n_problems else 0.0

    ci_iters = int(cfg_get(cfg, "stats.bootstrap_iters", 10000))
    ci_alpha = float(cfg_get(cfg, "stats.bootstrap_alpha", 0.05))
    ci_seed = int(cfg_get(cfg, "run.seed", 1234))
    ci_low, ci_high = (
        bootstrap_ci(per_problem_pass1, iters=ci_iters, alpha=ci_alpha, seed=ci_seed)
        if n_problems
        else (0.0, 0.0)
    )

    row: dict = {
        "benchmark": benchmark,
        "benchmark_version": None,  # filled from manifest below by caller if available
        "model": model_id,
        "model_org": (model_id.split("/")[0] if model_id and "/" in model_id else None),
        "scenario": scenario,
        "sampling_profile": profile,
        "n_problems": n_problems,
        "total_samples": sum(num_samples),
        "pass_at_1": round(pass1, 6),
        "pass_at_1_ci_low": round(ci_low, 6),
        "pass_at_1_ci_high": round(ci_high, 6),
        "ci_alpha": ci_alpha,
        "ci_iters": ci_iters,
        "contamination_flag": _contamination_flag(cfg, model_id, benchmark),
        "computed_at": now_iso(),
    }

    # pass@k for the configured ks, REFUSING (null) where n<k for ANY problem.
    k_values = cfg_get(cfg, "stats.pass_at_k_values", [5, 10]) or [5, 10]
    for k in k_values:
        field = f"pass_at_{k}"
        if n_problems and all(n >= k for n in num_samples):
            per_problem_k = estimate_pass_at_k(num_samples, num_correct, k)
            row[field] = round(sum(per_problem_k) / n_problems, 6)
            klow, khigh = bootstrap_ci(per_problem_k, iters=ci_iters, alpha=ci_alpha, seed=ci_seed)
            row[f"{field}_ci_low"] = round(klow, 6)
            row[f"{field}_ci_high"] = round(khigh, 6)
            row[f"{field}_refused"] = False
        else:
            row[field] = None
            row[f"{field}_ci_low"] = None
            row[f"{field}_ci_high"] = None
            # Honest about WHY a k is absent: n<k somewhere (greedy profile has n=1).
            row[f"{field}_refused"] = True
    return row


def aggregate(cfg: dict, dry_run: bool = False, force: bool = False) -> dict:
    """Recompute all aggregates from raw results and emit the publish-ready Parquet layout.

    Returns a summary dict (cells, problems, output paths). With dry_run=True, computes
    the aggregates in-memory and returns them WITHOUT writing Parquet (useful to sanity
    check numbers off-cluster, since metric math is pure-Python and needs no GPU).
    """
    rows = list(_iter_result_rows(cfg))
    grouped = _group_per_problem(rows)

    # Attach benchmark_version per cell from the manifest (first matching shard).
    manifest_path = run_dir(cfg) / "shards" / "manifest.jsonl"
    bench_version: Dict[Tuple[str, str], str] = {}
    for e in read_manifest(manifest_path):
        bench_version[(e.benchmark, e.model_id)] = e.benchmark_version

    leaderboard_rows: List[dict] = []
    for cell, per_problem in sorted(grouped.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        agg = _aggregate_cell(cfg, cell, per_problem)
        bv = bench_version.get((cell[0], cell[1]))
        if bv is not None:
            agg["benchmark_version"] = bv
        leaderboard_rows.append(agg)

    summary = {
        "n_result_rows": len(rows),
        "n_cells": len(grouped),
        "n_leaderboard_rows": len(leaderboard_rows),
        "computed_at": now_iso(),
    }

    if dry_run:
        summary["status"] = "dry-run"
        summary["leaderboard_rows"] = leaderboard_rows
        return summary

    pub = _publish_dir(cfg)
    results_root = ensure_dir(pub / "benchforge-results" / "data")
    lb_root = ensure_dir(pub / "benchforge-leaderboard")

    # 1) Per-sample Parquet in Hive layout.
    written_parts = _write_per_sample_parquet(rows, results_root)

    # 2) Aggregate leaderboard.parquet (one row per cell).
    lb_path = lb_root / "leaderboard.parquet"
    _write_table(leaderboard_rows, lb_path)

    # 3) manifest.json describing what was emitted (auditable recompute provenance).
    manifest = {
        "run_name": cfg_get(cfg, "run.name", "benchforge_v1"),
        "computed_at": now_iso(),
        "n_result_rows": len(rows),
        "n_cells": len(grouped),
        "leaderboard_parquet": str(lb_path),
        "per_sample_parts": written_parts,
        "pass_at_k_values": cfg_get(cfg, "stats.pass_at_k_values", [5, 10]),
        "bootstrap": {
            "iters": int(cfg_get(cfg, "stats.bootstrap_iters", 10000)),
            "alpha": float(cfg_get(cfg, "stats.bootstrap_alpha", 0.05)),
            "seed": int(cfg_get(cfg, "run.seed", 1234)),
        },
        "recomputed_from_raw": True,
    }
    atomic_write_text(pub / "manifest.json", json.dumps(manifest, indent=2, sort_keys=True))

    summary.update(
        {
            "status": "done",
            "leaderboard_parquet": str(lb_path),
            "per_sample_parts": written_parts,
            "manifest": str(pub / "manifest.json"),
        }
    )
    return summary


def _write_per_sample_parquet(rows: List[dict], results_root: Path) -> List[str]:
    """Write per-sample rows into data/benchmark=<b>/model=<org__model>/part-0000.parquet.

    Groups rows by (benchmark, model) and writes one part file per partition. LAZY-IMPORTS
    pyarrow. Returns the list of written part-file paths.
    """
    partitions: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    for row in rows:
        b = row.get("benchmark") or "unknown"
        m = row.get("model_id") or "unknown"
        partitions[(b, m)].append(row)

    written: List[str] = []
    for (b, m), part_rows in sorted(partitions.items()):
        pdir = ensure_dir(results_root / f"benchmark={b}" / f"model={_model_dir_token(m)}")
        part_path = pdir / "part-0000.parquet"
        _write_table(part_rows, part_path)
        written.append(str(part_path))
    return written


def _write_table(rows: List[dict], path: Path) -> None:
    """Write a list of homogeneous-ish dicts to a Parquet file (lazy pyarrow).

    Normalizes the row dicts to a common column set (union of keys) so pyarrow can build
    a single table even when some optional fields (e.g. pass_at_10) are null in places.
    """
    try:
        import pyarrow as pa  # lazy heavy import
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - depends on staged env
        raise ImportError(
            "aggregate Parquet output requires `pyarrow` (present in the staging venv). "
            "Use `aggregate --dry-run` to recompute numbers without pyarrow."
        ) from exc

    if not rows:
        # Write an empty file with no columns rather than crash.
        ensure_dir(path.parent)
        pq.write_table(pa.table({}), str(path))
        return

    columns = []
    for r in rows:
        for k in r.keys():
            if k not in columns:
                columns.append(k)
    table_dict = {col: [r.get(col) for r in rows] for col in columns}
    ensure_dir(path.parent)
    table = pa.table(table_dict)
    pq.write_table(table, str(path))
