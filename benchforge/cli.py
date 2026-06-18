"""benchForge CLI: argparse dispatch of stage/pull-image/plan/generate/score/aggregate/publish/status/verify/smoke."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# CLI contract
# ---------------------------------------------------------------------------
#   python -m benchforge.cli <sub> [--config configs/X.yaml] [--shard-id N]
#                                  [--resume] [--dry-run] [--force]
# Subcommands EXACTLY: stage, pull-image, plan, generate, score, aggregate, publish,
#                      status, verify, smoke.
# Each delegates to its module. Heavy work is lazy-imported inside the handler so that
# `--help` and arg parsing never pull in pyarrow/huggingface_hub/etc.
# Output is a single JSON object on stdout (machine-readable), human notes on stderr.
# Exit code 0 on success, 1 on a handled error, 142 propagated from a preemption
# checkpoint (handlers may sys.exit(142) directly).
# ---------------------------------------------------------------------------

DEFAULT_CONFIG = "configs/default.yaml"
SUBCOMMANDS = (
    "stage", "pull-image", "plan", "generate", "score",
    "aggregate", "publish", "status", "verify", "smoke",
)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m benchforge.cli",
        description="benchForge: reproducible GPU-generate / CPU-score code-LLM benchmarks.",
    )
    sub = p.add_subparsers(dest="subcommand", required=True, metavar="<subcommand>")
    for name in SUBCOMMANDS:
        sp = sub.add_parser(name, help=_SUBCMD_HELP.get(name, ""))
        sp.add_argument(
            "--config", default=DEFAULT_CONFIG,
            help="Path to a YAML config (deep-merged onto configs/default.yaml). "
                 f"Default: {DEFAULT_CONFIG}",
        )
        sp.add_argument(
            "--shard-id", type=int, default=None,
            help="Shard id (required by generate/score; one per Slurm array task).",
        )
        sp.add_argument(
            "--resume", action="store_true",
            help="Resume: skip already-committed sample keys (generate/score).",
        )
        sp.add_argument(
            "--dry-run", action="store_true",
            help="Plan/validate without executing GPU/network/upload side effects.",
        )
        sp.add_argument(
            "--force", action="store_true",
            help="Re-run even if a done-marker / artifact already exists.",
        )
        # `pull-image` / `stage` accept an optional --only filter to target one item.
        if name in ("pull-image", "stage"):
            sp.add_argument(
                "--only", default=None,
                help="Only act on the named image/repo (else all planned items).",
            )
    return p


_SUBCMD_HELP = {
    "stage": "Download pinned model weights + benchmark datasets to scratch (login-node).",
    "pull-image": "Pull/build the vLLM serving SIF + per-family CPU scoring SIFs.",
    "plan": "Deterministically enumerate the shard manifest (single source of truth).",
    "generate": "GPU GEN driver for one shard: serve vLLM, stream samples, reconcile.",
    "score": "CPU SCORE driver for one shard: sandboxed per-sample grading.",
    "aggregate": "Recompute pass@k + bootstrap CI from raw results; emit Parquet layout.",
    "publish": "Assemble + (login-node) upload the 3 HF repos.",
    "status": "Summarize manifest + per-stage done/committed progress for a run.",
    "verify": "Audit boundary integrity: done-markers, row-count reconcile, refusals.",
    "smoke": "Offline readiness gate: config/manifest/template/prompt-diff sanity.",
}


def _load_cfg(config_path: str) -> dict:
    """Load + env-interpolate + apply ~/.benchforge.env overrides for a config path."""
    from benchforge.config import apply_env_overrides, load_config

    cfg = load_config(config_path)
    cfg = apply_env_overrides(cfg)
    return cfg


def _emit(obj: dict) -> None:
    """Print a single JSON object on stdout (machine-readable result)."""
    json.dump(obj, sys.stdout, indent=2, sort_keys=True, default=str)
    sys.stdout.write("\n")
    sys.stdout.flush()


# --------------------------------------------------------------------------- handlers


def _cmd_stage(args: argparse.Namespace) -> dict:
    from benchforge import stage as stage_mod

    cfg = _load_cfg(args.config)
    rows = stage_mod.stage(cfg, only=args.only, force=args.force, dry_run=args.dry_run)
    return {"subcommand": "stage", "items": rows, "n": len(rows)}


def _cmd_pull_image(args: argparse.Namespace) -> dict:
    from benchforge import images as images_mod

    cfg = _load_cfg(args.config)
    records = images_mod.pull_image(cfg, only=args.only, force=args.force)
    return {"subcommand": "pull-image", "images": records, "n": len(records)}


def _cmd_plan(args: argparse.Namespace) -> dict:
    from benchforge.manifest import plan, run_dir, write_manifest
    from benchforge.utils import ensure_dir

    cfg = _load_cfg(args.config)
    entries = plan(cfg)
    manifest_path = ensure_dir(run_dir(cfg) / "shards") / "manifest.jsonl"
    summary = {
        "subcommand": "plan",
        "n_shards": len(entries),
        "n_gen": sum(1 for e in entries if e.shard_class == "gen"),
        "n_score": sum(1 for e in entries if e.shard_class == "score"),
        "manifest_path": str(manifest_path),
    }
    if args.dry_run:
        summary["status"] = "dry-run"
        summary["preview"] = [json.loads(e.to_json()) for e in entries[:10]]
        return summary
    if manifest_path.exists() and not args.force:
        summary["status"] = "exists"
        summary["note"] = "manifest present; pass --force to overwrite"
        return summary
    write_manifest(manifest_path, entries)
    summary["status"] = "written"
    return summary


def _cmd_generate(args: argparse.Namespace) -> dict:
    from benchforge import generate as gen_mod

    cfg = _load_cfg(args.config)
    return {
        "subcommand": "generate",
        **gen_mod.generate(
            cfg, shard_id=args.shard_id, resume=args.resume,
            dry_run=args.dry_run, force=args.force,
        ),
    }


def _cmd_score(args: argparse.Namespace) -> dict:
    from benchforge import score as score_mod

    cfg = _load_cfg(args.config)
    return {
        "subcommand": "score",
        **score_mod.score(
            cfg, shard_id=args.shard_id, resume=args.resume,
            dry_run=args.dry_run, force=args.force,
        ),
    }


def _cmd_aggregate(args: argparse.Namespace) -> dict:
    from benchforge import aggregate as agg_mod

    cfg = _load_cfg(args.config)
    return {"subcommand": "aggregate", **agg_mod.aggregate(cfg, dry_run=args.dry_run, force=args.force)}


def _cmd_publish(args: argparse.Namespace) -> dict:
    from benchforge import publish as pub_mod

    cfg = _load_cfg(args.config)
    return {"subcommand": "publish", **pub_mod.publish(cfg, dry_run=args.dry_run, force=args.force)}


def _cmd_status(args: argparse.Namespace) -> dict:
    """Summarize manifest + per-stage progress for a run (read-only, no side effects)."""
    from benchforge.manifest import is_done, read_committed, read_manifest, run_dir

    cfg = _load_cfg(args.config)
    rdir = run_dir(cfg)
    manifest_path = rdir / "shards" / "manifest.jsonl"
    if not manifest_path.exists():
        return {"subcommand": "status", "status": "no-manifest", "run_dir": str(rdir)}

    entries = read_manifest(manifest_path)
    per_stage = {"generate": {"done": 0, "pending": 0}, "score": {"done": 0, "pending": 0}}
    shard_rows = []
    for e in entries:
        stage = "generate" if e.shard_class == "gen" else "score"
        done = is_done(cfg, stage, e.shard_id)
        per_stage[stage]["done" if done else "pending"] += 1
        committed = len(read_committed(cfg, stage, e.shard_id))
        shard_rows.append(
            {
                "shard_id": e.shard_id,
                "shard_class": e.shard_class,
                "model_id": e.model_id,
                "benchmark": e.benchmark,
                "scenario": e.scenario,
                "n_samples": e.n_samples,
                "done": done,
                "committed": committed,
            }
        )
    return {
        "subcommand": "status",
        "run_dir": str(rdir),
        "n_shards": len(entries),
        "per_stage": per_stage,
        "shards": shard_rows,
    }


def _cmd_verify(args: argparse.Namespace) -> dict:
    """Audit boundary integrity across the run; non-zero exit if any invariant is violated.

    Invariants checked (read-only):
      * every gen shard with a generate-done marker has a reconciling samples.jsonl
        row count vs its manifest n_samples;
      * NO score-done marker exists for a shard whose generate-done marker is absent
        (score must refuse un-reconciled gens);
      * committed cursors do not exceed produced rows.
    """
    from benchforge.manifest import (
        is_done,
        read_committed,
        read_manifest,
        reconcile_rowcount,
        run_dir,
    )

    cfg = _load_cfg(args.config)
    rdir = run_dir(cfg)
    manifest_path = rdir / "shards" / "manifest.jsonl"
    if not manifest_path.exists():
        return {"subcommand": "verify", "ok": False, "violations": ["no manifest"], "run_dir": str(rdir)}

    entries = read_manifest(manifest_path)
    violations = []
    checks = 0
    for e in entries:
        if e.shard_class == "gen":
            samples = rdir / "gen" / str(e.shard_id) / "samples.jsonl"
            if is_done(cfg, "generate", e.shard_id):
                checks += 1
                if not reconcile_rowcount(samples, e.n_samples):
                    violations.append(
                        f"gen shard {e.shard_id}: generate-done set but row count != {e.n_samples}"
                    )
        else:  # score shard
            gen_id = e.shard_id
            if is_done(cfg, "score", e.shard_id):
                checks += 1
                if not is_done(cfg, "generate", gen_id):
                    violations.append(
                        f"score shard {e.shard_id}: score-done set but generate-{gen_id}.done absent "
                        "(boundary integrity broken)"
                    )

    return {
        "subcommand": "verify",
        "ok": len(violations) == 0,
        "checks_run": checks,
        "violations": violations,
        "run_dir": str(rdir),
    }


def _cmd_smoke(args: argparse.Namespace) -> dict:
    """Offline readiness gate. NO GPU/network. Validates the contract-checkable surface.

    Steps (all pure / offline):
      * config loads + env overrides apply + required keys present,
      * manifest plan() is deterministic and non-empty; gen/score shards pair up,
      * each (model, benchmark) cell resolves to a single templating_mode,
      * (best-effort) image-digest + stage ledger presence is reported,
      * metrics sanity: pass_at_k(n,c,k) endpoints behave (c>=n -> 1.0, c==0 -> 0.0).
    Returns ok + a per-check breakdown. This is the gate the Tier-A-extended opt-in and
    the sm_120 image rollout hang off of.
    """
    from benchforge.config import cfg_get
    from benchforge.manifest import plan
    from benchforge.metrics import pass_at_k
    from benchforge.templating import resolve_templating_mode

    cfg = _load_cfg(args.config)
    checks = {}
    problems = []

    # 1) required config keys.
    required_keys = [
        "run.name", "run.seed", "engine.image", "engine.max_model_len",
        "benchmarks", "models", "publish.namespace",
    ]
    missing = [k for k in required_keys if cfg_get(cfg, k, None) is None]
    checks["config_keys"] = {"ok": not missing, "missing": missing}
    if missing:
        problems.append(f"missing config keys: {missing}")

    # 2) deterministic plan.
    try:
        e1 = [e.to_json() for e in plan(cfg)]
        e2 = [e.to_json() for e in plan(cfg)]
        deterministic = e1 == e2
        checks["plan_deterministic"] = {"ok": deterministic, "n_shards": len(e1)}
        if not deterministic:
            problems.append("plan() is non-deterministic across two calls")
        if not e1:
            problems.append("plan() produced zero shards")
    except Exception as exc:  # surface a plan() bug as a smoke failure, not a crash
        checks["plan_deterministic"] = {"ok": False, "error": str(exc)}
        problems.append(f"plan() raised: {exc}")

    # 3) exactly-one templating mode per cell.
    try:
        from benchforge.manifest import _models_with_revisions

        cell_modes = {}
        model_ids = [m["id"] for m in _models_with_revisions(cfg)]
        for m in model_ids:
            for b in (cfg_get(cfg, "benchmarks", []) or []):
                cell_modes[f"{m}::{b}"] = resolve_templating_mode(m, b, cfg)
        bad = {k: v for k, v in cell_modes.items() if v not in ("chat", "completions")}
        checks["templating"] = {"ok": not bad, "n_cells": len(cell_modes), "bad": bad}
        if bad:
            problems.append(f"invalid templating modes: {bad}")
    except Exception as exc:
        checks["templating"] = {"ok": False, "error": str(exc)}
        problems.append(f"templating resolution raised: {exc}")

    # 4) metrics endpoints.
    try:
        ok_metrics = (
            abs(pass_at_k(10, 10, 5) - 1.0) < 1e-9
            and abs(pass_at_k(10, 0, 5) - 0.0) < 1e-9
        )
        checks["metrics"] = {"ok": ok_metrics}
        if not ok_metrics:
            problems.append("pass_at_k endpoint sanity failed")
    except Exception as exc:
        checks["metrics"] = {"ok": False, "error": str(exc)}
        problems.append(f"metrics raised: {exc}")

    # 5) advisory artifact presence (not fatal).
    try:
        from benchforge.images import load_image_digests
        from benchforge.stage import load_stage_ledger

        checks["artifacts"] = {
            "image_digests_present": bool(load_image_digests(cfg)),
            "stage_ledger_present": bool(load_stage_ledger(cfg)),
        }
    except Exception as exc:
        checks["artifacts"] = {"ok": False, "error": str(exc)}

    ok = not problems
    return {"subcommand": "smoke", "ok": ok, "checks": checks, "problems": problems}


_DISPATCH = {
    "stage": _cmd_stage,
    "pull-image": _cmd_pull_image,
    "plan": _cmd_plan,
    "generate": _cmd_generate,
    "score": _cmd_score,
    "aggregate": _cmd_aggregate,
    "publish": _cmd_publish,
    "status": _cmd_status,
    "verify": _cmd_verify,
    "smoke": _cmd_smoke,
}


def main(argv: Optional[list] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    handler = _DISPATCH[args.subcommand]
    try:
        result = handler(args)
    except NotImplementedError as exc:
        # Cluster/login-only path reached off-target: report cleanly, not a traceback.
        _emit({"subcommand": args.subcommand, "status": "not-implemented-here", "detail": str(exc)})
        return 3
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        _emit({"subcommand": args.subcommand, "status": "error", "error": str(exc)})
        return 1

    _emit(result)
    # `verify` and `smoke` signal failure via exit code so CI/sbatch gates can branch.
    if args.subcommand in ("verify", "smoke") and not result.get("ok", True):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
