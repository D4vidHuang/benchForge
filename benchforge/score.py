"""SCORE driver: refuse un-reconciled gen shards, run in CPU SIF, sandboxed per-sample."""

from __future__ import annotations

import os
import shlex
import signal
import sys
from pathlib import Path
from typing import Optional

from benchforge.config import cfg_get
from benchforge.manifest import (
    ShardEntry,
    append_committed,
    is_done,
    read_committed,
    read_manifest,
    run_dir,
    write_done_marker,
)
from benchforge.utils import append_jsonl, ensure_dir, now_iso, read_jsonl

# ---------------------------------------------------------------------------
# SCORE driver contract
# ---------------------------------------------------------------------------
# Boundary integrity: SCORE REFUSES any shard that lacks manifests/generate-<id>.done
# (the marker is written ONLY after the gen row-count reconciled). This guarantees the
# scorer never grades a partial generation.
#
# Each score shard:
#   1. confirm the matching generate-<id>.done exists; else REFUSE (raise).
#   2. re-exec itself INSIDE the per-family CPU scoring SIF with
#      `apptainer exec --net --network none` (OUTER sandbox boundary). This module
#      builds that command; the actual re-exec is cluster-only.
#   3. read gen/<id>/samples.jsonl; per-sample idempotent skip (committed cursor).
#   4. run get_adapter(bench).score for each sample INSIDE sandbox.run_guarded
#      (INNER boundary: subprocess + rlimits + hard wall-clock kill).
#   5. append the per-sample result to score/<id>/results.jsonl (append-only, fsync).
#   6. record empty/refused/EOS-only samples EXPLICITLY (stop_reason) distinct from
#      missing, so aggregate can tell "wrong" from "never generated".
#   7. on SIGUSR1: checkpoint cursor + exit 142 for requeue.
#   8. on clean completion: write manifests/score-<id>.done.
# ---------------------------------------------------------------------------

PREEMPT_EXIT_CODE = 142
_PREEMPTED = False

# Env flag set when we are already running inside the scoring SIF (set by the re-exec
# wrapper / sbatch); prevents an infinite re-exec loop.
_INSIDE_SIF_ENV = "BENCHFORGE_INSIDE_SCORE_SIF"


def _install_usr1_handler() -> None:
    """SIGUSR1 -> request a checkpoint at the next per-sample boundary (no IO in handler)."""

    def _handler(signum, frame):  # noqa: ANN001
        global _PREEMPTED
        _PREEMPTED = True

    try:
        signal.signal(signal.SIGUSR1, _handler)
    except (ValueError, OSError):
        pass


def score_paths(cfg: dict, shard: ShardEntry) -> Path:
    """Return (and create) the score output dir; results.jsonl lives inside."""
    d = ensure_dir(run_dir(cfg) / "score" / str(shard.shard_id))
    return d / "results.jsonl"


def _gen_samples_path(cfg: dict, shard: ShardEntry) -> Path:
    """Path to the GEN samples this score shard consumes.

    A score shard references the gen output it scores via shard.gen_out (set by
    manifest.plan to gen/<gen_shard_id>/samples.jsonl). We honor that explicit path;
    only if it is empty do we fall back to the conventional layout under this shard id.
    """
    if shard.gen_out:
        return Path(shard.gen_out)
    return run_dir(cfg) / "gen" / str(shard.shard_id) / "samples.jsonl"


def _gen_shard_id_for(cfg: dict, shard: ShardEntry) -> int:
    """The GEN shard id whose generate-<id>.done marker gates this score shard.

    A score shard and its paired gen shard have DISTINCT manifest ids (e.g. gen 0 ->
    score 1). The authoritative link is shard.gen_out == gen/<gen_id>/samples.jsonl, so
    we parse the gen id from that path's parent directory name. Falling back to the
    score shard's own id would be WRONG (it would gate on the wrong, possibly
    nonexistent, marker), so we only fall back when gen_out is empty.
    """
    if shard.gen_out:
        try:
            return int(Path(shard.gen_out).parent.name)
        except (ValueError, AttributeError):
            pass
    return shard.shard_id


def _select_shard(cfg: dict, shard_id: Optional[int]) -> ShardEntry:
    manifest_path = run_dir(cfg) / "shards" / "manifest.jsonl"
    entries = read_manifest(manifest_path)
    score_entries = [e for e in entries if e.shard_class == "score"]
    if shard_id is None:
        raise ValueError(
            "score requires --shard-id (one score shard per array task). "
            f"Available score shard ids: {[e.shard_id for e in score_entries]}"
        )
    for e in score_entries:
        if e.shard_id == shard_id:
            return e
    raise ValueError(
        f"score shard-id {shard_id} not in manifest; have {[e.shard_id for e in score_entries]}."
    )


def _build_sif_reexec_argv(cfg: dict, shard: ShardEntry) -> list:
    """Construct the `apptainer exec --net --network none <sif> python -m benchforge.cli score ...`

    OUTER sandbox: CPU-only family SIF, network namespace with NO interfaces, read-only
    binds of the run dir + staged HF datasets, scratch-only writable tmp. The re-exec
    sets _INSIDE_SIF_ENV so the inner invocation actually scores instead of re-execing.
    """
    from benchforge.images import planned_images

    sif_dir = Path(cfg_get(cfg, "paths.sif_dir", ""))
    # Resolve the family SIF for this benchmark.
    fam_sif = None
    for spec in planned_images(cfg):
        if spec.kind == "score" and (
            spec.family == cfg_get(cfg, f"benchmarks_config.{shard.benchmark}.family", spec.family)
            or spec.name == f"score-{shard.benchmark}"
        ):
            fam_sif = sif_dir / spec.sif_filename
            break
    if fam_sif is None:
        fam_sif = sif_dir / f"score-{shard.benchmark}.sif"

    rdir = run_dir(cfg)
    hf_home = os.environ.get("BENCHFORGE_HF_HOME", cfg_get(cfg, "paths.hf_home", ""))
    binds = [f"--bind", f"{rdir}:{rdir}"]  # run dir writable (results.jsonl)
    if hf_home:
        binds += ["--bind", f"{hf_home}:{hf_home}:ro"]

    argv = [
        "apptainer", "exec",
        "--net", "--network", "none",       # NO network for hostile code
        "--containall", "--cleanenv",
        "--env", "HF_HUB_OFFLINE=1",
        "--env", "TRANSFORMERS_OFFLINE=1",
        "--env", f"{_INSIDE_SIF_ENV}=1",
        *binds,
        str(fam_sif),
        "python", "-m", "benchforge.cli", "score",
        "--shard-id", str(shard.shard_id),
    ]
    return argv


def score(
    cfg: dict,
    shard_id: Optional[int] = None,
    resume: bool = False,
    dry_run: bool = False,
    force: bool = False,
) -> dict:
    """Run the SCORE stage for one shard. Returns a summary dict.

    REFUSES (raises RuntimeError) if the matching generate-<id>.done marker is absent.
    Re-execs into the CPU scoring SIF unless already inside it (or unless a local
    override is set). Per-sample idempotent via the committed cursor. Honors SIGUSR1.
    """
    from benchforge.harness import get_adapter
    from benchforge import sandbox

    shard = _select_shard(cfg, shard_id)

    # --- Boundary integrity: refuse un-reconciled generations. ---
    gen_id = _gen_shard_id_for(cfg, shard)
    if not is_done(cfg, "generate", gen_id):
        raise RuntimeError(
            f"score REFUSES shard {shard.shard_id}: missing manifests/generate-{gen_id}.done. "
            "The gen done-marker is written only after row-count reconciliation; scoring a "
            "shard without it could grade a partial generation."
        )

    results_path = score_paths(cfg, shard)
    samples_path = _gen_samples_path(cfg, shard)

    if is_done(cfg, "score", shard.shard_id) and not force:
        return {"shard_id": shard.shard_id, "status": "already-done", "results_path": str(results_path)}

    # --- OUTER sandbox: ensure we are inside the CPU SIF. ---
    inside_sif = os.environ.get(_INSIDE_SIF_ENV) == "1"
    allow_local = bool(os.environ.get("BENCHFORGE_ALLOW_LOCAL_SCORE"))
    if not inside_sif and not allow_local:
        argv = _build_sif_reexec_argv(cfg, shard)
        if dry_run:
            return {
                "shard_id": shard.shard_id,
                "status": "dry-run",
                "would_reexec": " ".join(shlex.quote(a) for a in argv),
                "samples_path": str(samples_path),
                "results_path": str(results_path),
            }
        raise NotImplementedError(
            "score must run INSIDE the per-family CPU scoring SIF (apptainer exec "
            "--net --network none). Real flow: sbatch (or this driver) re-execs:\n  "
            + " ".join(shlex.quote(a) for a in argv)
            + f"\nThe inner invocation sets {_INSIDE_SIF_ENV}=1 and scores. To score "
            "without apptainer on a trusted host, set BENCHFORGE_ALLOW_LOCAL_SCORE=1 "
            "(NOT for hostile code -- the apptainer + --net none boundary is then absent)."
        )

    if dry_run:
        return {
            "shard_id": shard.shard_id,
            "status": "dry-run-inside-sif",
            "samples_path": str(samples_path),
            "results_path": str(results_path),
            "inside_sif": inside_sif,
        }

    if not samples_path.exists():
        raise RuntimeError(
            f"score shard {shard.shard_id}: gen samples not found at {samples_path}."
        )

    _install_usr1_handler()
    adapter = get_adapter(shard.benchmark)

    already: set[str] = read_committed(cfg, "score", shard.shard_id) if resume else set()
    rlimit_as = int(cfg_get(cfg, "sandbox.rlimit_as_bytes", 30_000_000_000))
    rlimit_cpu = int(cfg_get(cfg, "sandbox.rlimit_cpu_seconds", 240))
    wall_clock = int(cfg_get(cfg, "sandbox.wall_clock_timeout_seconds", 300))
    workers = int(cfg_get(cfg, "sandbox.worker_count", 8))

    scored = 0
    skipped = 0
    checkpoint = False

    for sample in read_jsonl(samples_path):
        if _PREEMPTED:
            checkpoint = True
            break
        key = _result_key(sample)
        if key in already:
            skipped += 1
            continue

        # Explicitly record empty / refused / EOS-only generations distinct from a
        # real attempt, BEFORE invoking the (expensive, sandboxed) checker.
        stop_reason = sample.get("stop_reason")
        completion = sample.get("completion", sample.get("text", ""))
        if not completion or stop_reason in ("empty", "refused", "eos_only", "length_zero"):
            result = {
                "task_id": sample.get("task_id") or sample.get("problem_id"),
                "completion_index": sample.get("completion_index", 0),
                "passed": False,
                "status": "no_generation",
                "stop_reason": stop_reason or "empty",
                "shard_id": shard.shard_id,
                "benchmark": shard.benchmark,
                "scored_at": now_iso(),
            }
            append_jsonl(results_path, result)
            append_committed(cfg, "score", shard.shard_id, key)
            already.add(key)
            scored += 1
            continue

        # Run the adapter's per-sample check inside the INNER sandbox. The adapter
        # exposes a picklable per-sample callable via make_check(); we hand that to
        # run_guarded so a hostile sample cannot escape the subprocess/rlimit/timeout.
        guarded = sandbox.run_guarded(
            target=adapter.score,                 # callable(samples_list, cfg)->results
            args=([sample], cfg),
            rlimit_as=rlimit_as,
            rlimit_cpu=rlimit_cpu,
            wall_clock_s=wall_clock,
            workers=workers,
        )
        result = _materialize_result(shard, sample, guarded)
        append_jsonl(results_path, result)
        append_committed(cfg, "score", shard.shard_id, key)
        already.add(key)
        scored += 1

    if checkpoint:
        sys.stderr.write(
            f"[score] shard {shard.shard_id} checkpointed at {scored} results (SIGUSR1); "
            f"exiting {PREEMPT_EXIT_CODE} for requeue.\n"
        )
        sys.stderr.flush()
        sys.exit(PREEMPT_EXIT_CODE)

    write_done_marker(cfg, "score", shard.shard_id)
    return {
        "shard_id": shard.shard_id,
        "status": "done",
        "scored": scored,
        "skipped_resumed": skipped,
        "results_path": str(results_path),
    }


def _result_key(sample: dict) -> str:
    """Idempotency key for a per-sample result (mirrors generate._sample_key)."""
    task = sample.get("task_id") or sample.get("problem_id") or sample.get("id")
    idx = sample.get("completion_index", sample.get("sample_index", 0))
    return f"{task}#{idx}"


def _materialize_result(shard: ShardEntry, sample: dict, guarded: dict) -> dict:
    """Turn a sandbox.run_guarded outcome into a persisted per-sample result row.

    The adapter.score returns a list of result dicts (one per input sample); we ran it
    on a single-element list, so unpack the first. A sandbox failure (timeout / killed /
    exception) is recorded explicitly with passed=False and the sandbox status, so the
    aggregate can distinguish a failed *check* from a failed *generation*.
    """
    base = {
        "task_id": sample.get("task_id") or sample.get("problem_id"),
        "completion_index": sample.get("completion_index", 0),
        "shard_id": shard.shard_id,
        "benchmark": shard.benchmark,
        "scored_at": now_iso(),
        "sandbox_status": guarded.get("status"),
        "wall_time_s": guarded.get("wall_time_s"),
    }
    if guarded.get("status") == "ok":
        payload = guarded.get("result")
        if isinstance(payload, list) and payload:
            payload = payload[0]
        if isinstance(payload, dict):
            merged = dict(base)
            merged.update(payload)
            merged.setdefault("passed", bool(payload.get("passed", False)))
            merged.setdefault("status", "scored")
            return merged
        # Adapter returned a bare truthy value.
        base.update({"passed": bool(payload), "status": "scored"})
        return base

    # Sandbox-level failure: timeout / killed / exception / rlimit.
    base.update(
        {
            "passed": False,
            "status": guarded.get("status", "error"),
            "error": guarded.get("error"),
        }
    )
    return base
