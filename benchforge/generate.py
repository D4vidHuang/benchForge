"""GEN driver: start vLLM, stream per-sample to gen/<id>/samples.jsonl, reconcile, mark done."""

from __future__ import annotations

import os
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
    reconcile_rowcount,
    run_dir,
    write_done_marker,
)
from benchforge.utils import append_jsonl, ensure_dir, now_iso

# ---------------------------------------------------------------------------
# GEN driver contract
# ---------------------------------------------------------------------------
# One gen shard == one (model x benchmark x scenario x sample-window). For each shard:
#   1. (resume) load the committed cursor -> set of already-emitted sample keys.
#   2. start ONE vLLM /v1 server for the shard's model (apptainer --nv, pinned flags).
#   3. wait_healthy; build an OpenAI client; hand it to get_adapter(bench).generate.
#   4. stream each produced sample to gen/<shard_id>/samples.jsonl via append_jsonl
#      (flush+fsync+atomic), append its key to the committed cursor, lock the
#      chat_template_sha for the cell (EXACTLY-ONE template).
#   5. on clean completion, reconcile_rowcount(samples.jsonl, shard.n_samples); ONLY
#      then write manifests/generate-<id>.done.
#   6. on SIGUSR1 (Slurm preemption signal), flush the committed cursor + checkpoint
#      and exit 142 so Slurm requeues; resume picks up from the cursor.
#
# The vLLM server + the adapter's network calls are the only cluster-only pieces; the
# orchestration shell (resume, cursor, reconcile, marker, signal handling) is complete.
# ---------------------------------------------------------------------------

# Exit code that signals Slurm to requeue after a USR1 checkpoint (matches sbatch trap).
PREEMPT_EXIT_CODE = 142

# Module-level flag flipped by the USR1 handler; the generate loop checks it between
# samples so a checkpoint happens at a consistent boundary, not mid-write.
_PREEMPTED = False


def _install_usr1_handler() -> None:
    """Install a SIGUSR1 handler that requests a checkpoint at the next safe boundary.

    We do NOT do IO inside the handler (async-signal-unsafe); we only set a flag. The
    generate loop flushes the committed cursor (already fsync'd per row) and exits 142.
    """

    def _handler(signum, frame):  # noqa: ANN001
        global _PREEMPTED
        _PREEMPTED = True

    try:
        signal.signal(signal.SIGUSR1, _handler)
    except (ValueError, OSError):
        # Not in main thread / unsupported platform: preemption checkpoint disabled.
        pass


def _sample_key(shard: ShardEntry, sample: dict) -> str:
    """Stable key identifying one emitted sample for idempotent resume.

    Combines the problem/task id and the completion index within the sample's n. The
    adapter is expected to populate "task_id" (or "problem_id") and "completion_index";
    we fall back defensively so a malformed sample still produces a deterministic key
    rather than colliding.
    """
    task = sample.get("task_id") or sample.get("problem_id") or sample.get("id")
    idx = sample.get("completion_index", sample.get("sample_index", 0))
    if task is None:
        # Last-resort: index within the shard window. Logged by caller as anomalous.
        task = f"_unkeyed_{shard.sample_start}+{idx}"
    return f"{task}#{idx}"


def gen_paths(cfg: dict, shard: ShardEntry) -> Path:
    """Return (and create) the gen output dir for a shard; samples.jsonl lives inside."""
    d = ensure_dir(run_dir(cfg) / "gen" / str(shard.shard_id))
    return d / "samples.jsonl"


def _select_shard(cfg: dict, shard_id: Optional[int]) -> ShardEntry:
    """Load the manifest and return the requested gen shard (or fail with a clear msg)."""
    manifest_path = run_dir(cfg) / "shards" / "manifest.jsonl"
    entries = read_manifest(manifest_path)
    gen_entries = [e for e in entries if e.shard_class == "gen"]
    if shard_id is None:
        raise ValueError(
            "generate requires --shard-id (one gen shard per array task). "
            f"Available gen shard ids: {[e.shard_id for e in gen_entries]}"
        )
    for e in gen_entries:
        if e.shard_id == shard_id:
            return e
    raise ValueError(
        f"gen shard-id {shard_id} not in manifest; have {[e.shard_id for e in gen_entries]}."
    )


def generate(
    cfg: dict,
    shard_id: Optional[int] = None,
    resume: bool = False,
    dry_run: bool = False,
    force: bool = False,
) -> dict:
    """Run the GEN stage for one shard. Returns a small summary dict.

    Args:
      shard_id: which gen shard to run (required; one per Slurm array task).
      resume:   skip sample keys already in the committed cursor.
      dry_run:  resolve the shard + plan output paths + assemble the server command,
                but do NOT start a server or call the adapter; returns the plan.
      force:    re-run even if generate-<id>.done already exists (re-emits from scratch
                unless resume is also set).

    Side effects: writes gen/<id>/samples.jsonl, committed cursor, and (on success)
    manifests/generate-<id>.done. Honors SIGUSR1 -> checkpoint + exit 142.
    """
    from benchforge.harness import get_adapter
    from benchforge.serve import (
        openai_client,
        start_vllm_server,
        stop_server,
        wait_healthy,
    )
    from benchforge.templating import TemplateRegistry, resolve_templating_mode
    from benchforge.images import load_image_digests

    shard = _select_shard(cfg, shard_id)
    samples_path = gen_paths(cfg, shard)
    sif = str(Path(cfg_get(cfg, "paths.sif_dir", "")) / "vllm-serve.sif")

    if is_done(cfg, "generate", shard.shard_id) and not force:
        return {
            "shard_id": shard.shard_id,
            "status": "already-done",
            "samples_path": str(samples_path),
        }

    # Decide and lock the templating mode for this cell up front.
    templating_mode = resolve_templating_mode(shard.model_id, shard.benchmark, cfg)

    already: set[str] = read_committed(cfg, "generate", shard.shard_id) if resume else set()

    if dry_run:
        argv_preview = _server_argv_preview(cfg, shard, sif)
        return {
            "shard_id": shard.shard_id,
            "status": "dry-run",
            "model_id": shard.model_id,
            "benchmark": shard.benchmark,
            "scenario": shard.scenario,
            "n_samples": shard.n_samples,
            "templating_mode": templating_mode,
            "samples_path": str(samples_path),
            "resume_skip": len(already),
            "server_argv": argv_preview,
        }

    _install_usr1_handler()
    adapter = get_adapter(shard.benchmark)
    registry = TemplateRegistry()
    image_digests = load_image_digests(cfg)
    port = int(cfg_get(cfg, "engine.port", 8000))
    health_timeout = int(cfg_get(cfg, "engine.health_timeout_seconds", 1200))

    handle = None
    written = 0
    skipped = 0
    checkpoint = False
    try:
        handle = start_vllm_server(cfg, shard.model_id, sif, port)
        if not wait_healthy(port, health_timeout):
            stop_server(handle)
            raise RuntimeError(
                f"vLLM server for {shard.model_id} did not become healthy on port {port} "
                f"within {health_timeout}s (shard {shard.shard_id}). Check serve_logs and "
                "whether the PRIMARY sm_120 image needs the fallback_image."
            )
        client = openai_client(port)

        # The adapter yields one sample dict per (problem, completion) for this shard.
        # We pass templating_mode + the image digests through cfg-scoped attributes so
        # the adapter stamps provenance on each row.
        gen_cfg = dict(cfg)
        gen_cfg["_resolved_templating_mode"] = templating_mode
        gen_cfg["_image_digests"] = image_digests

        for sample in adapter.generate(shard, client, gen_cfg):
            if _PREEMPTED:
                checkpoint = True
                break
            key = _sample_key(shard, sample)
            if key in already:
                skipped += 1
                continue
            # Enforce EXACTLY-ONE chat template across the cell.
            cell = f"{shard.model_id}::{shard.benchmark}"
            ctsha = sample.get("chat_template_sha")
            if ctsha is not None:
                registry.register(cell, ctsha)
            # Stamp uniform fields the adapter may not set.
            sample.setdefault("shard_id", shard.shard_id)
            sample.setdefault("templating_mode", templating_mode)
            sample.setdefault("generated_at", now_iso())
            append_jsonl(samples_path, sample)  # flush+fsync+atomic per contract
            append_committed(cfg, "generate", shard.shard_id, key)
            already.add(key)
            written += 1
    finally:
        stop_server(handle)

    if checkpoint:
        # Preempted: cursor already flushed per row; signal Slurm to requeue.
        sys.stderr.write(
            f"[generate] shard {shard.shard_id} checkpointed at {written} new rows "
            f"(SIGUSR1); exiting {PREEMPT_EXIT_CODE} for requeue.\n"
        )
        sys.stderr.flush()
        sys.exit(PREEMPT_EXIT_CODE)

    # Clean completion: reconcile row count before declaring the shard done.
    expected = shard.n_samples
    reconciled = reconcile_rowcount(samples_path, expected)
    if reconciled:
        write_done_marker(cfg, "generate", shard.shard_id)
        status = "done"
    else:
        status = "incomplete"
        sys.stderr.write(
            f"[generate] shard {shard.shard_id} row count != expected {expected}; "
            "NOT writing generate-done marker (score will refuse this shard).\n"
        )
        sys.stderr.flush()

    return {
        "shard_id": shard.shard_id,
        "status": status,
        "written": written,
        "skipped_resumed": skipped,
        "expected": expected,
        "reconciled": reconciled,
        "samples_path": str(samples_path),
    }


def _server_argv_preview(cfg: dict, shard: ShardEntry, sif: str) -> list:
    """Best-effort assembly of the server argv for --dry-run display (no exec)."""
    try:
        from benchforge.serve import _build_vllm_argv

        port = int(cfg_get(cfg, "engine.port", 8000))
        return _build_vllm_argv(cfg, shard.model_id, sif, port)
    except Exception as exc:  # never let the preview break a dry-run
        return [f"<argv unavailable: {exc}>"]
