"""Run status: tally per-stage shard state from the manifest + done markers.

Drives ``python -m benchforge.cli status`` and the resubmit controller. The
TRUTH for "is this shard finished?" is the filesystem .done marker (written only
after boundary integrity holds), NOT the manifest's ``status`` field — the
manifest is written once by ``plan`` and may lag a running array, whereas the
marker is the atomic, requeue-safe signal each task writes on success. So we
derive state per (stage, shard) like this:

  done    -> the <stage>-<shard_id>.done marker exists
  failed  -> the manifest row's status == "failed" (a controller marks a shard
             failed after run.max_requeue_per_shard requeues without a marker)
  running -> a committed cursor exists (work has started + durably committed at
             least one key) but no marker yet
  pending -> none of the above

Pure stdlib + benchforge.* so it runs anywhere.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

from benchforge.manifest import (
    SHARD_GEN,
    SHARD_SCORE,
    STAGES,
    STATUS_FAILED,
    ShardEntry,
    committed_path,
    is_done,
    manifest_path,
    read_manifest,
)

# State names the tally reports (the columns of the status table).
STATE_PENDING = "pending"
STATE_RUNNING = "running"
STATE_DONE = "done"
STATE_FAILED = "failed"
_STATES = (STATE_PENDING, STATE_RUNNING, STATE_DONE, STATE_FAILED)

# Which shard_class each stage consumes.
_STAGE_SHARD_CLASS = {"generate": SHARD_GEN, "score": SHARD_SCORE}


@dataclass
class StageTally:
    """Per-stage counts plus the shard-id lists for pending/running/failed.

    ``total`` is the number of shards of this stage's class. The id lists let
    the resubmit controller act without re-deriving state.
    """

    stage: str
    total: int = 0
    pending: int = 0
    running: int = 0
    done: int = 0
    failed: int = 0
    pending_ids: List[int] = field(default_factory=list)
    running_ids: List[int] = field(default_factory=list)
    failed_ids: List[int] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        """JSON-serializable view (for cli.status --json and logging)."""
        return {
            "stage": self.stage,
            "total": self.total,
            STATE_PENDING: self.pending,
            STATE_RUNNING: self.running,
            STATE_DONE: self.done,
            STATE_FAILED: self.failed,
            "pending_ids": list(self.pending_ids),
            "running_ids": list(self.running_ids),
            "failed_ids": list(self.failed_ids),
        }


def _shard_state(cfg: Dict[str, Any], stage: str, shard: ShardEntry) -> str:
    """Derive one shard's state for a stage (marker-first, see module docstring)."""
    if is_done(cfg, stage, shard.shard_id):
        return STATE_DONE
    if shard.status == STATUS_FAILED:
        return STATE_FAILED
    # "running" iff at least one key has been durably committed for this stage.
    cpath = committed_path(cfg, stage, shard.shard_id)
    if cpath.exists() and cpath.stat().st_size > 0:
        return STATE_RUNNING
    return STATE_PENDING


def tally_stage(
    cfg: Dict[str, Any],
    stage: str,
    entries: List[ShardEntry],
) -> StageTally:
    """Tally one stage over the given manifest entries.

    Only shards of the stage's class are counted (generate -> gen shards,
    score -> score shards), since a manifest carries both classes.
    """
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}, got {stage!r}")
    want_class = _STAGE_SHARD_CLASS[stage]
    tally = StageTally(stage=stage)
    for shard in entries:
        if shard.shard_class != want_class:
            continue
        tally.total += 1
        state = _shard_state(cfg, stage, shard)
        if state == STATE_DONE:
            tally.done += 1
        elif state == STATE_FAILED:
            tally.failed += 1
            tally.failed_ids.append(shard.shard_id)
        elif state == STATE_RUNNING:
            tally.running += 1
            tally.running_ids.append(shard.shard_id)
        else:
            tally.pending += 1
            tally.pending_ids.append(shard.shard_id)
    return tally


def compute_status(cfg: Dict[str, Any]) -> Dict[str, StageTally]:
    """Tally every stage (generate, score) from the run's manifest + markers.

    Reads ``<run_dir>/shards/manifest.jsonl`` once and tallies both stages.
    Returns a dict ``{stage: StageTally}``. Raises FileNotFoundError (via
    read_manifest) if the run was never planned.
    """
    entries = read_manifest(manifest_path(cfg))
    return {stage: tally_stage(cfg, stage, entries) for stage in STAGES}


def format_status(status: Dict[str, StageTally]) -> str:
    """Render a compact, fixed-width status table for the CLI / logs.

    One row per stage with the four state counts and the total. Human-readable;
    cli.status emits StageTally.as_dict() for the machine-readable --json path.
    """
    header = f"{'stage':<10}{'pending':>9}{'running':>9}{'done':>7}{'failed':>8}{'total':>7}"
    lines = [header, "-" * len(header)]
    for stage in STAGES:
        t = status.get(stage)
        if t is None:
            continue
        lines.append(
            f"{t.stage:<10}{t.pending:>9}{t.running:>9}{t.done:>7}"
            f"{t.failed:>8}{t.total:>7}"
        )
    return "\n".join(lines)
