"""Stage pinned model weights + benchmark datasets to scratch HF_HOME (login-node only)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from benchforge.config import cfg_get
from benchforge.utils import atomic_write_text, ensure_dir, now_iso

# ---------------------------------------------------------------------------
# Staging
# ---------------------------------------------------------------------------
# ALL internet I/O (model + dataset download, gated fetch) happens ONLY on login /
# staging nodes. Compute then runs HF_HUB_OFFLINE=1 / TRANSFORMERS_OFFLINE=1 reading
# the staged scratch files. This module:
#   * resolves the model list (core + opt-in optional, output-segregated by license),
#   * resolves the dataset list from the active benchmarks,
#   * snapshot_download()s each at its PINNED revision into $BENCHFORGE_HF_HOME,
#   * is idempotent (HF cache + a staged.json ledger skip already-present items),
#   * handles gated models (Llama-3.1-8B) via a login token, on the login node only.
#
# huggingface_hub is LAZY-IMPORTED. The download itself requires network + the hub lib,
# so it is login-node-only; off-node it raises NotImplementedError after building the
# exact plan. Plan construction + the ledger are fully implemented.
# ---------------------------------------------------------------------------


@dataclass
class StageItem:
    """One thing to stage: a model repo or a dataset repo, at a pinned revision."""

    repo_id: str
    repo_type: str            # "model" | "dataset"
    revision: Optional[str]    # pinned sha/tag; None -> resolve+pin during staging
    gated: bool = False
    license_tag: Optional[str] = None  # e.g. "apache-2.0", "non-osi"


def hf_home(cfg: dict) -> Path:
    d = os.environ.get("BENCHFORGE_HF_HOME") or cfg_get(cfg, "paths.hf_home", "")
    if not d:
        raise RuntimeError(
            "HF_HOME unresolved: set BENCHFORGE_HF_HOME or paths.hf_home in config."
        )
    return ensure_dir(Path(d))


def _ledger_path(cfg: dict) -> Path:
    return hf_home(cfg) / "staged.json"


def _read_ledger(cfg: dict) -> dict:
    p = _ledger_path(cfg)
    if p.exists():
        try:
            return json.loads(p.read_text())
        except Exception:
            return {}
    return {}


def _write_ledger(cfg: dict, ledger: dict) -> None:
    atomic_write_text(_ledger_path(cfg), json.dumps(ledger, indent=2, sort_keys=True))


# Benchmark -> dataset repo_id mapping (LOCKED v1 + opt-in extended).
_DATASET_FOR_BENCHMARK = {
    "humanevalplus": "evalplus/humanevalplus",
    "mbppplus": "evalplus/mbppplus",
    "livecodebench": "livecodebench/code_generation_lite",
    "cruxeval": "cruxeval-org/cruxeval",
    "bigcodebench": "bigcode/bigcodebench",
    "multipl-e": "nuprl/MultiPL-E",
    "ds1000": "xlangai/DS-1000",
}

# Models known to be gated (must fetch with a login token on the login node).
_GATED_MODELS = {"meta-llama/Llama-3.1-8B-Instruct"}


def planned_items(cfg: dict) -> List[StageItem]:
    """Enumerate every model + dataset to stage, at its pinned revision.

    Models: run `models` (core) + `models_optional` (opt-in, output-segregated).
    Revisions come from cfg["model_revisions"][repo_id] when present (pinned by sha as
    the contract requires); a missing pin is left None and MUST be resolved+pinned at
    staging time (recorded into the ledger so subsequent stages are reproducible).
    Datasets: derived from the active `benchmarks`, with revision from
    benchmarks_config.<b>.dataset_revision (livecodebench is PINNED release_v6).
    """
    from benchforge.manifest import _models_with_revisions

    items: List[StageItem] = []
    licenses = cfg_get(cfg, "model_licenses", {}) or {}

    # _models_with_revisions normalizes both bare-string and {id, revision} entries
    # (core models then models_optional) into [{id, revision}, ...] -- the single
    # source of truth shared with manifest.plan, so staging and the manifest agree.
    for entry in _models_with_revisions(cfg):
        repo_id = entry["id"]
        # A "main" revision is a PLACEHOLDER pending the pinned sha; pass it through so
        # snapshot_download fetches latest and _do_snapshot records the resolved sha.
        rev = entry.get("revision")
        items.append(
            StageItem(
                repo_id=repo_id,
                repo_type="model",
                revision=(None if rev in (None, "main") else rev),
                gated=(repo_id in _GATED_MODELS),
                license_tag=licenses.get(repo_id),
            )
        )

    benchmarks = cfg_get(cfg, "benchmarks", []) or []
    for b in benchmarks:
        repo = _DATASET_FOR_BENCHMARK.get(b)
        if repo is None:
            continue
        ds_rev = cfg_get(cfg, f"benchmarks_config.{b}.dataset_revision", None)
        # livecodebench has a contract-locked release pin.
        if b == "livecodebench" and not ds_rev:
            ds_rev = cfg_get(cfg, "benchmarks_config.livecodebench.release", "release_v6")
        items.append(
            StageItem(repo_id=repo, repo_type="dataset", revision=ds_rev)
        )

    # De-dup (a dataset shared across benchmarks, etc.), preserving order.
    seen = set()
    unique: List[StageItem] = []
    for it in items:
        key = (it.repo_id, it.repo_type)
        if key in seen:
            continue
        seen.add(key)
        unique.append(it)
    return unique


def _ledger_key(item: StageItem) -> str:
    return f"{item.repo_type}:{item.repo_id}@{item.revision or 'unpinned'}"


def stage(
    cfg: dict,
    only: Optional[str] = None,
    force: bool = False,
    dry_run: bool = False,
) -> List[dict]:
    """Stage models + datasets to scratch HF_HOME (login-node only). Return ledger rows.

    Args:
      only:    if set, only stage items whose repo_id matches.
      force:   re-download even if the ledger marks the item staged.
      dry_run: build + return the plan without touching the network or ledger.

    Idempotency: the staged.json ledger records each (repo_type, repo_id, revision)
    with the resolved commit sha + local snapshot path; present-and-not-force items are
    skipped. Gated items require HF_TOKEN to be set on the login node.

    The download itself LAZY-IMPORTS huggingface_hub and runs ONLY where network is
    allowed: if BENCHFORGE_ALLOW_NETWORK is unset, this raises NotImplementedError after
    assembling the plan (so the operator runs it on the login node).
    """
    items = planned_items(cfg)
    if only:
        items = [it for it in items if it.repo_id == only]
        if not items:
            have = [it.repo_id for it in planned_items(cfg)]
            raise ValueError(f"No stage item named {only!r}; have {have}.")

    target = hf_home(cfg)
    ledger = _read_ledger(cfg)

    if dry_run:
        return [
            {
                "repo_id": it.repo_id,
                "repo_type": it.repo_type,
                "revision": it.revision,
                "gated": it.gated,
                "license_tag": it.license_tag,
                "ledger_key": _ledger_key(it),
                "already_staged": (_ledger_key(it) in ledger) and not force,
                "planned_dest": str(target),
            }
            for it in items
        ]

    allow_net = bool(os.environ.get("BENCHFORGE_ALLOW_NETWORK"))
    pending: List[StageItem] = [
        it for it in items if force or _ledger_key(it) not in ledger
    ]

    if pending and not allow_net:
        lines = [f"{it.repo_type} {it.repo_id} @ {it.revision or 'PIN-AT-FETCH'}"
                 + (" [GATED: needs HF_TOKEN]" if it.gated else "")
                 for it in pending]
        raise NotImplementedError(
            "stage: model/dataset download is LOGIN/STAGING-NODE ONLY (network egress). "
            "Run on the DAIC login node with BENCHFORGE_ALLOW_NETWORK=1 (and HF_TOKEN "
            "exported for gated repos). Items to stage into "
            f"{target}:\n  " + "\n  ".join(lines)
        )

    rows: List[dict] = []
    for it in items:
        key = _ledger_key(it)
        if key in ledger and not force:
            rows.append(ledger[key])
            continue
        row = _do_snapshot(cfg, it, target)
        ledger[key] = row
        _write_ledger(cfg, ledger)  # persist after each item -> resumable
        rows.append(row)
    return rows


def _do_snapshot(cfg: dict, item: StageItem, target: Path) -> dict:
    """Perform one snapshot_download (login-node only). Records the resolved commit sha.

    LAZY-IMPORTS huggingface_hub. For gated models, snapshot_download picks up HF_TOKEN
    from the env (login flow on the login node). Pins the resolved commit sha into the
    returned ledger row so the same revision is reused on every later (offline) read.
    """
    try:
        from huggingface_hub import snapshot_download  # lazy heavy import
        from huggingface_hub import HfApi
    except ImportError as exc:  # pragma: no cover - login-node dep
        raise ImportError(
            "stage requires `huggingface_hub` (login-node staging). Install it into the "
            "login-node venv; compute reads the staged snapshot offline."
        ) from exc

    token = os.environ.get("HF_TOKEN") if item.gated else None
    local_path = snapshot_download(
        repo_id=item.repo_id,
        repo_type=item.repo_type,
        revision=item.revision,  # None -> latest; resolved sha captured below
        cache_dir=str(target),
        token=token,
        # No symlinks: keep the scratch snapshot self-contained for offline compute.
        local_dir_use_symlinks=False,
    )

    # Resolve the exact commit sha so the ledger pins a reproducible revision even when
    # `revision` was None at fetch time.
    resolved_sha = item.revision
    try:
        api = HfApi()
        info = api.repo_info(
            repo_id=item.repo_id, repo_type=item.repo_type, revision=item.revision, token=token
        )
        resolved_sha = getattr(info, "sha", None) or item.revision
    except Exception:
        pass

    return {
        "repo_id": item.repo_id,
        "repo_type": item.repo_type,
        "requested_revision": item.revision,
        "resolved_sha": resolved_sha,
        "gated": item.gated,
        "license_tag": item.license_tag,
        "local_path": str(local_path),
        "staged_at": now_iso(),
    }


def load_stage_ledger(cfg: dict) -> dict:
    """Public reader for provenance: the staged.json ledger (resolved shas + paths)."""
    return _read_ledger(cfg)
