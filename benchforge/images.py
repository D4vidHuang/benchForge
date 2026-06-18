"""Apptainer pull/build of vLLM serving SIFs + per-family CPU scoring SIFs; digest record."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from benchforge.config import cfg_get
from benchforge.utils import atomic_write_text, ensure_dir, now_iso, sha256_file

# ---------------------------------------------------------------------------
# Image strategy
# ---------------------------------------------------------------------------
# GEN serving SIF (GPU):
#   PRIMARY  engine.image          = nvcr.io/nvidia/vllm:25.09-py3  (sm_120, DAIC-UNVERIFIED)
#   FALLBACK engine.fallback_image = vllm/vllm-openai:latest
# SCORE scoring SIFs (CPU-only): ONE per benchmark family, each pinning python +
#   the OFFICIAL harness@SHA. Built from a def file or pulled from a registry tag,
#   `apptainer exec --net --network none` at run time.
#
# All internet I/O (registry pulls/builds) happens ONLY on login/staging nodes. This
# module BUILDS exact apptainer commands and records image digests into a sidecar
# JSON manifest under $BENCHFORGE_SIF_DIR. The actual pull/build only runs on a host
# with apptainer; on the authoring box (or when BENCHFORGE_ALLOW_LOCAL_APPTAINER is
# unset) it raises NotImplementedError after assembling the command. Idempotent:
# skip-if-present unless force=True.
# ---------------------------------------------------------------------------


@dataclass
class ImageSpec:
    """One SIF to materialise."""

    name: str            # logical name, e.g. "vllm-serve" or "score-evalplus"
    source: str          # docker:// or oras:// URI, or a path to a .def file
    sif_filename: str     # destination filename under sif_dir
    kind: str            # "serve" | "score"
    family: Optional[str] = None  # benchmark family for score SIFs


def sif_dir(cfg: dict) -> Path:
    """Resolve the SIF directory ($BENCHFORGE_SIF_DIR / paths.sif_dir)."""
    d = os.environ.get("BENCHFORGE_SIF_DIR") or cfg_get(cfg, "paths.sif_dir", "")
    if not d:
        raise RuntimeError(
            "SIF dir unresolved: set BENCHFORGE_SIF_DIR or paths.sif_dir in config."
        )
    return ensure_dir(Path(d))


def _digests_path(cfg: dict) -> Path:
    return sif_dir(cfg) / "image_digests.json"


def planned_images(cfg: dict) -> List[ImageSpec]:
    """Enumerate every SIF the run needs: the serving image + one per benchmark family.

    Benchmarks map to scoring families; multiple benchmarks may share a family SIF
    (e.g. humanevalplus + mbppplus -> "evalplus"). The family mapping is read from
    config (benchmarks_config.<b>.family) with a sane default table.
    """
    specs: List[ImageSpec] = []

    # --- GPU serving image (primary) ---
    serve_src = cfg_get(cfg, "engine.image", "nvcr.io/nvidia/vllm:25.09-py3")
    specs.append(
        ImageSpec(
            name="vllm-serve",
            source=f"docker://{serve_src}",
            sif_filename="vllm-serve.sif",
            kind="serve",
        )
    )

    # --- CPU scoring images, one per family ---
    default_family = {
        "humanevalplus": "evalplus",
        "mbppplus": "evalplus",
        "livecodebench": "livecodebench",
        "cruxeval": "cruxeval",
        "bigcodebench": "bigcodebench",
        "multipl-e": "multipl-e",
        "ds1000": "ds1000",
    }
    benchmarks = cfg_get(cfg, "benchmarks", []) or []
    seen_families: Dict[str, ImageSpec] = {}
    for b in benchmarks:
        fam = cfg_get(cfg, f"benchmarks_config.{b}.family", None) or default_family.get(b, b)
        if fam in seen_families:
            continue
        # Source for a score SIF: a per-family def file shipped under containers/, or a
        # pinned registry tag in config. Default to a def file path; the build step
        # bakes python + harness@SHA into it.
        src = cfg_get(
            cfg,
            f"score_images.{fam}.source",
            f"containers/score-{fam}.def",
        )
        seen_families[fam] = ImageSpec(
            name=f"score-{fam}",
            source=src,
            sif_filename=f"score-{fam}.sif",
            kind="score",
            family=fam,
        )
    specs.extend(seen_families.values())
    return specs


def _build_pull_argv(spec: ImageSpec, dest: Path, force: bool) -> List[str]:
    """Construct the apptainer pull/build argv for one image spec (no exec)."""
    src = spec.source
    if src.endswith(".def"):
        # Build from a definition file (requires fakeroot or setuid on the build host).
        argv = ["apptainer", "build"]
        if force:
            argv.append("--force")
        argv += [str(dest), src]
        return argv
    # Otherwise pull a registry image (docker:// / oras://).
    if not (src.startswith("docker://") or src.startswith("oras://") or src.startswith("library://")):
        src = f"docker://{src}"
    argv = ["apptainer", "pull"]
    if force:
        argv.append("--force")
    argv += [str(dest), src]
    return argv


def _read_digests(cfg: dict) -> dict:
    p = _digests_path(cfg)
    if p.exists():
        try:
            return json.loads(p.read_text())
        except Exception:
            return {}
    return {}


def _write_digests(cfg: dict, digests: dict) -> None:
    atomic_write_text(_digests_path(cfg), json.dumps(digests, indent=2, sort_keys=True))


def record_digest(cfg: dict, spec: ImageSpec, dest: Path) -> dict:
    """Compute and persist a digest record for a materialised SIF.

    Records the sha256 of the SIF file (auditable, machine-local) plus the source URI
    and a timestamp. The registry content digest (docker manifest digest) is captured
    when available via `apptainer inspect`; on a host without apptainer the registry
    digest is left as a PLACEHOLDER recorded in the same record.
    """
    digests = _read_digests(cfg)
    sif_sha = sha256_file(dest) if dest.exists() else None
    registry_digest = _inspect_registry_digest(dest) if dest.exists() else None
    record = {
        "name": spec.name,
        "kind": spec.kind,
        "family": spec.family,
        "source": spec.source,
        "sif_path": str(dest),
        "sif_sha256": sif_sha,
        # PLACEHOLDER_registry_digest resolved by `apptainer inspect` on the staging
        # node (see _inspect_registry_digest); stays null off-cluster.
        "registry_digest": registry_digest,
        "recorded_at": now_iso(),
    }
    digests[spec.name] = record
    _write_digests(cfg, digests)
    return record


def _inspect_registry_digest(dest: Path) -> Optional[str]:
    """Best-effort `apptainer inspect` to read the baked-in registry manifest digest.

    Returns None if apptainer is unavailable or the label is absent. Only meaningful on
    the staging node where the SIF was pulled.
    """
    try:
        out = subprocess.run(
            ["apptainer", "inspect", "--json", str(dest)],
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
        data = json.loads(out.stdout)
        # Apptainer surfaces labels under data["data"]["attributes"]["labels"].
        labels = (
            data.get("data", {}).get("attributes", {}).get("labels", {})
            if isinstance(data, dict)
            else {}
        )
        for key in ("org.opencontainers.image.digest", "Digest", "digest"):
            if key in labels:
                return labels[key]
        return None
    except Exception:
        return None


def pull_image(cfg: dict, only: Optional[str] = None, force: bool = False) -> List[dict]:
    """Materialise the run's SIFs (idempotent). Return the list of digest records.

    Args:
      only:  if set, only build/pull the spec whose `name` matches (e.g. "vllm-serve").
      force: rebuild/repull even if the SIF already exists.

    Idempotency: a SIF already present on disk is skipped (digest re-recorded) unless
    force=True. The actual apptainer pull/build is login/staging-only:
      * If BENCHFORGE_ALLOW_LOCAL_APPTAINER is unset, this assembles every command and
        raises NotImplementedError listing them (so the operator can run them on the
        staging node), AFTER recording digests for any SIFs already present.
      * Otherwise it runs each command and records digests.
    """
    out_dir = sif_dir(cfg)
    specs = planned_images(cfg)
    if only:
        specs = [s for s in specs if s.name == only]
        if not specs:
            raise ValueError(f"No image spec named {only!r}; have {[s.name for s in planned_images(cfg)]}.")

    records: List[dict] = []
    pending_cmds: List[str] = []
    allow_local = bool(os.environ.get("BENCHFORGE_ALLOW_LOCAL_APPTAINER"))

    for spec in specs:
        dest = out_dir / spec.sif_filename
        if dest.exists() and not force:
            records.append(record_digest(cfg, spec, dest))
            continue
        argv = _build_pull_argv(spec, dest, force)
        pretty = " ".join(shlex.quote(a) for a in argv)
        if not allow_local:
            pending_cmds.append(pretty)
            continue
        subprocess.run(argv, check=True)
        records.append(record_digest(cfg, spec, dest))

    if pending_cmds and not allow_local:
        raise NotImplementedError(
            "pull_image: registry pull/build is login/staging-only. Run these on the "
            "DAIC staging node (apptainer present, internet allowed), then re-run with "
            "BENCHFORGE_ALLOW_LOCAL_APPTAINER=1 to record digests:\n  "
            + "\n  ".join(pending_cmds)
            + "\nNOTE: the PRIMARY sm_120 image (engine.image) is DAIC-UNVERIFIED until "
            "the smoke gate passes; on failure fall back to engine.fallback_image."
        )

    return records


def load_image_digests(cfg: dict) -> dict:
    """Public reader for provenance assembly: return the recorded digest map (may be {})."""
    return _read_digests(cfg)
