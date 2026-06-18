"""Shard manifest + checkpoint primitives — the single source of truth.

The run's ``shards/manifest.jsonl`` is the ONE authoritative enumeration of work:
one JSON line per shard, ``shard_id`` contiguous from 0 so it maps directly onto
``SLURM_ARRAY_TASK_ID``. Everything downstream (generate, score, status,
aggregate, the resubmit controller) reads it; only :func:`plan` + :func:`write_manifest`
produce it.

A shard is either a GEN shard (``shard_class="gen"``: serve a vLLM endpoint and
emit raw samples for one model x benchmark x scenario x sample-window) or a SCORE
shard (``shard_class="score"``: read those samples inside the benchmark's pinned
CPU scoring SIF and emit per-sample results). The two run on DISTINCT SLURM
arrays / partitions, so the manifest carries both classes and each stage filters
to its own.

Filesystem-backed checkpointing (no DB) so it survives shared scratch +
preemption/requeue:

  * ``manifests/<stage>-<shard_id>.done`` -- an empty marker written ONLY after
    boundary integrity holds (generate: sample row-count reconciles vs the
    manifest's ``n_samples``; score: every expected result row present). Score
    REFUSES a shard lacking the generate marker.
  * ``manifests/<stage>-<shard_id>.committed`` -- an append-only, fsync'd log of
    committed sample KEYS, the resume cursor: on requeue we scan it and skip work
    already durably emitted. ``<stage>`` in {generate, score}; ``<shard_id>`` raw,
    NO zero-pad, so the path matches the ops-shell guards verbatim.

This module is pure stdlib + benchforge.utils — no torch/vllm/datasets — so it
imports and runs anywhere.
"""

from __future__ import annotations

import dataclasses
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Set

from benchforge.config import cfg_get
from benchforge.utils import (
    append_jsonl,
    atomic_write_bytes,
    atomic_write_text,
    ensure_dir,
)

# Shard lifecycle states (the ``status`` field).
STATUS_PENDING = "pending"
STATUS_RUNNING = "running"
STATUS_DONE = "done"
STATUS_FAILED = "failed"

# Valid <stage> tokens for marker / committed paths.
STAGES = ("generate", "score")

# Valid shard classes.
SHARD_GEN = "gen"
SHARD_SCORE = "score"


# --------------------------------------------------------------------------- #
# ShardEntry — one line of shards/manifest.jsonl (EXACT field set, pinned)
# --------------------------------------------------------------------------- #
@dataclass
class ShardEntry:
    """One shard of work. Field set + order is pinned by the build contract.

    shard_id is GLOBAL and contiguous (0..N-1) across the whole plan, so it maps
    directly to SLURM_ARRAY_TASK_ID. A GEN shard's ``gen_out`` is its
    samples.jsonl; the paired SCORE shard's ``score_out`` is its results.jsonl.
    """

    shard_id: int
    model_id: str
    model_revision: str
    benchmark: str
    benchmark_version: str
    dataset_revision: str
    scenario: str
    sample_start: int
    sample_end: int
    n_samples: int
    sampling_profile: str
    max_model_len: int
    gpu_memory_utilization: float
    max_num_seqs: int
    seed: int
    templating_mode: str
    family: str
    resume_granularity: str
    shard_class: str  # "gen" | "score"
    gen_out: str
    score_out: str
    status: str  # pending | running | done | failed

    def to_json(self) -> str:
        """Serialize to a single, key-sorted JSON line (stable for diffing)."""
        return json.dumps(dataclasses.asdict(self), sort_keys=True)

    @classmethod
    def from_json(cls, line: str) -> "ShardEntry":
        """Parse one manifest line back into a ShardEntry (type-coerced)."""
        d = json.loads(line)
        return cls(
            shard_id=int(d["shard_id"]),
            model_id=str(d["model_id"]),
            model_revision=str(d["model_revision"]),
            benchmark=str(d["benchmark"]),
            benchmark_version=str(d["benchmark_version"]),
            dataset_revision=str(d["dataset_revision"]),
            scenario=str(d["scenario"]),
            sample_start=int(d["sample_start"]),
            sample_end=int(d["sample_end"]),
            n_samples=int(d["n_samples"]),
            sampling_profile=str(d["sampling_profile"]),
            max_model_len=int(d["max_model_len"]),
            gpu_memory_utilization=float(d["gpu_memory_utilization"]),
            max_num_seqs=int(d["max_num_seqs"]),
            seed=int(d["seed"]),
            templating_mode=str(d["templating_mode"]),
            family=str(d["family"]),
            resume_granularity=str(d["resume_granularity"]),
            shard_class=str(d["shard_class"]),
            gen_out=str(d["gen_out"]),
            score_out=str(d["score_out"]),
            status=str(d.get("status", STATUS_PENDING)),
        )


# --------------------------------------------------------------------------- #
# Run-directory layout helpers
# --------------------------------------------------------------------------- #
def run_dir(cfg: Dict[str, Any]) -> Path:
    """Absolute run directory: ``$BENCHFORGE_SCRATCH/<run.name>/``.

    ``paths.scratch`` is already ${ENV}-interpolated by config.load_config, so we
    just join the run name onto it. Every other path helper routes through here,
    so concurrent / successive runs are namespaced by ``run.name`` and never
    collide on shared scratch.
    """
    scratch = cfg_get(cfg, "paths.scratch")
    if not scratch:
        raise KeyError(
            "paths.scratch is unset; configs/default.yaml must define it as "
            "${BENCHFORGE_SCRATCH} (export BENCHFORGE_SCRATCH first)."
        )
    name = cfg_get(cfg, "run.name", "benchforge_v1")
    return Path(scratch) / str(name)


def shards_dir(cfg: Dict[str, Any]) -> Path:
    """``<run_dir>/shards`` — holds manifest.jsonl."""
    return run_dir(cfg) / "shards"


def manifest_path(cfg: Dict[str, Any]) -> Path:
    """``<run_dir>/shards/manifest.jsonl`` — the single source of truth."""
    return shards_dir(cfg) / "manifest.jsonl"


def manifests_dir(cfg: Dict[str, Any]) -> Path:
    """``<run_dir>/manifests`` — holds per-stage .done + .committed files."""
    return run_dir(cfg) / "manifests"


def gen_dir(cfg: Dict[str, Any], shard_id: int) -> Path:
    """``<run_dir>/gen/<shard_id>`` — GEN output dir (samples.jsonl lives here)."""
    return run_dir(cfg) / "gen" / str(shard_id)


def score_dir(cfg: Dict[str, Any], shard_id: int) -> Path:
    """``<run_dir>/score/<shard_id>`` — SCORE output dir (results.jsonl)."""
    return run_dir(cfg) / "score" / str(shard_id)


def gen_samples_path(cfg: Dict[str, Any], shard_id: int) -> Path:
    """``<run_dir>/gen/<shard_id>/samples.jsonl``."""
    return gen_dir(cfg, shard_id) / "samples.jsonl"


def score_results_path(cfg: Dict[str, Any], shard_id: int) -> Path:
    """``<run_dir>/score/<shard_id>/results.jsonl``."""
    return score_dir(cfg, shard_id) / "results.jsonl"


def _check_stage(stage: str) -> None:
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}, got {stage!r}")


def marker_path(cfg: Dict[str, Any], stage: str, shard_id: int) -> Path:
    """``<run_dir>/manifests/<stage>-<shard_id>.done`` (RAW id, no zero-pad)."""
    _check_stage(stage)
    return manifests_dir(cfg) / f"{stage}-{shard_id}.done"


def committed_path(cfg: Dict[str, Any], stage: str, shard_id: int) -> Path:
    """``<run_dir>/manifests/<stage>-<shard_id>.committed`` (RAW id, no zero-pad)."""
    _check_stage(stage)
    return manifests_dir(cfg) / f"{stage}-{shard_id}.committed"


# --------------------------------------------------------------------------- #
# Done markers
# --------------------------------------------------------------------------- #
def write_done_marker(cfg: Dict[str, Any], stage: str, shard_id: int) -> None:
    """Atomically write the empty ``<stage>-<shard_id>.done`` marker.

    Boundary integrity (LOCKED): generate writes its marker ONLY after the
    sample row-count reconciles vs the manifest's ``n_samples`` (see
    :func:`reconcile_rowcount`); score REFUSES a shard whose generate marker is
    absent. The driver enforces that ordering; this helper just persists the
    marker durably (atomic + fsync) so a requeued task never sees a torn marker.
    """
    _check_stage(stage)
    ensure_dir(manifests_dir(cfg))
    atomic_write_bytes(marker_path(cfg, stage, shard_id), b"")


def is_done(cfg: Dict[str, Any], stage: str, shard_id: int) -> bool:
    """True iff the ``<stage>-<shard_id>.done`` marker exists."""
    return marker_path(cfg, stage, shard_id).exists()


# --------------------------------------------------------------------------- #
# Committed-key resume cursor (append-only, fsync'd)
# --------------------------------------------------------------------------- #
def append_committed(cfg: Dict[str, Any], stage: str, shard_id: int, key: str) -> None:
    """Append one committed sample ``key`` to the per-shard resume cursor.

    MUST be called only AFTER the corresponding sample/result row is durably on
    disk (row-before-key ordering, just like the gen/score loops fsync the
    samples row first), so a crash never marks a key committed whose row never
    landed. We write one newline-terminated key and fsync.
    """
    _check_stage(stage)
    path = committed_path(cfg, stage, shard_id)
    ensure_dir(path.parent)
    # Append one key + newline, flush + fsync. Reuse the durable append helper by
    # writing the raw string; append_jsonl would JSON-quote it, so do a direct
    # fsync'd append here to keep keys as plain lines (matches read_committed).
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(key)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())


def read_committed(cfg: Dict[str, Any], stage: str, shard_id: int) -> Set[str]:
    """Return the set of committed sample keys for a shard (empty if none yet).

    Tolerant of a torn final line (a crash mid-append): if the file does not end
    in a newline, the trailing partial key is dropped — only fully-flushed lines
    are trusted as committed.
    """
    _check_stage(stage)
    path = committed_path(cfg, stage, shard_id)
    if not path.exists():
        return set()
    raw = path.read_text(encoding="utf-8")
    if not raw:
        return set()
    lines = raw.split("\n")
    if not raw.endswith("\n"):
        lines = lines[:-1]  # drop torn final write
    return {ln for ln in lines if ln}


# --------------------------------------------------------------------------- #
# Row-count reconciliation (the generate boundary gate)
# --------------------------------------------------------------------------- #
def reconcile_rowcount(samples_path: "str | os.PathLike[str]", expected_n: int) -> bool:
    """True iff the JSONL at ``samples_path`` holds EXACTLY ``expected_n`` rows.

    The generate stage calls this before writing its .done marker: the marker is
    the gate the score stage trusts, so it must mean "every expected sample row
    is present and parseable". We count non-empty, JSON-parseable lines and
    require equality. A torn final line (crash mid-append, file not newline-
    terminated) is NOT counted, so a half-written run reconciles as short and is
    correctly NOT marked done. A missing file counts as 0 rows.

    NOTE: ``expected_n`` is the manifest's ``n_samples`` = the number of distinct
    problems in the shard's sample window. When a sampled profile draws multiple
    completions per problem, the generate driver records all draws for a problem
    under ONE sample row (a row carries the list of completions), so the row
    count still equals ``n_samples`` — this function deliberately counts ROWS,
    not completions.
    """
    p = Path(samples_path)
    if not p.exists():
        return expected_n == 0
    raw = p.read_text(encoding="utf-8")
    if not raw:
        return expected_n == 0
    lines = raw.split("\n")
    ends_with_newline = raw.endswith("\n")
    count = 0
    last_idx = len(lines) - 1
    for i, line in enumerate(lines):
        s = line.strip()
        if not s:
            continue
        try:
            json.loads(s)
        except json.JSONDecodeError:
            # Forgive only a torn final line; any other bad row fails the gate.
            if i == last_idx and not ends_with_newline:
                continue
            return False
        count += 1
    return count == expected_n


# --------------------------------------------------------------------------- #
# Manifest read / write
# --------------------------------------------------------------------------- #
def write_manifest(path: "str | os.PathLike[str]", entries: List[ShardEntry]) -> None:
    """Atomically write the JSONL shard manifest (sorted by shard_id)."""
    ordered = sorted(entries, key=lambda e: e.shard_id)
    body = "".join(e.to_json() + "\n" for e in ordered)
    atomic_write_text(path, body)


def read_manifest(path: "str | os.PathLike[str]") -> List[ShardEntry]:
    """Read the JSONL shard manifest into a list of ShardEntry (sorted by id)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"Shard manifest not found: {p}. Run `python -m benchforge.cli plan` first."
        )
    entries: List[ShardEntry] = []
    with open(p, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                entries.append(ShardEntry.from_json(line))
    return sorted(entries, key=lambda e: e.shard_id)


# --------------------------------------------------------------------------- #
# plan(cfg) — deterministic enumeration of the work
# --------------------------------------------------------------------------- #
# Per-benchmark static facts used to enumerate scenarios + sample windows.
# These are the v1-default airtight benchmarks (LOCKED). ``problems`` is the
# enumeration count used to slice sample windows BEFORE the real dataset is
# staged; it is a placeholder upper bound resolved exactly at stage time. The
# scoring family selects which CPU scoring SIF runs the shard.
#
# PLACEHOLDER_* problem counts: resolved by `python -m benchforge.cli stage`,
# which downloads the pinned dataset revision on the login node and rewrites
# n_samples/sample_end from the real row count. Until then plan() uses these
# nominal sizes so the manifest is shaped correctly for a dry-run / smoke.
_BENCHMARK_SPEC: Dict[str, Dict[str, Any]] = {
    "humanevalplus": {
        "dataset_id": "evalplus/humanevalplus",
        "scenarios": ["default"],
        "family": "evalplus",
        "problems": 164,  # canonical HumanEval(+) size; confirmed at stage time
    },
    "mbppplus": {
        "dataset_id": "evalplus/mbppplus",
        "scenarios": ["default"],
        "family": "evalplus",
        "problems": 378,  # canonical MBPP+ size; confirmed at stage time
    },
    "livecodebench": {
        "dataset_id": "livecodebench/code_generation_lite",
        "scenarios": ["codegeneration"],
        "family": "livecodebench",
        # PLACEHOLDER_lcb_problems: release_v6 problem count after the per-model
        # date-window + contamination filter; resolved by cli.stage.
        "problems": 1000,
    },
    "cruxeval": {
        "dataset_id": "cruxeval-org/cruxeval",
        "scenarios": ["cruxeval_i", "cruxeval_o"],  # input- and output-prediction
        "family": "cruxeval",
        "problems": 800,  # canonical CRUXEval size; confirmed at stage time
    },
}


def _short_model_name(model_id: str) -> str:
    """Map ``Org/Model-Name`` -> ``Org__Model-Name`` for path/key segments.

    Matches the Hive partition convention (model=<org__model>) used by the
    publish layout, so a shard's output dir and its eventual Parquet partition
    derive from the same slug.
    """
    return model_id.replace("/", "__")


def _models_with_revisions(cfg: Dict[str, Any]) -> List[Dict[str, str]]:
    """Resolve the model list (+ optional models) into [{id, revision}, ...].

    Models may be given as bare strings (revision defaults to "main", a
    PLACEHOLDER pending the pinned HF revision sha recorded at stage time) or as
    mappings ``{id: ..., revision: ...}``. ``models_optional`` (non-OSI opt-in)
    is appended after the core models so its shards sort last and stay
    output-segregated by model slug.
    """
    out: List[Dict[str, str]] = []
    for group in ("models", "models_optional"):
        for m in cfg_get(cfg, group, []) or []:
            if isinstance(m, str):
                # PLACEHOLDER_revision: pin to the HF commit sha at stage time
                # (cli.stage records the resolved sha into model_revision).
                out.append({"id": m, "revision": "main"})
            elif isinstance(m, dict) and "id" in m:
                out.append({"id": str(m["id"]), "revision": str(m.get("revision", "main"))})
            else:
                raise TypeError(
                    f"Each entry in {group} must be a model id string or a "
                    f"mapping with an 'id' key; got {m!r}."
                )
    return out


def _sampling_profile_for(benchmark: str, scenario: str) -> str:
    """Return the sampling profile name for a (benchmark, scenario).

    v1 headline is greedy temperature=0.0 pass@1 across the whole matrix
    (LOCKED). pass@k for k in {5,10} is a sampled (temperature=0.2, n=10) profile
    enabled per benchmark via benchmarks_config.<b>.sampled=true, but the
    DEFAULT profile is greedy so the manifest is always populated for the
    headline metric. The profile name indexes sampling.greedy / sampling.sampled
    in the config.
    """
    return "greedy"


def _window_size(cfg: Dict[str, Any]) -> int:
    """Problems-per-shard window, derived from ``shard.target_minutes``.

    A GPU GEN shard targets ~``shard.target_minutes`` of wall time. We do NOT
    have a real per-problem latency until smoke, so v1 uses a nominal throughput
    assumption to size the window; the exact figure is recomputed at stage time
    from observed smoke latencies.

    PLACEHOLDER_problems_per_minute: replaced by the measured greedy-decode
    throughput from scripts/smoke.sh; until then assume ~12 problems/min so a
    10-minute target ~= 120 problems/shard. Bounded to >=1.
    """
    target_minutes = int(cfg_get(cfg, "shard.target_minutes", 10))
    problems_per_minute = 12  # PLACEHOLDER_problems_per_minute (see docstring)
    return max(1, target_minutes * problems_per_minute)


def plan(cfg: Dict[str, Any]) -> List[ShardEntry]:
    """Deterministically enumerate every shard: model x benchmark x scenario x window.

    For each (model, benchmark, scenario) we slice the benchmark's problem range
    [0, problems) into contiguous sample windows of :func:`_window_size`
    problems. EACH window produces a PAIR of shards with the SAME logical
    parameters: a GEN shard (shard_class="gen", gen_out set) and the SCORE shard
    that consumes it (shard_class="score", score_out set). Both carry the same
    gen_out/score_out paths so the score shard knows exactly which samples file
    to read and reconcile against.

    Determinism: iteration order is fixed (models in config order, then
    benchmarks in config order, then scenarios in spec order, then windows by
    ascending start, then gen-before-score). ``shard_id`` is assigned in that
    order starting at 0, so re-running ``plan`` on the same config yields a
    byte-identical manifest — a precondition of the "reproducible PROTOCOL"
    guarantee. The contract pins these engine knobs per row from the config:
    max_model_len, gpu_memory_utilization, max_num_seqs, seed.

    Returns the list of ShardEntry; the caller (cli.plan) writes it via
    :func:`write_manifest`. n_samples is the WINDOW's problem count; ``stage``
    later rewrites n_samples/sample_end from the real staged dataset size.
    """
    models = _models_with_revisions(cfg)
    benchmarks = cfg_get(cfg, "benchmarks", []) or []

    # Engine knobs pinned per row (LOCKED defaults; per-shard provenance).
    max_model_len = int(cfg_get(cfg, "engine.max_model_len", 16384))
    gpu_mem_util = float(cfg_get(cfg, "engine.gpu_memory_utilization", 0.90))
    max_num_seqs = int(cfg_get(cfg, "engine.max_num_seqs", 64))
    seed = int(cfg_get(cfg, "run.seed", 1234))
    templating_mode = str(cfg_get(cfg, "engine.templating_mode", "chat"))
    window = _window_size(cfg)

    entries: List[ShardEntry] = []
    shard_id = 0

    for model in models:
        model_id = model["id"]
        model_rev = model["revision"]
        model_slug = _short_model_name(model_id)

        for benchmark in benchmarks:
            spec = _BENCHMARK_SPEC.get(benchmark)
            if spec is None:
                raise KeyError(
                    f"Unknown benchmark {benchmark!r} in config 'benchmarks'. "
                    f"Known v1 benchmarks: {sorted(_BENCHMARK_SPEC)}. "
                    f"Tier-A-extended benchmarks are opt-in and registered "
                    f"separately after the smoke readiness gate."
                )
            family = spec["family"]
            dataset_id = spec["dataset_id"]
            n_problems = int(spec["problems"])

            # Per-benchmark dataset revision: the pinned release/commit. For
            # livecodebench the contract pins release_v6.
            dataset_revision = str(
                cfg_get(
                    cfg,
                    f"benchmarks_config.{benchmark}.release",
                    "main",  # PLACEHOLDER_dataset_revision: pinned at stage time
                )
            )
            # benchmark_version: a human-readable pin string for the row.
            benchmark_version = str(
                cfg_get(
                    cfg,
                    f"benchmarks_config.{benchmark}.version",
                    dataset_revision,
                )
            )

            for scenario in spec["scenarios"]:
                profile = _sampling_profile_for(benchmark, scenario)
                # Slice [0, n_problems) into contiguous windows.
                start = 0
                while start < n_problems:
                    end = min(start + window, n_problems)
                    n = end - start
                    # Output paths are window- and class-stable: derived from the
                    # eventual shard_ids assigned to this PAIR. We compute the gen
                    # shard_id first, then the score shard_id, so both rows point
                    # at the gen shard's samples file and the score shard's
                    # results file.
                    gen_sid = shard_id
                    score_sid = shard_id + 1
                    gen_out = str(gen_dir(cfg, gen_sid) / "samples.jsonl")
                    score_out = str(score_dir(cfg, score_sid) / "results.jsonl")

                    common = dict(
                        model_id=model_id,
                        model_revision=model_rev,
                        benchmark=benchmark,
                        benchmark_version=benchmark_version,
                        dataset_revision=dataset_revision,
                        scenario=scenario,
                        sample_start=start,
                        sample_end=end,
                        n_samples=n,
                        sampling_profile=profile,
                        max_model_len=max_model_len,
                        gpu_memory_utilization=gpu_mem_util,
                        max_num_seqs=max_num_seqs,
                        seed=seed,
                        templating_mode=templating_mode,
                        family=family,
                        # Resume at the sample (problem) level: the committed log
                        # keys are per-problem sample keys.
                        resume_granularity="sample",
                        gen_out=gen_out,
                        score_out=score_out,
                        status=STATUS_PENDING,
                    )
                    entries.append(
                        ShardEntry(shard_id=gen_sid, shard_class=SHARD_GEN, **common)
                    )
                    entries.append(
                        ShardEntry(shard_id=score_sid, shard_class=SHARD_SCORE, **common)
                    )
                    shard_id += 2
                    start = end

    return entries


# --------------------------------------------------------------------------- #
# Convenience accessors used by status / drivers
# --------------------------------------------------------------------------- #
def get_shard(path: "str | os.PathLike[str]", shard_id: int) -> ShardEntry:
    """Look up a single shard entry by its (== SLURM_ARRAY_TASK_ID) id."""
    for entry in read_manifest(path):
        if entry.shard_id == shard_id:
            return entry
    raise KeyError(f"shard_id {shard_id} not present in manifest {path}")


def sample_key(shard: ShardEntry, problem_index: int) -> str:
    """Stable per-sample key used in the committed log + as a result row id.

    Bound to the shard's identity (model + benchmark + scenario) and the global
    problem index, so the same problem under two models/scenarios yields distinct
    keys and the committed cursor is unambiguous on resume.
    """
    return (
        f"{shard.model_id}|{shard.model_revision}|{shard.benchmark}|"
        f"{shard.scenario}|{shard.sampling_profile}|p{problem_index}"
    )
