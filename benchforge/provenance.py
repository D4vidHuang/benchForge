"""Provenance assembly: the ``prov.*`` block stamped onto every result row.

benchForge's reproducibility guarantee is REFRAMED (LOCKED): vLLM batched
inference is NOT bitwise-deterministic even at temperature 0, so the guarantee
is a "reproducible PROTOCOL + auditable artifacts" — SCORES are the reproducible
quantity, and CIs quantify the variance. The contract that makes that auditable
is THIS block: every per-sample result row carries an exhaustive, machine-
readable record of WHAT produced it (model + revision, benchmark + dataset
revision, engine image + DIGEST, harness git SHA, the exact-one chat template's
sha, the pinned sampling + engine knobs, the sandbox mode, and a timestamp). Two
people can then recompute the SAME leaderboard from the SAME raw rows and audit
exactly how each number was made.

Pure stdlib + benchforge.* — no heavy imports — so it runs in the CPU scoring
SIF and on the login node alike.
"""

from __future__ import annotations

from typing import Any, Dict

from benchforge import __version__ as _BENCHFORGE_VERSION
from benchforge.config import cfg_get
from benchforge.manifest import ShardEntry
from benchforge.utils import now_iso


def collect_provenance(
    cfg: Dict[str, Any],
    shard: ShardEntry,
    image_digests: Dict[str, str],
    harness_info: Dict[str, Any],
) -> Dict[str, Any]:
    """Assemble the ``prov.*`` provenance block for a shard's result rows.

    Args:
        cfg: the loaded, env-interpolated config dict.
        shard: the ShardEntry whose samples are being scored/generated. Supplies
            the per-row pinned identity (model + revision, benchmark + dataset
            revision, scenario, sampling profile, and the engine knobs the plan
            already froze onto the row).
        image_digests: resolved container DIGESTS keyed by role, e.g.
            ``{"engine": "nvcr.io/nvidia/vllm:25.09-py3@sha256:...",
               "score_sif": "<benchmark-family-scoring-sif>@sha256:..."}``.
            These are DAIC-resolved at pull-image time (the contract requires the
            engine DIGEST be stamped per row, since the image tag alone is
            DAIC-UNVERIFIED until smoke). Missing keys are recorded as the
            explicit string "PLACEHOLDER_unresolved_digest" so a row never
            silently omits an unverified digest.
        harness_info: the scoring harness pin, e.g.
            ``{"name": "evalplus", "git_sha": "<40-hex>", "version": "0.3.1",
               "chat_template_sha": "<sha256>", "execution_backend": "local"}``.
            ``chat_template_sha`` enforces the EXACTLY-ONE chat template
            invariant (the smoke prompt-diff records it; it is stamped per row so
            a template drift is detectable in the published data).

    Returns:
        A JSON-serializable dict — the ``prov`` sub-object merged into each
        result row. All values are scalars/strings/small lists so the row stays
        Parquet-friendly.
    """
    # Resolve the sampling knobs for THIS shard's profile (greedy | sampled) so
    # the row records exactly what was requested at generate time.
    profile = shard.sampling_profile
    sampling = {
        "profile": profile,
        "temperature": cfg_get(cfg, f"sampling.{profile}.temperature"),
        "top_p": cfg_get(cfg, f"sampling.{profile}.top_p"),
        "n": cfg_get(cfg, f"sampling.{profile}.n"),
        "max_new_tokens": cfg_get(cfg, "sampling.max_new_tokens"),
    }

    def _digest(role: str) -> str:
        return image_digests.get(role, "PLACEHOLDER_unresolved_digest")

    return {
        # --- benchForge identity ---
        "benchforge_version": _BENCHFORGE_VERSION,
        "run_name": cfg_get(cfg, "run.name", "benchforge_v1"),
        "run_seed": cfg_get(cfg, "run.seed", 1234),
        "shard_id": shard.shard_id,
        "shard_class": shard.shard_class,
        "family": shard.family,
        # --- model (pinned by HF revision sha) ---
        "model_id": shard.model_id,
        "model_revision": shard.model_revision,
        # --- benchmark + dataset (pinned revision; livecodebench=release_v6) ---
        "benchmark": shard.benchmark,
        "benchmark_version": shard.benchmark_version,
        "dataset_revision": shard.dataset_revision,
        "scenario": shard.scenario,
        "sample_window": {"start": shard.sample_start, "end": shard.sample_end},
        # --- serving engine: image + DIGEST (DIGEST stamped per contract) ---
        "engine": {
            "image": cfg_get(cfg, "engine.image"),
            "image_digest": _digest("engine"),
            "fallback_image": cfg_get(cfg, "engine.fallback_image"),
            "dtype": cfg_get(cfg, "engine.dtype", "bfloat16"),
            "quantization": cfg_get(cfg, "engine.quantization", "none"),
            "max_model_len": shard.max_model_len,
            "gpu_memory_utilization": shard.gpu_memory_utilization,
            "max_num_seqs": shard.max_num_seqs,
            "seed": shard.seed,
        },
        # --- scoring harness (official, git-SHA-pinned, SIF-frozen) ---
        "harness": {
            "name": harness_info.get("name"),
            "git_sha": harness_info.get("git_sha", "PLACEHOLDER_harness_sha"),
            "version": harness_info.get("version"),
            "execution_backend": harness_info.get("execution_backend", "local"),
            "score_sif_digest": _digest("score_sif"),
        },
        # --- the EXACTLY-ONE chat template invariant ---
        "templating_mode": shard.templating_mode,
        "chat_template_sha": harness_info.get(
            "chat_template_sha", "PLACEHOLDER_chat_template_sha"
        ),
        # --- sampling knobs actually requested ---
        "sampling": sampling,
        # --- code-execution sandbox (two-layer; mode is probe-resolved) ---
        "sandbox": {
            # compute.sandbox_mode is folded in by config.apply_env_overrides from
            # ~/.benchforge.env after sandbox_probe.sh decides it.
            "mode": cfg_get(cfg, "compute.sandbox_mode", "PLACEHOLDER_sandbox_mode"),
            "rlimit_as_bytes": cfg_get(cfg, "sandbox.rlimit_as_bytes"),
            "rlimit_cpu_seconds": cfg_get(cfg, "sandbox.rlimit_cpu_seconds"),
            "wall_clock_timeout_seconds": cfg_get(
                cfg, "sandbox.wall_clock_timeout_seconds"
            ),
            "worker_count": cfg_get(cfg, "sandbox.worker_count"),
        },
        # --- when this provenance block was assembled ---
        "collected_at": now_iso(),
    }
