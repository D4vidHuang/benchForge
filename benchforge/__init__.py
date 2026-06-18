"""benchForge: an opportunistic, idle-soaking code/LLM benchmark suite for TU
Delft DAIC RTX Pro 6000 (96 GB, NVIDIA Blackwell sm_120) GPUs.

It enforces a STRICT GPU-generate / CPU-score decouple: a backfill SLURM GPU
array serves one vLLM OpenAI-compatible endpoint per shard and writes raw
samples; a distinct CPU array scores those samples inside pinned per-benchmark
apptainer SIFs; an aggregate stage DETERMINISTICALLY RECOMPUTES a leaderboard
from the raw per-sample results (never a running tally); and a publish stage
uploads a per-sample Parquet dataset + the recomputed leaderboard + a Gradio
Space to the Hugging Face Hub under the D4vidHuang namespace.

Heavy / cluster-only dependencies (vllm, torch, the per-benchmark official
harnesses, apptainer) are LAZY-IMPORTED inside the functions that need them so
importing this package — and running its config + manifest + metrics +
provenance + status logic — stays clean on a laptop or in CI without a GPU
stack. Only the lightweight config/utility surface is re-exported here.
"""

from __future__ import annotations

# Single source of truth for the package version. Bump on schema-affecting
# changes; recorded into the dataset card / provenance block at publish time.
__version__ = "0.1.0"

# Re-export the dict-based config surface so callers can do
# `from benchforge import load_config, cfg_get` without importing anything heavy.
from benchforge.config import (  # noqa: E402
    apply_env_overrides,
    cfg_get,
    load_config,
)

__all__ = ["__version__", "load_config", "cfg_get", "apply_env_overrides"]
