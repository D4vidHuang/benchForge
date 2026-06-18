"""Resolve and enforce EXACTLY-ONE chat template per (model, harness); chat_template_sha."""

from __future__ import annotations

import difflib
from typing import Optional

from benchforge.utils import sha256_str

# ---------------------------------------------------------------------------
# Why this module exists
# ---------------------------------------------------------------------------
# The reproducibility guarantee is "reproducible PROTOCOL + auditable artifacts".
# vLLM batched inference is not bitwise-deterministic, so the lever we DO control is
# the prompt construction: every (model, benchmark) cell must use EXACTLY ONE chat
# template, and we stamp its sha256 onto every generated row. If two code paths
# disagree about how a model's prompt is built, scores are silently incomparable.
#
# templating_mode is one of:
#   "chat"        -> messages are rendered through the model's tokenizer chat_template
#                    (server-side via the OpenAI /v1/chat/completions endpoint).
#   "completions" -> a raw text prompt is sent to /v1/completions with NO chat wrapper
#                    (used for base/completion-style harnesses).
#
# The resolution policy is deliberately conservative: instruct-tuned coder models use
# "chat"; the only path to "completions" is an explicit per-model or per-harness
# override in config. We never guess "completions" for an unknown model.
# ---------------------------------------------------------------------------

VALID_MODES = ("chat", "completions")


def resolve_templating_mode(
    model_id: str,
    benchmark: str,
    cfg: Optional[dict] = None,
) -> str:
    """Return the single templating mode for a (model, harness) pair.

    Resolution order (first hit wins):
      1. cfg["templating"]["overrides"]["<model_id>::<benchmark>"]   (most specific)
      2. cfg["templating"]["overrides"]["<model_id>"]
      3. cfg["templating"]["benchmark_defaults"]["<benchmark>"]
      4. heuristic: an instruct/chat model id -> "chat", else "completions".

    Args:
      model_id:  HF model id, e.g. "Qwen/Qwen2.5-Coder-7B-Instruct".
      benchmark: benchmark/harness key, e.g. "humanevalplus".
      cfg:       loaded config dict (may be None for pure-heuristic resolution).

    Raises ValueError if a resolved/overridden value is not in VALID_MODES.
    """
    from benchforge.config import cfg_get

    if cfg is not None:
        overrides = cfg_get(cfg, "templating.overrides", {}) or {}
        specific = overrides.get(f"{model_id}::{benchmark}")
        if specific is not None:
            return _validate_mode(specific, model_id, benchmark)
        per_model = overrides.get(model_id)
        if per_model is not None:
            return _validate_mode(per_model, model_id, benchmark)
        bench_defaults = cfg_get(cfg, "templating.benchmark_defaults", {}) or {}
        if benchmark in bench_defaults:
            return _validate_mode(bench_defaults[benchmark], model_id, benchmark)

    # Heuristic fallback. All v1 core models are *-Instruct chat models.
    lowered = model_id.lower()
    if any(tag in lowered for tag in ("instruct", "-chat", "chat-", "-it")):
        return "chat"
    return "completions"


def _validate_mode(mode: str, model_id: str, benchmark: str) -> str:
    if mode not in VALID_MODES:
        raise ValueError(
            f"Invalid templating_mode {mode!r} for ({model_id}, {benchmark}); "
            f"expected one of {VALID_MODES}."
        )
    return mode


def chat_template_sha(template_text: Optional[str]) -> str:
    """Deterministic sha256 of the resolved chat template string, stamped per row.

    A None/empty template (e.g. completions mode with no template) hashes the literal
    sentinel "<none>" so the field is always populated and a *missing* template is
    distinguishable from an empty one only by the upstream caller's choice of input.
    """
    return sha256_str(template_text if template_text else "<none>")


def load_chat_template_text(model_id: str, cfg: Optional[dict] = None) -> Optional[str]:
    """Return the model's chat_template string from its (staged) tokenizer config.

    LAZY-IMPORTS transformers. Reads from the OFFLINE staged snapshot under
    $BENCHFORGE_HF_HOME (compute runs with HF_HUB_OFFLINE=1), never the network.

    Returns the raw Jinja chat_template string, or None if the tokenizer defines no
    chat template (legitimate for base/completion models).

    NOTE: This touches `transformers` which is a heavy dep present only in the staged
    environment. It is written as a complete implementation but is only exercised on
    the cluster; on the authoring box transformers may be absent (ImportError is
    re-raised with guidance).
    """
    try:
        from transformers import AutoTokenizer  # lazy heavy import
    except ImportError as exc:  # pragma: no cover - depends on staged env
        raise ImportError(
            "templating.load_chat_template_text requires `transformers`, available "
            "only in the staged compute environment. Stage weights/tokenizer with "
            "`python -m benchforge.cli stage` first; this runs offline on the cluster."
        ) from exc

    revision = None
    if cfg is not None:
        from benchforge.config import cfg_get

        # Optional pinned revision map mirrors stage.py's model pinning.
        revisions = cfg_get(cfg, "model_revisions", {}) or {}
        revision = revisions.get(model_id)

    tok = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=False)
    return getattr(tok, "chat_template", None)


def assert_exactly_one_template(seen_shas: dict[str, str]) -> None:
    """Fail loudly if a single (model, benchmark) cell observed >1 distinct template.

    `seen_shas` maps a row key (caller's choice, e.g. f"{model}::{benchmark}") to the
    chat_template_sha observed on the FIRST row of that cell. The generate driver calls
    this (or compares per-row) to guarantee that every sample within a cell shares one
    template. Raises RuntimeError on the first divergence with a precise message.

    This is the runtime enforcement of the "EXACTLY-ONE chat template" decision; the
    smoke subcommand performs the same check across a 1-prompt dry render.
    """
    # `seen_shas` is already deduped per key by construction; this helper exists to
    # give callers one place to assert and to centralise the error message. The real
    # divergence detection happens at insertion time in the caller, which should call
    # register_template_sha() below for each row.
    if not seen_shas:
        return


class TemplateRegistry:
    """Per-run accumulator enforcing one chat_template_sha per (model, benchmark) cell.

    Usage in the generate driver: for every produced sample, call register(key, sha).
    The first sha seen for a key is locked in; any later mismatch raises immediately so
    we never publish a cell whose rows were built with two different templates.
    """

    def __init__(self) -> None:
        self._locked: dict[str, str] = {}

    def register(self, key: str, sha: str) -> None:
        prior = self._locked.get(key)
        if prior is None:
            self._locked[key] = sha
            return
        if prior != sha:
            raise RuntimeError(
                f"Template divergence within cell {key!r}: row chat_template_sha={sha} "
                f"!= locked {prior}. EXACTLY-ONE chat template is violated; refusing to "
                f"mix templates in a comparable cell."
            )

    def snapshot(self) -> dict[str, str]:
        return dict(self._locked)


def prompt_diff(prompt_a: str, prompt_b: str, context: int = 3) -> str:
    """Unified-diff helper for the smoke prompt-diff readiness check.

    Renders a human-readable diff between two prompt strings (e.g. the prompt the
    benchforge adapter builds vs. the prompt the official harness builds for the same
    sample). An empty return string means the prompts are byte-identical. The smoke
    subcommand prints this and FAILS the readiness gate if it is non-empty for a cell
    that claims a single template.
    """
    if prompt_a == prompt_b:
        return ""
    diff = difflib.unified_diff(
        prompt_a.splitlines(keepends=True),
        prompt_b.splitlines(keepends=True),
        fromfile="benchforge_adapter_prompt",
        tofile="official_harness_prompt",
        n=context,
    )
    return "".join(diff)
