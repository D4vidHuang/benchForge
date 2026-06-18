"""CruxEval adapter: cruxeval_i / cruxeval_o input-output prediction with light scoring."""

from __future__ import annotations

# ---------------------------------------------------------------------------
# UPSTREAM PIN
# ---------------------------------------------------------------------------
# Official harness: CruxEval (https://github.com/facebookresearch/cruxeval), Gu et al.
# 2024, "CRUXEval: A Benchmark for Code Reasoning, Understanding and Execution".
# Dataset: cruxeval-org/cruxeval (MIT), staged offline. Two scenarios:
#   cruxeval_i (INPUT prediction):  given f and an OUTPUT, predict an INPUT x such that
#                                   f(x) == output  =>  scored by EXECUTING f(x).
#   cruxeval_o (OUTPUT prediction): given f and an INPUT, predict f(input)
#                                   =>  scored by EXECUTING f(input) and comparing, OR
#                                       by canonical string-match against the gold.
#
#   *** PIN_ME ***  resolve from the SIF build manifest, then stamp into provenance.
CRUXEVAL_COMMIT_PIN = "PIN_ME_cruxeval_commit_sha"  # scripts/build_sifs.sh
CRUXEVAL_DATASET_VERSION_PIN = "PIN_ME_cruxeval_dataset_version"

import ast
from typing import Any, Dict, List, Optional, Tuple

from . import make_result, make_sample

# The two scenarios this adapter serves; both share one upstream dataset.
CRUXEVAL_SCENARIOS: Tuple[str, ...] = ("cruxeval_i", "cruxeval_o")
_NAME = "cruxeval"


def _normalize_literal(text: str) -> Optional[str]:
    """Canonicalise a Python literal string for robust string-match comparison.

    Pure, off-cluster-runnable. Parses `text` with ast.literal_eval and re-emits a
    canonical repr so that e.g. "[1,2]" and "[1, 2]" and "[1, 2,]" compare equal, and
    '"a"' vs "'a'" agree. Returns None when `text` is not a safe literal (caller then
    falls back to whitespace-stripped raw comparison or to execution-based scoring).
    Uses ast.literal_eval ONLY (no eval) — it never executes arbitrary code, so it is
    safe to call on the GPU side or in plain unit tests.
    """
    if text is None:
        return None
    stripped = text.strip()
    if not stripped:
        return None
    try:
        value = ast.literal_eval(stripped)
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return None
    return repr(value)


def string_match(prediction: str, gold: str) -> bool:
    """Light, pure string-match used by cruxeval_o as the cheap pre-check before/
    instead of execution. Fully implemented and unit-testable off-cluster.

    Compares canonicalised literals when both sides parse; otherwise falls back to a
    whitespace-stripped raw equality. This is intentionally conservative: a True here
    is confirmed by execution in score() for cruxeval_o; a False there always defers to
    execution so a formatting quirk never wrongly fails a correct prediction.
    """
    a = _normalize_literal(prediction)
    b = _normalize_literal(gold)
    if a is not None and b is not None:
        return a == b
    return prediction.strip() == gold.strip()


class CruxEvalAdapter:
    """Adapter for CruxEval, serving both cruxeval_i and cruxeval_o scenarios.

    Unlike EvalPlus (one adapter instance per scenario), CruxEval is registered once
    under the "cruxeval" key; the scenario is carried per-sample (and is driven by
    shard.scenario during generation), because the two scenarios share dataset rows and
    differ only in prompt direction and scoring direction.
    """

    name = _NAME

    # -- generation (GPU node, talks to local vLLM /v1 only) ----------------

    def generate(self, shard: Any, client: Any, cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Render the CruxEval prompt for shard.scenario (cruxeval_i OR cruxeval_o) for
        each row in this shard's window, sample from local vLLM, extract the predicted
        literal/expression, and return sample dicts.

        REAL IMPLEMENTATION (frozen at CRUXEVAL_COMMIT_PIN) must:
          1. Validate shard.scenario in CRUXEVAL_SCENARIOS (a CruxEval gen shard is
             scoped to exactly one direction). Lazy-import the staged loader (the
             cruxeval-org/cruxeval parquet via datasets.load_dataset offline) and slice
             rows to [shard.sample_start, shard.sample_end). Each row has: id, code
             (the function f), input, output.
          2. Build the prompt with the OFFICIAL CruxEval template for the direction:
               - cruxeval_i: show f and the desired OUTPUT, ask for an INPUT
                 (the canonical "assert f(??) == output" completion form).
               - cruxeval_o: show f and the INPUT, ask for the OUTPUT
                 (the canonical "assert f(input) == ??" completion form).
             Respect shard.templating_mode (chat default) and pin sampling from cfg
             (greedy temp 0.0 / sampled temp 0.2 n 10), seed = shard.seed.
          3. For EACH choice build a sample via make_sample():
               - task_id        = row id
               - scenario       = shard.scenario   (cruxeval_i | cruxeval_o)
               - prompt         = rendered prompt text (audit-exact)
               - raw_generation = choice content/text verbatim
               - extracted_code = the predicted literal/expression carved from the
                 completion with the pinned CruxEval extractor (the text between the
                 sentinel markers); "" carve -> stop_reason empty/eos_only/refused
               - sample_index   = choice index
               - stop_reason    = finish_reason mapped as elsewhere
               - n_input_tokens / n_output_tokens from response.usage
               - gen_seconds    = measured wall-clock for the single create() call
          No disk IO, no code execution here.
        """
        raise NotImplementedError(
            "CruxEvalAdapter.generate is a cluster stub. Real impl: lazy-import the "
            "cruxeval dataset (frozen at CRUXEVAL_COMMIT_PIN), render the direction-"
            "specific prompt for shard.scenario in cruxeval_i|cruxeval_o, sample from "
            "the local vLLM /v1 via `client`, and return make_sample(...) dicts. "
            "Off-cluster this raises by design."
        )

    # -- scoring (CPU node, inside the cruxeval SIF, --net none) -------------

    def score(self, samples: List[Dict[str, Any]], cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Score each sample by EXECUTION (and, for cruxeval_o, a string-match
        pre-check) under benchforge.sandbox.run_guarded, returning result dicts.

        REAL IMPLEMENTATION (frozen at CRUXEVAL_COMMIT_PIN) must:
          1. Lazy-import the staged ground truth keyed by task_id: the function source
             `code`, the gold `input`, and the gold `output`.
          2. For each sample, by sample["scenario"]:
               - cruxeval_o (OUTPUT prediction): build a tiny check program
                     <code>; assert repr(f(<gold_input>)) == <predicted_output>
                 and execute it via run_guarded; ALSO compute the cheap
                 string_match(predicted_output, gold_output). passed iff execution
                 confirms equality (string_match is recorded as a per_test detail and
                 used to short-circuit the cheap case, never to overrule execution).
               - cruxeval_i (INPUT prediction): build
                     <code>; assert f(<predicted_input>) == <gold_output>
                 and execute via run_guarded. passed iff f(predicted_input) equals the
                 gold output. (This is genuinely execution-only: there is no valid
                 string-match shortcut since many inputs satisfy the constraint.)
             Execution call shape:
                 from benchforge.sandbox import run_guarded
                 run_guarded(
                     target=<cruxeval per-sample check>,
                     args=(code, predicted, gold, sample["scenario"]),
                     rlimit_as=cfg sandbox.rlimit_as_bytes,
                     rlimit_cpu=cfg sandbox.rlimit_cpu_seconds,
                     wall_clock_s=cfg sandbox.wall_clock_timeout_seconds,
                     workers=cfg sandbox.worker_count,
                 )
             All generated predictions are hostile; the SIF + rlimits + --net none are
             the boundary even though CruxEval programs are small.
          3. per_test_results: a single executed check per sample, e.g.
               [{"name": "exec_assert", "status": "passed"|"failed"|"timeout"|"error",
                 "string_match": <bool|None>, "detail": <short>}].
          4. Return make_result() per sample:
               - passed         = execution confirmed equality
               - n_tests_passed = 1 if passed else 0
               - score          = 1.0 if passed else 0.0   (binary)
             Samples with empty/refused/error stop_reason score 0.0 with an explanatory
             per_test entry — never silently dropped.
        """
        raise NotImplementedError(
            "CruxEvalAdapter.score is a cluster stub. Real impl: inside the cruxeval "
            "SIF, execute the direction-appropriate assert per sample via "
            "benchforge.sandbox.run_guarded (frozen at CRUXEVAL_COMMIT_PIN), using "
            "string_match() only as a cheap pre-check for cruxeval_o, and return "
            "make_result(...). Off-cluster this raises by design."
        )

    # -- readiness (offline, side-effect-free) ------------------------------

    def readiness_check(self, cfg: Dict[str, Any]) -> bool:
        """Return True iff the `datasets` library is importable (CruxEval has no heavy
        runner package beyond the dataset + a small executor). Staged-parquet and
        frozen-SHA verification is the SIF-side smoke gate's job. Returns False rather
        than raising when absent.
        """
        try:
            import importlib

            if importlib.util.find_spec("datasets") is None:
                return False
        except Exception:
            return False
        return True


__all__ = [
    "CruxEvalAdapter",
    "CRUXEVAL_COMMIT_PIN",
    "CRUXEVAL_DATASET_VERSION_PIN",
    "CRUXEVAL_SCENARIOS",
    "string_match",
]
