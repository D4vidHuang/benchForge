"""LiveCodeBench adapter: code_generation_lite (PINNED release_v6) with contamination flags."""

from __future__ import annotations

# ---------------------------------------------------------------------------
# UPSTREAM PIN
# ---------------------------------------------------------------------------
# Official harness: LiveCodeBench (https://github.com/LiveCodeBench/LiveCodeBench),
# Jain et al. 2024, "LiveCodeBench: Holistic and Contamination Free Evaluation of LLMs
# for Code". We use ONLY the code_generation scenario via the lite dataset
# livecodebench/code_generation_lite, HARD-PINNED to release_v6 (LCB_RELEASE_PIN).
#
# Contamination-free is the whole point of LCB: every problem carries a publish/
# contest date. A problem is flagged contaminated for a given model when the problem
# was published on/before that model's training-data cutoff. benchForge stamps a
# per-sample contamination_flag and the headline aggregate is computed over the
# UNCONTAMINATED subset (publish/aggregate own that filter; here we just stamp it).
#
#   *** PIN_ME ***  resolve from the SIF build manifest, then stamp into provenance.
LIVECODEBENCH_COMMIT_PIN = "PIN_ME_livecodebench_commit_sha"  # scripts/build_sifs.sh
LCB_RELEASE_PIN = "release_v6"  # HARD pin; mirrors benchmarks_config.livecodebench.release

from datetime import date, datetime
from typing import Any, Dict, List, Optional

from . import make_result, make_sample

_SCENARIO = "livecodebench"  # single code-generation scenario in v1


# Per-model training-data cutoff dates used for the contamination window. These are
# the values that drive contamination_flag; date_window is "per-model" in config.
# Dates are best-effort public knowledge and are themselves audit-stamped, NOT silent.
#   *** PIN_ME ***  confirm each cutoff against the model card before publishing.
MODEL_CUTOFF_PIN: Dict[str, str] = {
    "Qwen/Qwen2.5-Coder-7B-Instruct": "PIN_ME_qwen25coder_cutoff",   # e.g. "2024-03-01"
    "Qwen/Qwen2.5-Coder-14B-Instruct": "PIN_ME_qwen25coder_cutoff",
    "Qwen/Qwen2.5-Coder-32B-Instruct": "PIN_ME_qwen25coder_cutoff",
    "Qwen/Qwen3-Coder-30B-A3B-Instruct": "PIN_ME_qwen3coder_cutoff",
    # optional models stamp their own cutoff when opted in; absent -> no flag (logged).
}


def _parse_iso_date(value: Optional[str]) -> Optional[date]:
    """Parse an ISO-8601 date or datetime string to a date; None / unparseable -> None.

    Tolerant of trailing 'Z', full timestamps, and bare YYYY-MM-DD. Returns None for a
    PIN_ME placeholder or any unparseable input so contamination computation degrades
    to "unknown" rather than crashing or silently mislabelling.
    """
    if not value or not isinstance(value, str):
        return None
    if value.startswith("PIN_ME"):
        return None
    text = value.strip()
    if not text:
        return None
    text = text.replace("Z", "+00:00")
    # Try full datetime first, then bare date.
    try:
        return datetime.fromisoformat(text).date()
    except ValueError:
        pass
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        return None


def compute_contamination_flag(
    problem_publish_date: Optional[str],
    model_cutoff_date: Optional[str],
) -> Optional[bool]:
    """Return the per-sample contamination_flag for one (problem, model) pair.

    Pure, fully implemented, off-cluster-runnable logic (unit-testable):
      * True  -> problem published ON OR BEFORE the model cutoff (potentially in the
                 training data => CONTAMINATED).
      * False -> problem published strictly AFTER the cutoff (clean).
      * None  -> either date is missing/unparseable (a PIN_ME placeholder, an absent
                 model cutoff, or a malformed problem date) => UNKNOWN. publish/
                 aggregate treat None conservatively (excluded from the clean headline)
                 and surface the count so it is never silently swept in.
    """
    pub = _parse_iso_date(problem_publish_date)
    cut = _parse_iso_date(model_cutoff_date)
    if pub is None or cut is None:
        return None
    return pub <= cut


class LiveCodeBenchAdapter:
    """Adapter for LiveCodeBench code_generation_lite, pinned to release_v6."""

    name = _SCENARIO

    # -- generation (GPU node, talks to local vLLM /v1 only) ----------------

    def generate(self, shard: Any, client: Any, cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Render the LCB code-generation prompt for each problem in this shard's
        window, sample from the local vLLM endpoint, extract the fenced solution, and
        return sample dicts WITH the contamination_flag stamped into prompt-side
        provenance metadata (the flag travels via the per-sample provenance the CLI
        merges, not as an extra SAMPLE_FIELDS column).

        REAL IMPLEMENTATION (frozen at LIVECODEBENCH_COMMIT_PIN) must:
          1. Lazy-import the LCB loader for the PINNED release:
                 from lcb_runner.utils.scenarios import Scenario
                 from lcb_runner.benchmarks import load_code_generation_dataset
             load load_code_generation_dataset(release_version=LCB_RELEASE_PIN) reading
             ONLY staged parquet (HF_HUB_OFFLINE=1). Slice to
             [shard.sample_start, shard.sample_end).
          2. For each problem, build the prompt with the official LCB code-generation
             formatter under shard.templating_mode (chat by default), pinning sampling
             from cfg (greedy temp 0.0 / sampled temp 0.2 n 10), seed = shard.seed.
             Call client.chat.completions.create / client.completions.create.
          3. For EACH choice, compute the contamination flag for THIS model:
                 flag = compute_contamination_flag(
                     problem.contest_date / problem.metadata["publish_date"],
                     MODEL_CUTOFF_PIN.get(shard.model_id),
                 )
             attach it to the per-sample provenance the CLI assembles.
          4. Build a sample via make_sample():
               - task_id        = problem question_id / platform-contest id
               - scenario       = "livecodebench"
               - prompt         = rendered prompt text (audit-exact)
               - raw_generation = choice content/text verbatim
               - extracted_code = LCB code extractor over raw_generation (fenced block
                 first, then heuristic fallback identical to the pinned harness); ""
                 carve -> stop_reason empty/eos_only/refused as appropriate
               - sample_index   = choice index
               - stop_reason    = finish_reason mapped as in evalplus_adapter
               - n_input_tokens / n_output_tokens from response.usage
               - gen_seconds    = measured wall-clock for the single create() call
          This method does NO disk IO and NO code execution.
        """
        raise NotImplementedError(
            "LiveCodeBenchAdapter.generate is a cluster stub. Real impl: lazy-import "
            f"the LCB loader at release {LCB_RELEASE_PIN} (frozen at "
            "LIVECODEBENCH_COMMIT_PIN), render the code-generation prompt, sample from "
            "the local vLLM /v1 via `client`, stamp contamination_flag via "
            "compute_contamination_flag(), and return make_sample(...) dicts. "
            "Off-cluster this raises by design."
        )

    # -- scoring (CPU node, inside the LCB SIF, --net none) ------------------

    def score(self, samples: List[Dict[str, Any]], cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Execute each sample's extracted_code against the LCB public+private test
        cases under benchforge.sandbox.run_guarded and return result dicts.

        REAL IMPLEMENTATION (frozen at LIVECODEBENCH_COMMIT_PIN) must:
          1. Lazy-import the LCB code-generation evaluator for the pinned release and
             load, per task_id, its test cases (LCB stores public + private tests, some
             base64+zlib-packed; unpack with the pinned helper). Determine each test's
             mode: "stdin" (run the program, feed stdin, diff stdout) or "functional"
             (call the named entry point and compare the return value).
          2. For each sample run EVERY test through benchforge.sandbox.run_guarded:
                 from benchforge.sandbox import run_guarded
                 run_guarded(
                     target=<lcb per-test runner>,
                     args=(extracted_code, test_input, expected_output, mode, entry),
                     rlimit_as=cfg sandbox.rlimit_as_bytes,
                     rlimit_cpu=cfg sandbox.rlimit_cpu_seconds,
                     wall_clock_s=cfg sandbox.wall_clock_timeout_seconds,
                     workers=cfg sandbox.worker_count,
                 )
             LCB enforces a per-problem time limit; honour it as the wall_clock_s floor.
             All generated code is hostile; the SIF + rlimits + --net none are the wall.
          3. LCB "passed" == passes ALL public AND private tests for the problem.
             per_test_results: one {"name": <"public_k"|"private_k">, "status":
             "passed"|"failed"|"timeout"|"error", "detail": <short>} per test.
          4. Return make_result() per sample:
               - passed         = all tests passed
               - n_tests_passed = count(status=="passed")
               - score          = 1.0 if passed else 0.0   (binary)
             Note: the contamination_flag does NOT alter scoring here; it filters the
             AGGREGATE at publish time. Scoring is contamination-agnostic by design.
        """
        raise NotImplementedError(
            "LiveCodeBenchAdapter.score is a cluster stub. Real impl: inside the LCB "
            "SIF run public+private tests (stdin/functional) per sample via "
            "benchforge.sandbox.run_guarded (frozen at LIVECODEBENCH_COMMIT_PIN) and "
            "return make_result(...) with passed == all tests passed. Off-cluster this "
            "raises by design."
        )

    # -- readiness (offline, side-effect-free) ------------------------------

    def readiness_check(self, cfg: Dict[str, Any]) -> bool:
        """Return True iff the LCB runner package is importable. (Staged release
        verification + frozen-SHA assertion is done by the SIF-side smoke gate.)
        Returns False rather than raising when absent, so a submitter can gate.
        """
        try:
            import importlib

            # The pinned package exposes the lcb_runner namespace.
            if importlib.util.find_spec("lcb_runner") is None:
                return False
        except Exception:
            return False
        return True


__all__ = [
    "LiveCodeBenchAdapter",
    "LIVECODEBENCH_COMMIT_PIN",
    "LCB_RELEASE_PIN",
    "MODEL_CUTOFF_PIN",
    "compute_contamination_flag",
]
