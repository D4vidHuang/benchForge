"""DS-1000 adapter (OPT-IN): data-science codegen, scored against staged DS libraries."""

from __future__ import annotations

# ---------------------------------------------------------------------------
# UPSTREAM PIN
# ---------------------------------------------------------------------------
# Official harness: DS-1000 (https://github.com/xlang-ai/DS-1000), Lai et al. 2023,
# "DS-1000: A Natural and Reliable Benchmark for Data Science Code Generation".
# Dataset: xlangai/DS-1000. OPT-IN (Tier-A-extended): only enqueued after
# readiness_check passes the smoke offline-toolchain gate.
#
# DS-1000 problems target SEVEN data-science libraries; scoring EXECUTES the generated
# snippet plus a problem-specific test that imports and exercises those libraries. They
# MUST be present (and version-consistent) inside the CPU SIF, because a numpy/pandas
# API drift silently changes pass/fail. readiness_check verifies the libs import AND
# (in the real impl) match the pinned versions before any work is queued.
#
#   *** PIN_ME ***  resolve from the SIF build manifest, then stamp into provenance.
DS1000_COMMIT_PIN = "PIN_ME_ds1000_commit_sha"  # scripts/build_sifs.sh
DS1000_DATASET_VERSION_PIN = "PIN_ME_ds1000_dataset_version"

from typing import Any, Dict, List

from . import make_result, make_sample

_NAME = "ds1000"

# The DS-1000 libraries (also the per-library scenario tags: "ds1000:<lib>").
DS1000_LIBRARIES: tuple[str, ...] = (
    "numpy",
    "pandas",
    "scipy",
    "sklearn",       # imported as sklearn; pip name scikit-learn
    "tensorflow",
    "pytorch",       # imported as torch; the DS-1000 tag is "Pytorch"
    "matplotlib",
)

# Map a DS-1000 library tag to the python import module name used to probe presence.
# Fully concrete so readiness_check is a real, off-cluster-runnable import probe.
_IMPORT_NAME: Dict[str, str] = {
    "numpy": "numpy",
    "pandas": "pandas",
    "scipy": "scipy",
    "sklearn": "sklearn",
    "tensorflow": "tensorflow",
    "pytorch": "torch",
    "matplotlib": "matplotlib",
}

# DS-1000 "perturbation" insertion modes; both are completion-style. Selection is
# config-driven at plan time. Kept as metadata so the artifact can separate them.
DS1000_MODES: tuple[str, ...] = ("Insertion", "Completion")


def _enabled_libraries(cfg: Dict[str, Any]) -> List[str]:
    """Resolve the enabled DS-1000 library subset from config (default = all seven),
    intersected with DS1000_LIBRARIES and kept in canonical order for determinism.
    Pure, off-cluster-runnable helper.
    """
    from benchforge.config import cfg_get

    requested = cfg_get(cfg, "benchmarks_config.ds1000.libraries", list(DS1000_LIBRARIES))
    requested_set = set(requested) if requested else set(DS1000_LIBRARIES)
    return [lib for lib in DS1000_LIBRARIES if lib in requested_set]


class DS1000Adapter:
    """Opt-in adapter for DS-1000 data-science code generation."""

    name = _NAME

    # -- generation (GPU node, local vLLM /v1 only) -------------------------

    def generate(self, shard: Any, client: Any, cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Render the DS-1000 prompt for the shard's window, sample from local vLLM,
        extract the snippet, and return sample dicts.

        REAL IMPLEMENTATION (frozen at DS1000_COMMIT_PIN) must:
          1. Lazy-import the staged loader (xlangai/DS-1000 parquet, offline). Each row
             carries: prompt, reference_code, the test code, the library tag, and the
             perturbation mode (Insertion/Completion). Slice to
             [shard.sample_start, shard.sample_end); optionally restrict to the shard's
             library scenario "ds1000:<lib>".
          2. Render under shard.templating_mode. DS-1000 prompts are already
             completion-shaped (often with an explicit "BEGIN SOLUTION ... END SOLUTION"
             frame); preserve that exactly. Pin sampling from cfg (greedy temp 0.0 /
             sampled), seed = shard.seed. Call the OpenAI `client`.
          3. For EACH choice build a sample via make_sample():
               - task_id        = DS-1000 problem id (its integer index / "<lib>/<n>")
               - scenario       = "ds1000:<lib>"
               - prompt / raw_generation / sample_index / stop_reason /
                 n_input_tokens / n_output_tokens / gen_seconds as elsewhere
               - extracted_code = the snippet carved from the BEGIN/END SOLUTION frame
                 with the pinned DS-1000 extractor; "" carve -> stop_reason
          No disk IO, no code execution here.
        """
        raise NotImplementedError(
            "DS1000Adapter.generate is a cluster stub. Real impl: lazy-import the "
            "DS-1000 dataset (frozen at DS1000_COMMIT_PIN), render the completion-style "
            "prompt, sample from the local vLLM /v1 via `client`, carve the BEGIN/END "
            "SOLUTION snippet, and return make_sample(...) dicts. Off-cluster this "
            "raises by design."
        )

    # -- scoring (CPU node, inside the SIF, --net none, staged DS libs) -----

    def score(self, samples: List[Dict[str, Any]], cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Execute each sample's snippet plus its DS-1000 test under
        benchforge.sandbox.run_guarded against the STAGED data-science libraries.

        REAL IMPLEMENTATION (frozen at DS1000_COMMIT_PIN) must:
          1. Lazy-import per task_id the DS-1000 test program (the official
             `test_execution` / `test_string` harness for the row). DS-1000 tests
             import the target library (numpy/pandas/etc.) and assert structural +
             value equivalence to the reference solution — so the libraries MUST be the
             pinned versions inside the SIF (see readiness_check).
          2. For each sample, splice extracted_code into the problem's program template
             and run it through benchforge.sandbox.run_guarded:
                 from benchforge.sandbox import run_guarded
                 run_guarded(
                     target=<ds1000 per-sample exec+test>,
                     args=(program_source, test_source, library_tag),
                     rlimit_as=cfg sandbox.rlimit_as_bytes,
                     rlimit_cpu=cfg sandbox.rlimit_cpu_seconds,
                     wall_clock_s=cfg sandbox.wall_clock_timeout_seconds,
                     workers=cfg sandbox.worker_count,
                 )
             DS-1000 snippets are hostile AND heavyweight (they allocate arrays / fit
             models); rlimit_as / rlimit_cpu matter especially here. --net none + the
             SIF binds are the boundary; tensorflow/torch threading is capped via the
             same rlimits and env (single-thread BLAS set by the SIF entrypoint).
          3. DS-1000 is single-test per problem. per_test_results:
               [{"name":"ds1000_test","status":"passed"|"failed"|"timeout"|"error",
                 "library": <tag>, "detail": <short>}].
          4. Return make_result() per sample:
               - passed         = the DS-1000 test asserted equivalence and exited 0
               - n_tests_passed = 1 if passed else 0
               - score          = 1.0 if passed else 0.0   (binary, per DS-1000)
        """
        raise NotImplementedError(
            "DS1000Adapter.score is a cluster stub. Real impl: inside the DS-1000 SIF, "
            "splice each snippet into its program template and run the official test "
            "via benchforge.sandbox.run_guarded against the staged DS libraries (frozen "
            "at DS1000_COMMIT_PIN), returning make_result(...). Off-cluster this raises "
            "by design."
        )

    # -- readiness (offline; staged data-science library probe) -------------

    def readiness_check(self, cfg: Dict[str, Any]) -> bool:
        """Return True iff the ds1000 harness is importable AND every ENABLED library is
        importable in the current environment.

        FULLY IMPLEMENTED and off-cluster-runnable: it genuinely import-probes each DS
        library via importlib.util.find_spec, which is exactly the staged-library check
        the smoke gate needs inside the SIF. On a bare macOS dev box most DS libs are
        absent, so this returns False there — correct: DS-1000 is not ready until the
        SIF stages them. The real impl additionally asserts each imported library's
        __version__ matches the pinned versions (a numpy/pandas drift flips pass/fail).
        """
        try:
            import importlib

            if importlib.util.find_spec("ds1000") is None:
                return False

            for lib in _enabled_libraries(cfg):
                module = _IMPORT_NAME.get(lib, lib)
                if importlib.util.find_spec(module) is None:
                    # An enabled DS library is missing from the environment -> NOT ready.
                    return False
        except Exception:
            return False
        return True


__all__ = [
    "DS1000Adapter",
    "DS1000_COMMIT_PIN",
    "DS1000_DATASET_VERSION_PIN",
    "DS1000_LIBRARIES",
    "DS1000_MODES",
]
