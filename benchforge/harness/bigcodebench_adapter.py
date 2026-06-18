"""BigCodeBench adapter (OPT-IN): vllm/openai generation, HARD-PINNED local execution only."""

from __future__ import annotations

# ---------------------------------------------------------------------------
# UPSTREAM PIN  +  HARD SAFETY PINS
# ---------------------------------------------------------------------------
# Official harness: BigCodeBench (https://github.com/bigcode-project/bigcodebench),
# Zhuo et al. 2024. Dataset: bigcode/bigcodebench. OPT-IN (Tier-A-extended): only
# enqueued after readiness_check passes the smoke offline-toolchain gate.
#
# TWO HARD, NON-NEGOTIABLE PINS for benchForge:
#   1. GENERATION backend is HARD-PINNED to the vllm/openai client path. BigCodeBench
#      can in principle call hosted APIs; benchForge forbids that — generation talks
#      ONLY to the local vLLM /v1 endpoint, exactly like every other adapter.
#   2. SCORING execution is HARD-PINNED to `--execution local`. BigCodeBench's default
#      execution can dispatch generated code to a REMOTE gradio evaluator or an e2b
#      cloud sandbox. Both are INTERNET I/O of HOSTILE CODE and are categorically
#      DISABLED here. Execution must run locally, inside the CPU SIF, under
#      benchforge.sandbox.run_guarded (--net none, rlimits, hard wall-clock kill).
#
# readiness_check RAISES (does not merely return False) if either remote execution
# backend is configured/selected, because silently degrading would either leak hostile
# code to a third party or violate the offline boundary. A loud failure is the only
# acceptable outcome.
#
#   *** PIN_ME ***  resolve from the SIF build manifest, then stamp into provenance.
BIGCODEBENCH_COMMIT_PIN = "PIN_ME_bigcodebench_commit_sha"  # scripts/build_sifs.sh
BIGCODEBENCH_DATASET_VERSION_PIN = "PIN_ME_bigcodebench_dataset_version"

# HARD pins — these strings are asserted, never read from mutable config.
GENERATION_BACKEND_PIN = "vllm"           # OpenAI-compatible local vLLM; NEVER hosted
EXECUTION_MODE_PIN = "local"              # NEVER "gradio", NEVER "e2b"
DISABLED_EXECUTION_BACKENDS = ("gradio", "e2b")  # remote — categorically forbidden

from typing import Any, Dict, List

from . import make_result, make_sample

_NAME = "bigcodebench"

# BigCodeBench ships two splits; benchForge keeps them as scenarios so the matrix and
# the artifact can separate them. (Subset selection is config-driven at plan time.)
BIGCODEBENCH_SCENARIOS = ("bigcodebench_complete", "bigcodebench_instruct")


class RemoteBackendForbidden(RuntimeError):
    """Raised when a remote (gradio/e2b) execution backend would be used. benchForge
    forbids shipping hostile generated code off-box; only `--execution local` inside
    the CPU SIF is permitted. This is a hard stop, never a soft degrade.
    """


class BigCodeBenchAdapter:
    """Opt-in adapter for BigCodeBench with hard local-only execution invariants."""

    name = _NAME

    # -- generation (GPU node, local vLLM /v1 ONLY) -------------------------

    def generate(self, shard: Any, client: Any, cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Render the BigCodeBench prompt for each task in this shard's window using
        the HARD-PINNED vllm/openai backend (the local endpoint via `client`), extract
        the solution, and return sample dicts.

        REAL IMPLEMENTATION (frozen at BIGCODEBENCH_COMMIT_PIN) must:
          1. Assert the generation backend is GENERATION_BACKEND_PIN ("vllm"); refuse
             any config attempt to point at a hosted API.
          2. Lazy-import the staged loader and the BigCodeBench prompt builder for the
             scenario (complete vs instruct). Read ONLY local parquet (offline). Slice
             to [shard.sample_start, shard.sample_end).
          3. For each task, render under shard.templating_mode, pin sampling from cfg
             (greedy temp 0.0 / sampled), seed = shard.seed, and call
             client.chat.completions.create / client.completions.create.
          4. For EACH choice build a sample via make_sample():
               - task_id        = BigCodeBench task id (e.g. "BigCodeBench/0")
               - scenario       = shard.scenario in BIGCODEBENCH_SCENARIOS
               - prompt / raw_generation / extracted_code / sample_index /
                 stop_reason / n_input_tokens / n_output_tokens / gen_seconds
                 exactly as the other adapters (BigCodeBench's pinned code sanitiser
                 carves the function/solution; empty carve -> stop_reason).
          No disk IO, no code execution here. Generation NEVER touches the network
          beyond the local loopback vLLM endpoint.
        """
        raise NotImplementedError(
            "BigCodeBenchAdapter.generate is a cluster stub. Real impl: assert "
            f"backend == {GENERATION_BACKEND_PIN!r}, lazy-import the BigCodeBench "
            "prompt builder (frozen at BIGCODEBENCH_COMMIT_PIN), sample from the local "
            "vLLM /v1 via `client`, and return make_sample(...) dicts. Off-cluster this "
            "raises by design."
        )

    # -- scoring (CPU node, inside the SIF, --execution local, --net none) --

    def score(self, samples: List[Dict[str, Any]], cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Execute each sample LOCALLY (HARD-PINNED `--execution local`) against the
        BigCodeBench per-task test suite under benchforge.sandbox.run_guarded.

        REAL IMPLEMENTATION (frozen at BIGCODEBENCH_COMMIT_PIN) must:
          1. Re-assert EXECUTION_MODE_PIN == "local" and that NO backend in
             DISABLED_EXECUTION_BACKENDS is configured; raise RemoteBackendForbidden
             otherwise. Never call the gradio client or the e2b SDK — those imports
             must not even be reachable on this path.
          2. Lazy-import the staged ground truth per task_id: the test module (a
             unittest/pytest harness exercising the task's required library calls) and
             any required local data fixtures (BigCodeBench tasks use real libraries —
             numpy/pandas/etc. — which MUST be present in the SIF; see readiness_check).
          3. For each sample, assemble the candidate (prompt prefix + extracted_code
             per the pinned convention) and run its test suite through
             benchforge.sandbox.run_guarded:
                 from benchforge.sandbox import run_guarded
                 run_guarded(
                     target=<bigcodebench local test runner>,
                     args=(candidate, test_module, fixtures),
                     rlimit_as=cfg sandbox.rlimit_as_bytes,
                     rlimit_cpu=cfg sandbox.rlimit_cpu_seconds,
                     wall_clock_s=cfg sandbox.wall_clock_timeout_seconds,
                     workers=cfg sandbox.worker_count,
                 )
             BigCodeBench code is HOSTILE and library-heavy; the SIF (--net none,
             read-only binds, scratch-only tmp) + rlimits are the boundary.
          4. per_test_results: one entry per test case in the task's suite,
             {"name": <test method>, "status": "passed"|"failed"|"timeout"|"error",
              "detail": <short>}.
          5. Return make_result() per sample:
               - passed         = all required tests passed
               - n_tests_passed = count(status=="passed")
               - score          = n_tests_passed / total_tests  (partial credit: the
                 fraction of the task's test suite that passed). passed remains the
                 strict all-pass boolean; score carries the partial-credit signal.
        """
        raise NotImplementedError(
            "BigCodeBenchAdapter.score is a cluster stub. Real impl: assert "
            f"execution == {EXECUTION_MODE_PIN!r} (raise RemoteBackendForbidden if any "
            f"of {DISABLED_EXECUTION_BACKENDS} is selected), run the task test suite "
            "per sample LOCALLY via benchforge.sandbox.run_guarded (frozen at "
            "BIGCODEBENCH_COMMIT_PIN), and return make_result(...) with partial-credit "
            "score. Off-cluster this raises by design."
        )

    # -- readiness (offline; RAISES on a forbidden remote backend) ----------

    def readiness_check(self, cfg: Dict[str, Any]) -> bool:
        """Gate BigCodeBench. RAISES RemoteBackendForbidden if a remote execution
        backend (gradio/e2b) is configured anywhere reachable; otherwise returns True
        iff the bigcodebench package is importable and local execution is pinned.

        Off-cluster-runnable: reads only cfg + importlib. The remote-backend assertion
        is fully implemented because it is a SAFETY invariant, not a cluster detail —
        it must fail loudly the moment a config tries to route hostile code off-box.
        """
        from benchforge.config import cfg_get

        # 1) HARD safety: refuse any configured remote execution backend.
        configured = cfg_get(cfg, "benchmarks_config.bigcodebench.execution", EXECUTION_MODE_PIN)
        if configured in DISABLED_EXECUTION_BACKENDS:
            raise RemoteBackendForbidden(
                f"BigCodeBench execution backend {configured!r} is forbidden in "
                f"benchForge. Remote backends {DISABLED_EXECUTION_BACKENDS} ship "
                f"HOSTILE generated code off-box and violate the --net none boundary. "
                f"Only EXECUTION_MODE_PIN=={EXECUTION_MODE_PIN!r} is permitted."
            )
        if configured != EXECUTION_MODE_PIN:
            raise RemoteBackendForbidden(
                f"BigCodeBench execution must be {EXECUTION_MODE_PIN!r}; got "
                f"{configured!r}. Refusing to proceed."
            )

        # 2) HARD safety: refuse a non-local generation backend.
        gen_backend = cfg_get(cfg, "benchmarks_config.bigcodebench.backend", GENERATION_BACKEND_PIN)
        if gen_backend != GENERATION_BACKEND_PIN:
            raise RemoteBackendForbidden(
                f"BigCodeBench generation backend must be {GENERATION_BACKEND_PIN!r} "
                f"(local vLLM /v1); got {gen_backend!r}. Refusing to proceed."
            )

        # 3) Soft readiness: package importable. (SIF-side smoke gate verifies the
        #    frozen SHA + that the heavy task libraries — numpy/pandas/etc. — and any
        #    fixtures are staged; see score() docstring.)
        try:
            import importlib

            if importlib.util.find_spec("bigcodebench") is None:
                return False
        except Exception:
            return False
        return True


__all__ = [
    "BigCodeBenchAdapter",
    "RemoteBackendForbidden",
    "BIGCODEBENCH_COMMIT_PIN",
    "BIGCODEBENCH_DATASET_VERSION_PIN",
    "GENERATION_BACKEND_PIN",
    "EXECUTION_MODE_PIN",
    "DISABLED_EXECUTION_BACKENDS",
    "BIGCODEBENCH_SCENARIOS",
]
