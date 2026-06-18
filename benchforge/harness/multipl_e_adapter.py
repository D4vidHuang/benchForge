"""MultiPL-E adapter (OPT-IN): fixed multilingual subset, per-language toolchain gate."""

from __future__ import annotations

# ---------------------------------------------------------------------------
# UPSTREAM PIN
# ---------------------------------------------------------------------------
# Official harness: MultiPL-E (https://github.com/nuprl/MultiPL-E), Cassano et al. 2023,
# "MultiPL-E: A Scalable and Extensible Approach to Benchmarking Neural Code
# Generation". Dataset: nuprl/MultiPL-E. OPT-IN (Tier-A-extended): only enqueued after
# readiness_check passes the smoke offline-toolchain gate.
#
# MultiPL-E translates HumanEval/MBPP into many target languages and EXECUTES the
# translated unit tests with each language's native toolchain. benchForge restricts to
# a FIXED, well-supported subset so the CPU SIF's compiler/runtime matrix is bounded
# and auditable. Each language needs its compiler/runtime present IN THE SIF; the
# per-language readiness probe below is what guarantees that before any work is queued.
#
#   *** PIN_ME ***  resolve from the SIF build manifest, then stamp into provenance.
MULTIPLE_COMMIT_PIN = "PIN_ME_multipl_e_commit_sha"  # scripts/build_sifs.sh
MULTIPLE_DATASET_VERSION_PIN = "PIN_ME_multipl_e_dataset_version"

import shutil
from typing import Any, Dict, List

from . import make_result, make_sample

_NAME = "multipl_e"

# FIXED language subset (the scenario tags). MultiPL-E uses these short codes; the
# scenario key is "multipl_e:<lang>".
SUPPORTED_LANGS: tuple[str, ...] = ("py", "js", "java", "cpp", "go", "rust", "ts")

# Per-language toolchain probe: the executables that MUST resolve on PATH inside the
# SIF for that language's translated tests to compile and run. readiness_check uses
# shutil.which on these — a fully-implemented, off-cluster-runnable check (it just
# reports what is or isn't on PATH wherever it runs).
LANG_TOOLCHAIN: Dict[str, tuple[str, ...]] = {
    "py":   ("python3",),
    "js":   ("node",),
    "ts":   ("node", "tsc"),       # transpile with tsc, run with node
    "java": ("javac", "java"),
    "cpp":  ("g++",),              # or clang++; the pinned SIF fixes which
    "go":   ("go",),
    "rust": ("rustc",),
}

# MultiPL-E source benchmarks (HumanEval / MBPP translations). Selection is config-
# driven at plan time; both are valid for any supported language.
MULTIPLE_SOURCES: tuple[str, ...] = ("humaneval", "mbpp")


def _enabled_langs(cfg: Dict[str, Any]) -> List[str]:
    """Resolve the enabled language subset from config, intersected with SUPPORTED_LANGS.

    Pure helper. Reads benchmarks_config.multipl_e.langs (default = full subset),
    drops any lang not in SUPPORTED_LANGS, and preserves the SUPPORTED_LANGS order for
    determinism. Off-cluster-runnable.
    """
    from benchforge.config import cfg_get

    requested = cfg_get(cfg, "benchmarks_config.multipl_e.langs", list(SUPPORTED_LANGS))
    requested_set = set(requested) if requested else set(SUPPORTED_LANGS)
    return [lang for lang in SUPPORTED_LANGS if lang in requested_set]


class MultiPLEAdapter:
    """Opt-in adapter for MultiPL-E over a fixed py/js/java/cpp/go/rust/ts subset."""

    name = _NAME

    # -- generation (GPU node, local vLLM /v1 only) -------------------------

    def generate(self, shard: Any, client: Any, cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Render the MultiPL-E prompt for the shard's (language, source) in its sample
        window, sample from local vLLM, extract the target-language solution, and
        return sample dicts.

        REAL IMPLEMENTATION (frozen at MULTIPLE_COMMIT_PIN) must:
          1. Parse shard.scenario as "multipl_e:<lang>" (or read shard's language
             field), assert <lang> in SUPPORTED_LANGS, and pick the MultiPL-E config
             "<source>-<lang>" (e.g. "humaneval-rust"). Lazy-import the staged loader
             (nuprl/MultiPL-E parquet, offline). Slice to
             [shard.sample_start, shard.sample_end). Each row carries the translated
             prompt, the per-language stop tokens, and the translated tests.
          2. Render under shard.templating_mode (the MultiPL-E prompt already embeds
             the target-language function signature + doctest comment). Pin sampling
             from cfg AND the row's language-specific stop sequences (MultiPL-E supplies
             `stop_tokens` per problem; pass them as the OpenAI `stop` param). seed =
             shard.seed. Call client.chat.completions.create / completions.create.
          3. For EACH choice build a sample via make_sample():
               - task_id        = MultiPL-E problem name (e.g. "HumanEval_0_has_close")
               - scenario       = "multipl_e:<lang>"
               - prompt / raw_generation / sample_index / stop_reason /
                 n_input_tokens / n_output_tokens / gen_seconds as elsewhere
               - extracted_code = the completion truncated at the language stop tokens
                 and assembled per the pinned MultiPL-E convention (prompt + completion
                 + test suffix is built at SCORE time, not here); "" carve -> stop_reason
          No disk IO, no code execution here.
        """
        raise NotImplementedError(
            "MultiPLEAdapter.generate is a cluster stub. Real impl: parse the language "
            "scenario, lazy-import the MultiPL-E <source>-<lang> config (frozen at "
            "MULTIPLE_COMMIT_PIN), sample from the local vLLM /v1 via `client` with the "
            "per-problem stop tokens, and return make_sample(...) dicts. Off-cluster "
            "this raises by design."
        )

    # -- scoring (CPU node, inside the SIF, --net none, native toolchains) --

    def score(self, samples: List[Dict[str, Any]], cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Compile (where needed) and run each sample's translated program with its
        NATIVE language toolchain under benchforge.sandbox.run_guarded.

        REAL IMPLEMENTATION (frozen at MULTIPLE_COMMIT_PIN) must:
          1. Per sample, recover the language from sample["scenario"] and re-assert its
             toolchain is present (defence in depth vs readiness_check) via
             shutil.which over LANG_TOOLCHAIN[lang]; a missing toolchain yields a
             status "error" per_test entry rather than a crash.
          2. Assemble the full MultiPL-E program: prompt + extracted_code + the
             translated test suffix from the staged row. For compiled languages
             (java/cpp/go/rust/ts) run the compile step THEN the run step, BOTH inside
             benchforge.sandbox.run_guarded; for interpreted languages (py/js) run
             directly:
                 from benchforge.sandbox import run_guarded
                 run_guarded(
                     target=<multipl_e per-sample compile+run for lang>,
                     args=(lang, program_source, LANG_TOOLCHAIN[lang]),
                     rlimit_as=cfg sandbox.rlimit_as_bytes,
                     rlimit_cpu=cfg sandbox.rlimit_cpu_seconds,
                     wall_clock_s=cfg sandbox.wall_clock_timeout_seconds,
                     workers=cfg sandbox.worker_count,
                 )
             Generated code in ANY language is hostile; the SIF (--net none, read-only
             binds, scratch-only writable tmp) + rlimits + hard wall-clock are the wall.
             Compilation itself runs under the same guard (a hostile program can abuse
             the compiler).
          3. MultiPL-E is single-suite per problem (the translated test block). Record
             per_test_results with a compile entry (compiled langs) + a run entry:
               [{"name":"compile","status":...}, {"name":"run","status":...}]
             A compile failure short-circuits to passed=False.
          4. Return make_result() per sample:
               - passed         = compiled (if applicable) AND the test block exited 0
               - n_tests_passed = count(status=="passed")
               - score          = 1.0 if passed else 0.0   (binary, per MultiPL-E)
        """
        raise NotImplementedError(
            "MultiPLEAdapter.score is a cluster stub. Real impl: inside the MultiPL-E "
            "SIF, compile (if needed) and run each translated program with its native "
            "toolchain via benchforge.sandbox.run_guarded (frozen at MULTIPLE_COMMIT_"
            "PIN) and return make_result(...). Off-cluster this raises by design."
        )

    # -- readiness (offline; per-language toolchain probe) ------------------

    def readiness_check(self, cfg: Dict[str, Any]) -> bool:
        """Return True iff the multipl_e harness is importable AND every ENABLED
        language's toolchain resolves on PATH (via shutil.which over LANG_TOOLCHAIN).

        FULLY IMPLEMENTED and off-cluster-runnable: it genuinely probes PATH wherever
        it runs, which is exactly the per-language toolchain verification the smoke gate
        needs inside the SIF. On macOS dev boxes most toolchains are absent, so this
        will return False there — that is correct: MultiPL-E is not ready until the SIF
        provides them.
        """
        # Soft package presence (the SIF-side smoke gate verifies the frozen SHA).
        try:
            import importlib

            # The pinned package exposes the multipl_e namespace.
            if importlib.util.find_spec("multipl_e") is None:
                return False
        except Exception:
            return False

        # Hard, real per-language toolchain probe over the ENABLED subset.
        for lang in _enabled_langs(cfg):
            tools = LANG_TOOLCHAIN.get(lang, ())
            for tool in tools:
                if shutil.which(tool) is None:
                    # Missing compiler/runtime for an enabled language -> NOT ready.
                    return False
        return True


__all__ = [
    "MultiPLEAdapter",
    "MULTIPLE_COMMIT_PIN",
    "MULTIPLE_DATASET_VERSION_PIN",
    "SUPPORTED_LANGS",
    "LANG_TOOLCHAIN",
    "MULTIPLE_SOURCES",
]
