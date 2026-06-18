"""benchForge harness package: the Adapter protocol, the ADAPTERS registry, and get_adapter()."""

from __future__ import annotations

# ---------------------------------------------------------------------------
# WHAT THIS MODULE IS
# ---------------------------------------------------------------------------
# Every benchmark in benchForge is wrapped by an *adapter* that satisfies the
# `Adapter` protocol below. Adapters mediate the STRICT GPU-generate / CPU-score
# decouple that the whole project is built around:
#
#   * generate(shard, client, cfg) -> list[dict]   runs on a GPU node, talks ONLY
#       to the local vLLM OpenAI-compatible /v1 endpoint (the `client` argument),
#       and emits one "sample" dict per (task_id, sample_index). It NEVER executes
#       generated code.
#
#   * score(samples, cfg) -> list[dict]            runs on a CPU node, INSIDE the
#       per-family CPU-only apptainer SIF, and executes the (hostile) generated
#       code through benchforge.sandbox.run_guarded. It emits one "result" dict per
#       input sample. It NEVER touches a GPU or the network (--net none).
#
#   * readiness_check(cfg) -> bool                 a cheap, offline, side-effect-free
#       gate that asserts the upstream harness + its frozen toolchain are importable
#       and correctly pinned inside the current SIF. Submitters call this BEFORE
#       enqueuing work for opt-in benchmarks (the Tier-A-extended smoke gate).
#
# The two payload dict SHAPES are FROZEN here (see SAMPLE_FIELDS / RESULT_FIELDS):
# they are exactly the columns of the published per-sample artifact. Adapters must
# produce these keys and nothing structurally divergent, so that aggregate / publish
# can treat all benchmarks uniformly.
#
# AUTHORED ON macOS, EXECUTED ON LINUX+CUDA+SLURM. Heavy upstream harnesses and the
# OpenAI client are LAZY-IMPORTED inside the methods (never at module import time) so
# that `plan`, `status`, manifest logic, and unit tests import cleanly off-cluster.
# Real harness internals are well-marked NotImplementedError stubs; the dict shapes,
# registry wiring, and CLI-visible surface are complete and runnable.

from typing import Any, Dict, List, Protocol, runtime_checkable


# ---------------------------------------------------------------------------
# FROZEN ARTIFACT SHAPES
# ---------------------------------------------------------------------------
# These tuples are the single source of truth for the per-sample / per-result
# schema. They mirror, exactly, the Parquet columns published to
# D4vidHuang/benchforge-results. Adapters build dicts with EXACTLY these keys via
# the make_sample() / make_result() helpers below. aggregate/publish rely on this.

SAMPLE_FIELDS: tuple[str, ...] = (
    "task_id",          # str   upstream problem identifier (benchmark-native)
    "scenario",         # str   sub-scenario (e.g. humanevalplus, cruxeval_i, lang tag)
    "prompt",           # str   the EXACT text/messages rendered to the model (audit)
    "raw_generation",   # str   verbatim model completion (no post-processing)
    "extracted_code",   # str   code carved out of raw_generation, ready to execute
    "sample_index",     # int   0-based index within the n samples for this task
    "stop_reason",      # str   "stop"|"length"|"eos_only"|"empty"|"refused"|"error"
    "n_input_tokens",   # int   prompt tokens reported by the serving engine
    "n_output_tokens",  # int   completion tokens reported by the serving engine
    "gen_seconds",      # float wall-clock seconds for this single generation
)

RESULT_FIELDS: tuple[str, ...] = (
    "task_id",          # str   joins back to the originating sample
    "scenario",         # str   carried through from the sample
    "sample_index",     # int   carried through from the sample
    "passed",           # bool  did this sample fully pass its acceptance criterion
    "per_test_results", # list[dict] one {name,status,...} per executed unit/test case
    "n_tests_passed",   # int   count of per_test_results entries with status=="passed"
    "score",            # float scalar score for this sample (1.0/0.0 for pass/fail
                        #       benchmarks; fractional for partial-credit ones)
)

# The set of legal stop_reason values. Generation MUST record empty / EOS-only /
# refused / errored completions EXPLICITLY (distinct from a *missing* row) so the
# boundary-integrity row-count reconciliation in manifest.reconcile_rowcount is sound.
STOP_REASONS: frozenset[str] = frozenset(
    {"stop", "length", "eos_only", "empty", "refused", "error"}
)


def make_sample(
    *,
    task_id: str,
    scenario: str,
    prompt: str,
    raw_generation: str,
    extracted_code: str,
    sample_index: int,
    stop_reason: str,
    n_input_tokens: int,
    n_output_tokens: int,
    gen_seconds: float,
) -> Dict[str, Any]:
    """Build a sample dict with EXACTLY the frozen SAMPLE_FIELDS keys (keyword-only).

    Centralising construction here means every adapter emits an identical shape and a
    typo becomes a TypeError at author time rather than a silent schema drift at
    publish time. `stop_reason` is validated against STOP_REASONS.
    """
    if stop_reason not in STOP_REASONS:
        raise ValueError(
            f"stop_reason {stop_reason!r} not in {sorted(STOP_REASONS)}"
        )
    return {
        "task_id": task_id,
        "scenario": scenario,
        "prompt": prompt,
        "raw_generation": raw_generation,
        "extracted_code": extracted_code,
        "sample_index": int(sample_index),
        "stop_reason": stop_reason,
        "n_input_tokens": int(n_input_tokens),
        "n_output_tokens": int(n_output_tokens),
        "gen_seconds": float(gen_seconds),
    }


def make_result(
    *,
    task_id: str,
    scenario: str,
    sample_index: int,
    passed: bool,
    per_test_results: List[Dict[str, Any]],
    n_tests_passed: int,
    score: float,
) -> Dict[str, Any]:
    """Build a result dict with EXACTLY the frozen RESULT_FIELDS keys (keyword-only)."""
    return {
        "task_id": task_id,
        "scenario": scenario,
        "sample_index": int(sample_index),
        "passed": bool(passed),
        "per_test_results": list(per_test_results),
        "n_tests_passed": int(n_tests_passed),
        "score": float(score),
    }


# ---------------------------------------------------------------------------
# THE ADAPTER PROTOCOL
# ---------------------------------------------------------------------------

@runtime_checkable
class Adapter(Protocol):
    """Structural protocol every benchmark adapter implements.

    Implementations are plain classes (one instance per benchmark) registered into
    ADAPTERS. They are intentionally stateless beyond pinned constants so a single
    instance can be reused across shards within a process.
    """

    name: str  # the benchmark key, MUST equal its ADAPTERS registry key

    def generate(self, shard: Any, client: Any, cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
        """GPU side. Render prompts for this shard's sample window, call the local
        vLLM /v1 endpoint via `client` (an OpenAI client), and return sample dicts
        (see make_sample). MUST NOT execute model output. `shard` is a
        benchforge.manifest.ShardEntry; cfg is the loaded config dict.
        """
        ...

    def score(self, samples: List[Dict[str, Any]], cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
        """CPU side, inside the family SIF. Execute each sample's extracted_code under
        benchforge.sandbox.run_guarded and return result dicts (see make_result).
        MUST NOT touch a GPU or the network.
        """
        ...

    def readiness_check(self, cfg: Dict[str, Any]) -> bool:
        """Offline, side-effect-free gate. Return True iff the pinned upstream harness
        and its frozen toolchain are importable/correct in the current environment.
        Opt-in adapters MAY raise (with a precise message) instead of returning False
        when a hard-pinned invariant is violated.
        """
        ...


# ---------------------------------------------------------------------------
# REGISTRY
# ---------------------------------------------------------------------------
# Adapters are registered lazily on first get_adapter() call. We import the concrete
# adapter modules inside _build_registry() (NOT at package import) so that importing
# `benchforge.harness` to read SAMPLE_FIELDS / the protocol never drags in any
# upstream-harness-specific module state. The registry maps benchmark key -> instance.

ADAPTERS: Dict[str, "Adapter"] = {}

# Benchmark keys, split by tier. v1 defaults are always live; the Tier-A-extended
# set is opt-in and only enqueued after its readiness_check passes the smoke gate.
DEFAULT_BENCHMARKS: tuple[str, ...] = (
    "humanevalplus",
    "mbppplus",
    "livecodebench",
    "cruxeval",
)
OPTIN_BENCHMARKS: tuple[str, ...] = (
    "bigcodebench",
    "multipl_e",
    "ds1000",
)
ALL_BENCHMARKS: tuple[str, ...] = DEFAULT_BENCHMARKS + OPTIN_BENCHMARKS


def _build_registry() -> None:
    """Populate ADAPTERS exactly once. Imports the concrete adapter modules here so
    that package import stays cheap and side-effect-free.
    """
    if ADAPTERS:
        return

    # Local imports: each module's own heavy deps remain lazy inside its methods.
    from .evalplus_adapter import EvalPlusAdapter
    from .livecodebench_adapter import LiveCodeBenchAdapter
    from .cruxeval_adapter import CruxEvalAdapter
    from .bigcodebench_adapter import BigCodeBenchAdapter
    from .multipl_e_adapter import MultiPLEAdapter
    from .ds1000_adapter import DS1000Adapter

    # EvalPlus serves two scenarios (humanevalplus, mbppplus) from one upstream
    # package, so we register one instance per scenario key with the scenario pinned.
    _register(EvalPlusAdapter(scenario="humanevalplus"))
    _register(EvalPlusAdapter(scenario="mbppplus"))

    _register(LiveCodeBenchAdapter())
    _register(CruxEvalAdapter())

    # Opt-in (Tier-A-extended).
    _register(BigCodeBenchAdapter())
    _register(MultiPLEAdapter())
    _register(DS1000Adapter())


def _register(adapter: "Adapter") -> None:
    """Insert an adapter, asserting its .name matches no existing key (no clobber)."""
    key = adapter.name
    if key in ADAPTERS:
        raise ValueError(f"duplicate adapter registration for benchmark {key!r}")
    ADAPTERS[key] = adapter


def get_adapter(benchmark: str) -> "Adapter":
    """Return the registered Adapter for `benchmark`, building the registry on demand.

    Raises KeyError with a helpful, enumerated message for an unknown key so a typo in
    a config's `benchmarks:` list fails loudly and legibly at plan/dispatch time.
    """
    _build_registry()
    try:
        return ADAPTERS[benchmark]
    except KeyError as exc:
        known = ", ".join(sorted(ADAPTERS))
        raise KeyError(
            f"no adapter registered for benchmark {benchmark!r}; known: {known}"
        ) from exc


def available_adapters() -> List[str]:
    """Sorted list of all registered benchmark keys (registry built on demand)."""
    _build_registry()
    return sorted(ADAPTERS)


__all__ = [
    "Adapter",
    "ADAPTERS",
    "get_adapter",
    "available_adapters",
    "make_sample",
    "make_result",
    "SAMPLE_FIELDS",
    "RESULT_FIELDS",
    "STOP_REASONS",
    "DEFAULT_BENCHMARKS",
    "OPTIN_BENCHMARKS",
    "ALL_BENCHMARKS",
]
