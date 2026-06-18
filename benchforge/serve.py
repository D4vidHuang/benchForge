"""vLLM serving lifecycle: apptainer exec --nv of a SIF running `vllm serve` on /v1."""

from __future__ import annotations

import os
import shlex
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional

from benchforge.config import cfg_get

# ---------------------------------------------------------------------------
# Serving model
# ---------------------------------------------------------------------------
# ONE OpenAI-compatible /v1 endpoint per GEN shard. The server is `vllm serve`
# launched inside an apptainer SIF (engine.image, PRIMARY sm_120 nvcr vLLM image)
# with `apptainer exec --nv`. Harnesses are thin OpenAI clients pointed at
# http://127.0.0.1:<port>/v1.
#
# Per-shard pins (LOCKED): --dtype bfloat16, --max-model-len 16384,
# --gpu-memory-utilization 0.90, --max-num-seqs 64, --seed run.seed, --quantization none.
#
# The actual apptainer/vLLM launch only runs on the Linux+CUDA target. On the macOS
# authoring box there is no apptainer/GPU, so start_vllm_server BUILDS the exact
# command and, when BENCHFORGE_ALLOW_LOCAL_SERVE is unset, REFUSES to exec with a
# precise NotImplementedError describing what the real launch must verify. The command
# construction, env wiring, health polling and teardown are all fully implemented.
# ---------------------------------------------------------------------------


@dataclass
class ServerHandle:
    """Live handle to a started vLLM server (or a dry-run plan when proc is None)."""

    port: int
    model_id: str
    sif: str
    argv: List[str]
    proc: Optional[subprocess.Popen] = None
    log_path: Optional[Path] = None
    base_url: str = field(default="")
    started_at: float = field(default_factory=time.monotonic)

    def __post_init__(self) -> None:
        if not self.base_url:
            self.base_url = f"http://127.0.0.1:{self.port}/v1"


def _build_vllm_argv(cfg: dict, model_id: str, sif: str, port: int) -> List[str]:
    """Construct the full `apptainer exec --nv <sif> vllm serve ...` argv (no exec).

    Pulls every pinned flag from config so the leaderboard provenance and the live
    server cannot drift. Served model name is forced to the bare model_id so OpenAI
    clients can address it deterministically.
    """
    hf_home = os.environ.get(
        "BENCHFORGE_HF_HOME", cfg_get(cfg, "paths.hf_home", "")
    )
    dtype = cfg_get(cfg, "engine.dtype", "bfloat16")
    quant = cfg_get(cfg, "engine.quantization", "none")
    max_model_len = int(cfg_get(cfg, "engine.max_model_len", 16384))
    gpu_mem_util = float(cfg_get(cfg, "engine.gpu_memory_utilization", 0.90))
    max_num_seqs = int(cfg_get(cfg, "engine.max_num_seqs", 64))
    seed = int(cfg_get(cfg, "run.seed", 1234))

    # apptainer side: --nv for GPU, --cleanenv to start from a known env, bind HF_HOME
    # read-only so the server reads staged weights offline, and pass the offline flags.
    apptainer = [
        "apptainer", "exec", "--nv", "--cleanenv",
        "--env", "HF_HUB_OFFLINE=1",
        "--env", "TRANSFORMERS_OFFLINE=1",
        "--env", f"HF_HOME={hf_home}",
    ]
    if hf_home:
        # Bind the staged HF cache read-only into the container at the same path.
        apptainer += ["--bind", f"{hf_home}:{hf_home}:ro"]
    apptainer += [sif]

    vllm = [
        "vllm", "serve", model_id,
        "--served-model-name", model_id,
        "--port", str(port),
        "--host", "127.0.0.1",
        "--dtype", dtype,
        "--max-model-len", str(max_model_len),
        "--gpu-memory-utilization", str(gpu_mem_util),
        "--max-num-seqs", str(max_num_seqs),
        "--seed", str(seed),
        # One GPU per gen shard (backfill citizenship).
        "--tensor-parallel-size", "1",
        # Single endpoint, no extra parallelism.
        "--disable-log-requests",
    ]
    if quant and quant.lower() != "none":
        vllm += ["--quantization", quant]

    # Pin a model revision into the env if the run config supplies one.
    revisions = cfg_get(cfg, "model_revisions", {}) or {}
    rev = revisions.get(model_id)
    if rev:
        vllm += ["--revision", rev]

    return apptainer + vllm


def start_vllm_server(cfg: dict, model_id: str, sif: str, port: int) -> ServerHandle:
    """Launch one vLLM /v1 server for `model_id` from `sif` on `port`; return a handle.

    Fully builds the apptainer+vLLM command and the offline env. Actual process spawn
    is GPU/cluster-only:
      * If BENCHFORGE_ALLOW_LOCAL_SERVE is unset (the macOS authoring case), this
        raises NotImplementedError AFTER assembling argv, documenting what the real
        launch must do (apptainer --nv present, SIF exists, GPU visible, port free).
      * On the target, set BENCHFORGE_ALLOW_LOCAL_SERVE=1 and it Popen()s the server,
        redirecting stdout/stderr to a per-port log under the run dir, then returns a
        live ServerHandle. Callers MUST wait_healthy() before issuing requests and
        stop_server() in a finally.
    """
    argv = _build_vllm_argv(cfg, model_id, sif, port)

    if not os.environ.get("BENCHFORGE_ALLOW_LOCAL_SERVE"):
        raise NotImplementedError(
            "start_vllm_server: GPU/cluster-only path. Real launch must (1) confirm "
            "`apptainer exec --nv` resolves and the SIF exists, (2) ensure exactly one "
            "RTX Pro 6000 (sm_120, 96GB) is visible via CUDA_VISIBLE_DEVICES, (3) ensure "
            f"port {port} is free, then Popen the assembled argv and stream logs.\n"
            f"Assembled argv:\n  {' '.join(shlex.quote(a) for a in argv)}\n"
            "Set BENCHFORGE_ALLOW_LOCAL_SERVE=1 on the Linux+CUDA target to enable."
        )

    # ---- target-only execution path (still safe to keep here) ----
    from benchforge.manifest import run_dir
    from benchforge.utils import ensure_dir

    logs_dir = ensure_dir(run_dir(cfg) / "serve_logs")
    log_path = logs_dir / f"vllm-{port}.log"
    env = dict(os.environ)
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("TRANSFORMERS_OFFLINE", "1")

    log_fh = open(log_path, "ab", buffering=0)
    proc = subprocess.Popen(
        argv,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=True,  # own process group so stop_server can kill the tree
    )
    return ServerHandle(
        port=port, model_id=model_id, sif=sif, argv=argv, proc=proc, log_path=log_path
    )


def wait_healthy(port: int, timeout: int) -> bool:
    """Poll the vLLM /health (and /v1/models) endpoint until ready or timeout.

    Returns True once the server answers a 200 on /health, else False after `timeout`
    seconds. Uses urllib (stdlib) so there is no hard third-party dep just to poll.
    Logs nothing; the caller decides what to do on False.
    """
    import urllib.error
    import urllib.request

    deadline = time.monotonic() + max(1, int(timeout))
    health_url = f"http://127.0.0.1:{port}/health"
    models_url = f"http://127.0.0.1:{port}/v1/models"
    while time.monotonic() < deadline:
        for url in (health_url, models_url):
            try:
                with urllib.request.urlopen(url, timeout=5) as resp:
                    if 200 <= resp.status < 300:
                        return True
            except (urllib.error.URLError, OSError):
                pass
        time.sleep(2.0)
    return False


def stop_server(handle: Optional[ServerHandle]) -> None:
    """Gracefully stop a vLLM server: SIGTERM the process group, then SIGKILL.

    Safe to call with None or a dry-run handle (proc is None). Closes the log file
    handle. Idempotent.
    """
    if handle is None or handle.proc is None:
        return
    proc = handle.proc
    try:
        if proc.poll() is None:
            # Kill the whole session group (apptainer + vllm children).
            try:
                import signal

                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except Exception:
                proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                try:
                    import signal

                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    proc.kill()
                proc.wait(timeout=10)
    finally:
        # Close the redirected log fd if we own one.
        for stream in (getattr(proc, "stdout", None), getattr(proc, "stderr", None)):
            try:
                if stream is not None:
                    stream.close()
            except Exception:
                pass


def openai_client(port: int) -> Any:
    """Return an OpenAI client bound to the local vLLM /v1 endpoint (lazy import).

    vLLM serves an OpenAI-compatible API; the api_key is a dummy (server ignores it).
    LAZY-IMPORTS `openai`; raises a precise ImportError if the package is absent so the
    failure is actionable rather than a bare ModuleNotFoundError.
    """
    try:
        import openai  # lazy import
    except ImportError as exc:
        raise ImportError(
            "serve.openai_client requires the `openai` package (thin client for the "
            "vLLM /v1 endpoint). Install it into the staged venv. This is the only "
            "client harnesses use to talk to the server."
        ) from exc

    base_url = f"http://127.0.0.1:{port}/v1"
    # openai>=1.x style client. api_key is required by the SDK but ignored by vLLM.
    return openai.OpenAI(base_url=base_url, api_key="EMPTY", max_retries=2, timeout=600.0)
