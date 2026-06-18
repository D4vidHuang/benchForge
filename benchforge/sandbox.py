"""Two-layer hostile-code sandbox: per-sample subprocess + rlimits + hard wall-clock kill."""

from __future__ import annotations

import builtins
import multiprocessing as mp
import os
import platform
import time
from typing import Any, Callable, Optional, Tuple

# ---------------------------------------------------------------------------
# DESIGN NOTES (read before touching this file)
# ---------------------------------------------------------------------------
# All generated code executed by the scoring stage is treated as HOSTILE.
#
# The contract specifies a TWO-LAYER sandbox:
#   OUTER layer  (the REAL security boundary): a CPU-only apptainer SIF launched
#                with `apptainer exec --net --network none`, read-only binds and a
#                scratch-only writable tmp. That outer boundary is established by
#                benchforge.score (it re-execs itself inside the SIF) and by
#                benchforge.images / scripts. It is NOT implemented in this module.
#   INNER layer  (best-effort, in this module): one multiprocessing.Process per
#                sample + resource.setrlimit(...) on the child + a HARD parent-side
#                wall-clock kill. This is defense-in-depth, not a primary boundary.
#
# reliability_guard() is an explicitly SOFT, in-process layer that disables a set of
# dangerous builtins / os calls inside the child. It is trivially bypassable (e.g.
# via importlib, ctypes, re-import) and MUST NOT be relied on for isolation. Its only
# purpose is to stop well-behaved-but-buggy benchmark code from nuking the worker's
# own filesystem/cwd. The apptainer + rlimit + `--net none` layers are the boundary.
#
# Parent-side wall-clock kill rationale: we deliberately DO NOT use signal.alarm /
# SIGALRM inside the child, because hostile code can install its own SIGALRM handler
# (or spin in a C extension that never returns to the Python signal check) and defeat
# it. Instead the *parent* process owns a monotonic deadline and force-terminates the
# child (SIGTERM then SIGKILL) from outside. The child cannot disarm the parent.
# ---------------------------------------------------------------------------


# Sentinels the child uses to report how it finished. The scorer maps these onto a
# per-sample `status` so that a timeout is never silently confused with a wrong answer.
STATUS_OK = "ok"
STATUS_EXCEPTION = "exception"
STATUS_TIMEOUT = "timeout"
STATUS_KILLED = "killed"  # non-zero exit / signal death with no payload (e.g. OOM/SIGKILL)
STATUS_RLIMIT = "rlimit"  # MemoryError or RLIMIT_CPU SIGXCPU surfaced as exception


def _apply_rlimits(rlimit_as: int, rlimit_cpu: int) -> None:
    """Apply address-space / CPU / stack / nofile / nproc limits to the CURRENT process.

    Called inside the child immediately before running the target. `resource` is a
    POSIX-only module; on the macOS authoring box this still imports, but several
    limits (notably RLIMIT_AS) are not honoured by the Darwin kernel. The real
    execution target is Linux, where these are enforced. Failures to set any single
    limit are swallowed (best-effort) so a platform that lacks one limit still runs
    the others.
    """
    try:
        import resource
    except Exception:
        # Non-POSIX (e.g. native Windows). Inner rlimit layer simply unavailable;
        # the outer apptainer/cgroup boundary is still in force on the real target.
        return

    def _set(which: int, soft: int, hard: Optional[int] = None) -> None:
        if hard is None:
            hard = soft
        try:
            resource.setrlimit(which, (soft, hard))
        except (ValueError, OSError):
            # Limit not supported / cannot raise above current hard limit. Ignore.
            pass

    # Address space (virtual memory). The headline memory cap.
    if rlimit_as and rlimit_as > 0:
        _set(resource.RLIMIT_AS, rlimit_as)
        # Data segment too, where the constant exists (belt and braces).
        if hasattr(resource, "RLIMIT_DATA"):
            _set(resource.RLIMIT_DATA, rlimit_as)
        # Stack: cap but keep it sane (min of request and 256 MiB) so legit deep
        # recursion in benchmark solutions does not trip before the AS cap.
        if hasattr(resource, "RLIMIT_STACK"):
            _set(resource.RLIMIT_STACK, min(rlimit_as, 256 * 1024 * 1024))

    # CPU seconds: kernel delivers SIGXCPU at soft, SIGKILL at hard. We leave a small
    # gap so the child can (in principle) catch SIGXCPU and exit cleanly as a timeout.
    if rlimit_cpu and rlimit_cpu > 0:
        _set(resource.RLIMIT_CPU, rlimit_cpu, rlimit_cpu + 1)

    # No new files of meaningful size: cap open file descriptors.
    if hasattr(resource, "RLIMIT_NOFILE"):
        _set(resource.RLIMIT_NOFILE, 256)

    # Cap the number of processes/threads the child may spawn (fork bomb guard).
    # Note: on Linux RLIMIT_NPROC is per-UID, so this also bounds sibling workers;
    # we keep it generous to avoid starving the worker pool, the real bound is the
    # apptainer cgroup pids controller on the cluster.
    if hasattr(resource, "RLIMIT_NPROC"):
        _set(resource.RLIMIT_NPROC, 4096)


def reliability_guard(max_as_bytes: int) -> None:
    """SOFT, in-process hardening run inside the child before executing hostile code.

    THIS IS NOT A SECURITY BOUNDARY. It is trivially defeatable (importlib re-import,
    ctypes, builtins restoration, etc.). It exists only to reduce the blast radius of
    *accidentally* destructive benchmark code (e.g. a solution that calls
    `shutil.rmtree('/')`) so that a misbehaving sample cannot trash the worker's own
    scratch dir or terminal. Modeled on the OpenAI HumanEval `reliability_guard`.

    Steps:
      * (re)apply an RLIMIT_AS cap as a second line behind _apply_rlimits,
      * neuter a set of filesystem / process / signalling builtins and os/shutil/
        subprocess entry points to no-ops or removals,
      * blank out a few environment knobs and disable tkinter.

    `max_as_bytes` mirrors sandbox.rlimit_as_bytes and is applied here too in case the
    guard is invoked on a code path that did not go through _apply_rlimits.
    """
    try:
        import resource

        if max_as_bytes and max_as_bytes > 0:
            for which in ("RLIMIT_AS", "RLIMIT_DATA", "RLIMIT_STACK"):
                lim = getattr(resource, which, None)
                if lim is not None:
                    try:
                        resource.setrlimit(lim, (max_as_bytes, max_as_bytes))
                    except (ValueError, OSError):
                        pass
    except Exception:
        pass

    # Suppress noisy faulthandler output on crash.
    try:
        import faulthandler

        faulthandler.disable()
    except Exception:
        pass

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    # Make any accidental network-config read fail closed-ish (cosmetic; --net none
    # is the real control).
    os.environ.pop("http_proxy", None)
    os.environ.pop("https_proxy", None)

    # Neuter dangerous builtins.
    builtins.exit = None  # type: ignore[assignment]
    builtins.quit = None  # type: ignore[assignment]

    # Process / filesystem mutation no-ops.
    _disable_os = [
        "kill", "system", "putenv", "remove", "removedirs", "rmdir", "fchdir",
        "setuid", "fork", "forkpty", "killpg", "rename", "renames", "truncate",
        "replace", "unlink", "fchmod", "fchown", "chmod", "chown", "chroot",
        "lchflags", "lchmod", "lchown", "getcwd", "chdir",
    ]
    for name in _disable_os:
        if hasattr(os, name):
            try:
                setattr(os, name, None)
            except Exception:
                pass

    try:
        import shutil

        shutil.rmtree = None  # type: ignore[assignment]
        shutil.move = None  # type: ignore[assignment]
        shutil.chown = None  # type: ignore[assignment]
    except Exception:
        pass

    try:
        import subprocess

        subprocess.Popen = None  # type: ignore[assignment]
    except Exception:
        pass

    # Disable GUI toolkits and help() (blocks on stdin).
    try:
        import sys

        sys.modules["tkinter"] = None  # type: ignore[assignment]
    except Exception:
        pass
    try:
        builtins.help = None  # type: ignore[assignment]
    except Exception:
        pass


def _child_entry(
    conn,
    target: Callable[..., Any],
    args: Tuple[Any, ...],
    rlimit_as: int,
    rlimit_cpu: int,
) -> None:
    """Top-level child function (must be picklable -> module level, not a closure).

    Applies rlimits + the soft guard, runs `target(*args)`, and ships a
    (status, payload) tuple back over the Pipe. Any exception is captured and
    classified rather than allowed to crash silently.
    """
    # FIRST: become a session/process-group leader so that any grandchildren the
    # hostile sample forks land in OUR group, and the parent's _terminate() can
    # killpg() this group WITHOUT ever signalling the parent's own group. This MUST
    # happen before reliability_guard() neuters os.* . On non-POSIX os.setsid is
    # absent; the per-process kill path still works there.
    try:
        if hasattr(os, "setsid"):
            os.setsid()
    except OSError:
        pass

    try:
        _apply_rlimits(rlimit_as, rlimit_cpu)
        reliability_guard(rlimit_as)
    except Exception:
        # Hardening failed; proceed anyway -- the outer SIF boundary still holds.
        pass

    try:
        result = target(*args)
        try:
            conn.send((STATUS_OK, result))
        except Exception:
            # Result not picklable: report a stringified stand-in.
            conn.send((STATUS_OK, repr(result)))
    except MemoryError as exc:
        conn.send((STATUS_RLIMIT, f"MemoryError: {exc}"))
    except SystemExit as exc:
        conn.send((STATUS_EXCEPTION, f"SystemExit: {exc}"))
    except BaseException as exc:  # noqa: BLE001 -- hostile code may raise anything
        import traceback

        conn.send((STATUS_EXCEPTION, traceback.format_exc()))
    finally:
        try:
            conn.close()
        except Exception:
            pass


# Use a fresh 'spawn' context so the child does NOT inherit imported hostile module
# state / fds from the parent and so behaviour matches the Linux target deterministically.
_MP_CTX = mp.get_context("spawn")


def run_guarded(
    target: Callable[..., Any],
    args: Tuple[Any, ...],
    rlimit_as: int,
    rlimit_cpu: int,
    wall_clock_s: int,
    workers: int,
) -> dict:
    """Run a single hostile `target(*args)` in an isolated child with a hard deadline.

    This is the INNER sandbox layer. It is invoked once per sample by the scorer,
    already inside the OUTER apptainer boundary.

    Args:
      target:       picklable top-level callable implementing the per-sample check
                    (e.g. "exec candidate + run unit tests, return bool/dict").
      args:         positional args forwarded to target (must be picklable).
      rlimit_as:    RLIMIT_AS/DATA bytes applied in the child (sandbox.rlimit_as_bytes).
      rlimit_cpu:   RLIMIT_CPU seconds applied in the child (sandbox.rlimit_cpu_seconds).
      wall_clock_s: PARENT-side hard wall-clock deadline in seconds
                    (sandbox.wall_clock_timeout_seconds). On expiry the child is
                    SIGTERM'd, then SIGKILL'd. This is the authoritative timeout.
      workers:      advisory pool size for the caller's outer fan-out. This function
                    runs ONE sample; `workers` is accepted to match the contract
                    signature and is recorded in the result for provenance but does
                    not itself spawn a pool (the scorer owns concurrency).

    Returns a dict:
      {
        "status": one of STATUS_*,
        "result": target return value (only when status == ok),
        "error":  traceback/message string (when not ok),
        "wall_time_s": float seconds the child ran,
        "exitcode": child exit code (int) or None,
        "workers_hint": workers,
      }

    Never raises for hostile-code failures; failures are returned as a status. Only
    genuinely unexpected harness bugs propagate.
    """
    parent_conn, child_conn = _MP_CTX.Pipe(duplex=False)
    proc = _MP_CTX.Process(
        target=_child_entry,
        args=(child_conn, target, args, rlimit_as, rlimit_cpu),
        daemon=True,
    )
    started = time.monotonic()
    proc.start()
    # Parent does not need the write end.
    child_conn.close()

    status = STATUS_KILLED
    result: Any = None
    error: Optional[str] = None
    payload_ready = False

    # Parent-owned hard deadline. We poll the pipe so we can react to either the child
    # finishing OR the deadline elapsing, whichever comes first.
    deadline = started + max(1, int(wall_clock_s))
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        # poll() returns True as soon as the child has sent its payload.
        if parent_conn.poll(min(remaining, 0.25)):
            try:
                status, payload = parent_conn.recv()
                if status == STATUS_OK:
                    result = payload
                else:
                    error = payload if isinstance(payload, str) else repr(payload)
                payload_ready = True
            except EOFError:
                # Child died without sending (e.g. SIGKILL from RLIMIT_AS/OOM).
                payload_ready = False
            break
        if not proc.is_alive():
            # Child exited without a payload on the pipe.
            break

    timed_out = (time.monotonic() >= deadline) and not payload_ready

    # Tear the child down hard if it is still alive (timeout or it died mid-send).
    if proc.is_alive():
        _terminate(proc)
    proc.join(timeout=5)
    if proc.is_alive():  # extremely stubborn: last-resort kill
        try:
            proc.kill()
        except Exception:
            pass
        proc.join(timeout=5)

    wall_time_s = time.monotonic() - started

    if not payload_ready:
        # No payload arrived. Decide why.
        if timed_out:
            status = STATUS_TIMEOUT
            error = f"wall-clock timeout after {wall_clock_s}s"
        else:
            # Died without payload: most likely RLIMIT_AS / OOM kill / SIGXCPU SIGKILL.
            ec = proc.exitcode
            status = STATUS_KILLED
            error = f"child died without result (exitcode={ec})"

    try:
        parent_conn.close()
    except Exception:
        pass

    return {
        "status": status,
        "result": result,
        "error": error,
        "wall_time_s": round(wall_time_s, 4),
        "exitcode": proc.exitcode,
        "workers_hint": workers,
        "platform": platform.system(),
    }


def _child_pgid(proc: "mp.process.BaseProcess") -> Optional[int]:
    """Return the child's OWN process-group id, but ONLY if it differs from ours.

    The child calls os.setsid() at entry, so a correctly-launched child leads its own
    group whose pgid == child pid. We refuse to return a group equal to the parent's
    own process group: signalling that would kill US (and the shell). This guard is the
    safety net that prevents a self-kill if setsid ever failed in the child.
    """
    if not (hasattr(os, "getpgid") and os.getpgid is not None and proc.pid):
        return None
    try:
        child_pg = os.getpgid(proc.pid)
        my_pg = os.getpgid(0)
        if child_pg == my_pg:
            # Child is in our group (setsid failed): do NOT killpg -- would kill parent.
            return None
        return child_pg
    except Exception:
        return None


def _terminate(proc: "mp.process.BaseProcess") -> None:
    """Best-effort escalating kill of a child process tree.

    SIGTERM first (give cooperative cleanup ~2s), then SIGKILL. On POSIX we signal the
    child's OWN process group (established via os.setsid in _child_entry) so any
    grandchildren the sample forked are reaped too -- but never the parent's group.
    """
    import signal

    pg = _child_pgid(proc)
    if pg is not None:
        try:
            os.killpg(pg, signal.SIGTERM)
        except Exception:
            pass
    try:
        proc.terminate()  # SIGTERM the child directly
    except Exception:
        pass
    proc.join(timeout=2)
    if proc.is_alive():
        pg = _child_pgid(proc)
        if pg is not None:
            try:
                os.killpg(pg, signal.SIGKILL)
            except Exception:
                pass
        try:
            proc.kill()  # SIGKILL
        except Exception:
            pass
