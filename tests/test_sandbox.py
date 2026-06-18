"""Unit tests for the INNER sandbox layer (benchforge.sandbox.run_guarded).

These prove the contract's two inner-layer guarantees actually hold:
  * a clean target returns its value (status "ok"),
  * a runaway (infinite loop) is force-killed by the PARENT-side wall-clock
    deadline (status "timeout") — not left to a defeatable in-child SIGALRM.

The RLIMIT_AS containment test only runs on Linux, because the Darwin kernel does
not honour RLIMIT_AS (documented in sandbox.py); on macOS it is skipped with a
clear reason rather than silently passing. Target callables are module-level so
the multiprocessing 'spawn' context can pickle them.
"""

from __future__ import annotations

import sys
import time

import pytest

from benchforge.sandbox import (
    STATUS_KILLED,
    STATUS_OK,
    STATUS_RLIMIT,
    STATUS_TIMEOUT,
    run_guarded,
)

_30GB = 30_000_000_000


# --- module-level (picklable) targets --------------------------------------
def _double(x):
    return x * 2


def _spin():
    while True:  # hostile: never returns; only the parent deadline stops it
        pass


def _hog():
    # Try to allocate far past the RLIMIT_AS cap; on Linux this raises
    # MemoryError (-> STATUS_RLIMIT) or the child is SIGKILLed (-> STATUS_KILLED).
    chunks = []
    for _ in range(200):
        chunks.append(bytearray(1_000_000_000))  # 1 GB each
    return len(chunks)


# --- tests ------------------------------------------------------------------
def test_clean_target_returns_value():
    out = run_guarded(_double, (21,), rlimit_as=0, rlimit_cpu=0, wall_clock_s=10, workers=1)
    assert out["status"] == STATUS_OK
    assert out["result"] == 42
    assert out["error"] is None
    assert out["wall_time_s"] >= 0.0


def test_infinite_loop_hits_wall_clock_kill():
    t0 = time.monotonic()
    out = run_guarded(_spin, (), rlimit_as=0, rlimit_cpu=0, wall_clock_s=2, workers=1)
    elapsed = time.monotonic() - t0
    assert out["status"] == STATUS_TIMEOUT
    # The parent must enforce the deadline (allow generous teardown slack).
    assert elapsed < 15.0


def test_workers_hint_is_recorded():
    out = run_guarded(_double, (5,), rlimit_as=0, rlimit_cpu=0, wall_clock_s=5, workers=8)
    assert out["workers_hint"] == 8


@pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="RLIMIT_AS is not enforced by the Darwin kernel; the real target is Linux.",
)
def test_address_space_limit_contains_memory_hog():
    out = run_guarded(
        _hog, (), rlimit_as=_30GB, rlimit_cpu=0, wall_clock_s=30, workers=1
    )
    assert out["status"] in (STATUS_RLIMIT, STATUS_KILLED)
    assert out["status"] != STATUS_OK
