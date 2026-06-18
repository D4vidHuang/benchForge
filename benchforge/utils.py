"""Low-level, pure-stdlib helpers shared across benchForge: filesystem atomics,
JSONL append/read, sha256 digests, and an ISO-8601 UTC timestamp.

This module is the durability foundation for the resume/preemption story: the
GPU generate path and CPU score path both append one JSON line per sample with
flush + fsync, and every "completed" marker / manifest is written via the
tmp -> fsync -> os.replace pattern so a requeued task never observes a torn
write (a renamed file is either the old or the new content, never half of
either). Everything here is stdlib-only so the module imports clean on macOS,
on a login node, and in CI — no torch, no vllm, no datasets.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Union

# A path-like accepted by every helper below.
PathLike = Union[str, "os.PathLike[str]", Path]


# --------------------------------------------------------------------------- #
# Timestamps
# --------------------------------------------------------------------------- #
def now_iso() -> str:
    """Return the current UTC time as an ISO-8601 string with a 'Z' suffix.

    Used to stamp provenance blocks, done markers, and result rows. Always UTC
    and timezone-aware so artifacts written on the login node and on compute
    nodes (whatever their local TZ) sort and compare consistently.
    """
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# --------------------------------------------------------------------------- #
# Filesystem
# --------------------------------------------------------------------------- #
def ensure_dir(path: PathLike) -> Path:
    """``mkdir -p`` the directory at ``path`` and return it as a ``Path``.

    Idempotent (``exist_ok=True``). Callers pass the *directory* they want to
    exist; the atomic writers below use this on a file's parent dir.
    """
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def fsync_path(path: PathLike) -> None:
    """fsync the file (or directory) at ``path`` so its data/metadata is durable.

    For a directory this fsyncs the directory entry itself, which is what makes
    a preceding ``os.replace`` durable across a crash (the rename is recorded in
    the parent dir, not the file). Directory fsync is best-effort: some
    platforms (notably not Linux, but defensively everywhere) reject opening a
    directory for fsync, so we swallow the resulting error rather than fail a
    run over a durability nicety. On Linux + the DAIC shared FS this is a real
    fsync.
    """
    p = Path(path)
    if p.is_dir():
        # O_RDONLY directory fd, fsync, close. Best-effort across platforms.
        try:
            fd = os.open(str(p), os.O_RDONLY)
        except OSError:
            return
        try:
            os.fsync(fd)
        except OSError:
            pass
        finally:
            os.close(fd)
        return
    # Regular file: open, fsync, close.
    with open(p, "rb") as fh:
        os.fsync(fh.fileno())


def _atomic_write(path: PathLike, data: bytes) -> None:
    """Core tmp -> write -> flush -> fsync -> os.replace -> fsync(dir) primitive.

    The temp file is created in the SAME directory as the target so ``os.replace``
    is an atomic intra-filesystem rename (a cross-device rename is not atomic).
    The parent dir is fsynced after the rename so the new dentry is durable.
    """
    p = Path(path)
    parent = p.parent if str(p.parent) else Path(".")
    ensure_dir(parent)
    fd, tmp = tempfile.mkstemp(dir=str(parent), prefix=".tmp-", suffix=".swap")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, p)  # atomic on POSIX within the same filesystem
        # Make the rename itself durable by fsyncing the containing directory.
        try:
            fsync_path(parent)
        except OSError:
            pass
    finally:
        # If os.replace succeeded, tmp is gone; this only cleans up on failure.
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def atomic_write_bytes(path: PathLike, data: bytes) -> None:
    """Atomically write ``data`` to ``path`` (tmp -> fsync -> rename -> dir fsync).

    A concurrent reader sees either the previous file or the complete new file,
    never a partial write. Used for manifests, done markers, and any
    write-once-replace artifact.
    """
    _atomic_write(path, data)


def atomic_write_text(path: PathLike, text: str) -> None:
    """Atomic UTF-8 text write (see :func:`atomic_write_bytes`)."""
    _atomic_write(path, text.encode("utf-8"))


# --------------------------------------------------------------------------- #
# JSONL append / read (the per-sample row log)
# --------------------------------------------------------------------------- #
def append_jsonl(path: PathLike, obj: object) -> None:
    """Append exactly one JSON line for ``obj`` to ``path``, then flush + fsync.

    This is the append-only durability primitive behind gen/<id>/samples.jsonl
    and score/<id>/results.jsonl. We open in append mode, write a single
    ``json.dumps(obj)`` followed by ``\\n``, flush the Python buffer, and fsync
    the file descriptor so a power loss / preemption immediately after the call
    cannot lose a row that we have already treated as committed.

    ``json.dumps`` uses ``ensure_ascii=False`` (so non-ASCII generated code is
    written verbatim, not \\uXXXX-escaped) and ``sort_keys=True`` (so byte-for-
    byte stable rows aid auditing/diffing). The object MUST be JSON-serializable;
    no default encoder is supplied so a non-serializable value fails loudly
    rather than silently stringifying.
    """
    p = Path(path)
    parent = p.parent if str(p.parent) else Path(".")
    ensure_dir(parent)
    line = json.dumps(obj, ensure_ascii=False, sort_keys=True)
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(line)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())


def read_jsonl(path: PathLike) -> Iterator[dict]:
    """Yield one parsed dict per non-empty line of the JSONL file at ``path``.

    A generator so a multi-GB samples log can be streamed without loading it all
    into memory. Tolerant of a torn final line (a crash mid-append): if the last
    line fails to parse AND the file does not end in a newline, that trailing
    partial line is silently skipped — only fully-flushed lines are trusted.
    Any OTHER malformed line raises, because a corrupt interior row is a real
    data integrity problem, not an expected resume artifact. A missing file
    yields nothing (callers treat "no rows yet" the same as "no file yet").
    """
    p = Path(path)
    if not p.exists():
        return
    with open(p, "r", encoding="utf-8") as fh:
        lines = fh.readlines()
    if not lines:
        return
    ends_with_newline = lines[-1].endswith("\n")
    last_idx = len(lines) - 1
    for i, raw in enumerate(lines):
        s = raw.strip()
        if not s:
            continue
        try:
            yield json.loads(s)
        except json.JSONDecodeError:
            # Only forgive a torn final line (crash during fsync'd append).
            if i == last_idx and not ends_with_newline:
                return
            raise


# --------------------------------------------------------------------------- #
# Hashing
# --------------------------------------------------------------------------- #
def sha256_str(s: str) -> str:
    """Hex sha256 of a string (UTF-8 encoded).

    Used for content-addressing small strings: chat-template text
    (chat_template_sha), prompt bodies, sample keys, etc.
    """
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_file(path: PathLike) -> str:
    """Hex sha256 of a file's bytes, read in fixed-size chunks.

    Used to fingerprint staged datasets / SIFs / config files for the
    provenance block without loading the whole file into memory.
    """
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()
