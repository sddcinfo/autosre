"""Filesystem locks for the model-swap machinery.

Two independent flock-based locks live here, one per file under
``~/.local/share/autosre/``:

* ``.swap.lock`` - held only by ``autosre model swap`` while a swap
                         is in progress (potentially several minutes).
* ``.workflows.lock`` - held only briefly by workflow registry mutators
                         (``register`` / ``renew`` / ``release``) for the
                         duration of a single JSON write.

The locks are independent on purpose (plan §1.1, P1 "swap lock deadlocks
preemption" fix): a long-running swap that is *waiting* for preemptible
workflows to yield must not be holding the same lock those workflows need
in order to release themselves.

Implementation notes:

* ``fcntl.flock`` is OS-level advisory locking. The kernel releases the
  lock automatically when the holding file descriptor is closed (clean
  exit, crash, or SIGKILL). This is the property that eliminates the
  stale-pidfile-after-pid-recycle hazard the previous design had.
* The lock files also carry advisory provenance - a single JSON record of
  ``{holder_pid, holder_start_ns, acquired_at}`` - for ``status`` /
  ``history`` observability. These bytes are NOT the source of truth; the
  source of truth is the kernel flock.
* :func:`is_swap_lock_held_by` queries ``/proc/locks`` to ask "is the
  swap lock currently held by THIS specific (pid, start_ns)?" This is the
  primitive that orphan-marker reconciliation (Layer 1.3) uses to decide
  whether a ``swap_in_progress`` marker still has a live owner.
"""

from __future__ import annotations

import contextlib
import errno
import fcntl
import json
import os
import time
from typing import TYPE_CHECKING

from .state import (
    proc_start_ns,
    swap_lock_file,
    workflows_lock_file,
)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


class LockTimeout(Exception):
    """The lock is currently held by another process."""


@contextlib.contextmanager
def _flock(path: Path, *, blocking: bool, timeout: float | None) -> Iterator[int]:
    """Acquire an exclusive flock on ``path``.

    Yields the open file descriptor; closing it (via the context manager's
    exit) releases the lock via the kernel.

    :param blocking:  If ``True``, wait up to ``timeout`` seconds (or
                      forever if ``timeout`` is ``None``). If ``False``,
                      try once and raise :class:`LockTimeout` immediately
                      on contention.
    :param timeout:   Seconds to wait when ``blocking=True``. Ignored when
                      ``blocking=False``.

    The path's parent dir is created if missing. After the lock is held,
    the provenance JSON (pid, start_ns, acquired_at) is written into the
    file so external tooling (``autosre model status``) can see who's
    holding it. The bytes are advisory - the kernel flock is authoritative.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        # Always use LOCK_NB and poll. fcntl.flock(LOCK_EX) without LOCK_NB
        # blocks forever inside the syscall - there is no syscall-level
        # timeout for advisory locks. Polling LOCK_NB at a small interval
        # gives us proper timeout semantics for blocking acquires.
        deadline = time.monotonic() + timeout if timeout is not None else None
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as exc:
                if exc.errno not in (errno.EWOULDBLOCK, errno.EAGAIN):
                    raise
                if not blocking:
                    raise LockTimeout(f"{path} is held by another process") from exc
                if deadline is not None and time.monotonic() >= deadline:
                    raise LockTimeout(
                        f"{path} still held after {timeout}s wait",
                    ) from exc
                time.sleep(0.05)

        provenance = {
            "holder_pid": os.getpid(),
            "holder_start_ns": proc_start_ns(os.getpid()),
            "acquired_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        try:
            os.ftruncate(fd, 0)
            os.lseek(fd, 0, os.SEEK_SET)
            os.write(fd, json.dumps(provenance).encode("utf-8"))
            os.fsync(fd)
        except OSError:
            # Provenance write is best-effort observability; if it fails
            # (read-only fs, etc.) the lock is still validly held.
            pass

        try:
            yield fd
        finally:
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


@contextlib.contextmanager
def swap_lock(*, blocking: bool = False, timeout: float | None = None) -> Iterator[int]:
    """Acquire ``.swap.lock`` exclusively. Held for the full duration of a swap.

    Non-blocking by default: callers want to fail fast (exit 2 `ELOCKED`)
    if another swap is already in progress.
    """
    with _flock(swap_lock_file(), blocking=blocking, timeout=timeout) as fd:
        yield fd


@contextlib.contextmanager
def workflows_lock(*, blocking: bool = True, timeout: float | None = 30.0) -> Iterator[int]:
    """Acquire ``.workflows.lock`` exclusively. Held only for one JSON write.

    Blocking with a generous timeout by default: registry mutators do not
    contend with anything long-running, so a brief wait is fine. Pass
    ``blocking=False`` to detect immediate contention in tests.
    """
    with _flock(workflows_lock_file(), blocking=blocking, timeout=timeout) as fd:
        yield fd


# ---------------------------------------------------------------------------
# Lock-holder identity probe (for orphan-marker reconciliation)
# ---------------------------------------------------------------------------


def _read_proc_locks() -> list[tuple[str, int, str]]:
    """Return ``(lock_kind, holder_pid, inode_field)`` rows from ``/proc/locks``.

    Format per row (Linux kernel):
        ``N: FLOCK  ADVISORY  WRITE 1234 fd:00:123456 0 EOF``
                                     pid    inode

    ``inode_field`` is the third-column device-and-inode triple
    ``maj:min:inode`` we use to match the lock against our file's inode.
    """
    from pathlib import Path

    rows: list[tuple[str, int, str]] = []
    try:
        with Path("/proc/locks").open("r", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) < 6:
                    continue
                lock_kind = parts[1]  # FLOCK / POSIX / OFDLCK
                try:
                    pid = int(parts[4])
                except ValueError:
                    continue
                inode_field = parts[5]
                rows.append((lock_kind, pid, inode_field))
    except FileNotFoundError:
        return []
    return rows


def _file_inode_number(path: Path) -> int | None:
    """Return the inode number of ``path`` (or None if it doesn't exist)."""
    try:
        return path.stat().st_ino
    except FileNotFoundError:
        return None


def _proc_lock_inode(field: str) -> int | None:
    """Parse the inode portion of a ``/proc/locks`` ``MAJ:MIN:INODE`` field."""
    parts = field.rsplit(":", 1)
    if len(parts) != 2:
        return None
    try:
        return int(parts[1])
    except ValueError:
        return None


def is_swap_lock_held_by(holder_pid: int, holder_start_ns: int) -> bool:
    """True iff ``.swap.lock`` is currently flock-held by this exact process generation.

    Used by orphan-marker reconciliation: the ``swap_in_progress`` marker
    in ``workflows.json`` is "live" only if its declared holder still
    holds the swap lock.

    The check has three parts:

    1. The holder pid still exists AND its ``starttime`` matches
       ``holder_start_ns`` - defeats pid recycling.
    2. ``/proc/locks`` shows a flock owned by ``holder_pid`` on the
       inode of ``.swap.lock`` - defeats the case where the holder pid
       is alive but has already cleanly released the lock.
    3. The lock kind is ``FLOCK`` (matches what :func:`swap_lock`
       acquires).
    """
    from .state import proc_is_live

    if not proc_is_live(holder_pid, holder_start_ns):
        return False
    target_inode = _file_inode_number(swap_lock_file())
    if target_inode is None:
        return False
    for kind, pid, field in _read_proc_locks():
        if kind != "FLOCK" or pid != holder_pid:
            continue
        if _proc_lock_inode(field) == target_inode:
            return True
    return False
