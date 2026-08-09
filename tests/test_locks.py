"""Tests for ``autosre/locks.py``.

Covers the Layer 1.2 contract:

* :func:`swap_lock` / :func:`workflows_lock` acquire/release semantics
* Non-blocking contention raises :class:`LockTimeout`
* The kernel releases the flock automatically on process exit / SIGKILL -
  this is the regression test for the "stale lock after pid recycle" P1.
* :func:`is_swap_lock_held_by` correctly identifies a live holder vs. an
  orphaned/released marker - building block for Layer 1.3's marker
  reconciliation.
"""

from __future__ import annotations

import multiprocessing
import os
import signal
import time
from typing import TYPE_CHECKING

import pytest

from autosre.locks import (
    LockTimeout,
    is_swap_lock_held_by,
    swap_lock,
    workflows_lock,
)
from autosre.state import proc_start_ns, swap_lock_file, workflows_lock_file

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(autouse=True)
def _isolate_xdg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))


# ---------------------------------------------------------------------------
# Helpers for spawning a subprocess that holds the lock
# ---------------------------------------------------------------------------


def _hold_swap_lock_target(
    xdg_data_home: str, started_path: str, stop_path: str
) -> None:  # pragma: no cover - executed in child
    """Child target: acquire the swap lock and block until ``stop_path`` exists."""
    os.environ["XDG_DATA_HOME"] = xdg_data_home
    # Re-import so the child uses the freshly-set XDG path.
    from pathlib import Path

    from autosre.locks import swap_lock as child_swap_lock

    with child_swap_lock():
        Path(started_path).touch()
        while not Path(stop_path).exists():
            time.sleep(0.05)


def _start_holder(
    tmp_path: Path,
    target: object,
) -> tuple[multiprocessing.Process, Path]:
    started = tmp_path / "holder.started"
    stop = tmp_path / "holder.stop"
    ctx = multiprocessing.get_context("fork")
    proc = ctx.Process(target=target, args=(str(tmp_path), str(started), str(stop)))
    proc.start()
    for _ in range(200):
        if started.exists():
            return proc, stop
        time.sleep(0.05)
    proc.terminate()
    proc.join()
    pytest.fail("holder process did not acquire lock in time")
    raise AssertionError("unreachable")


# ---------------------------------------------------------------------------
# swap_lock
# ---------------------------------------------------------------------------


class TestSwapLock:
    def test_acquire_release(self) -> None:
        with swap_lock() as fd:
            assert fd >= 0

    def test_nonblocking_raises_on_contention(self, tmp_path: Path) -> None:
        proc, stop = _start_holder(tmp_path, _hold_swap_lock_target)
        try:
            with pytest.raises(LockTimeout), swap_lock():
                pass
        finally:
            stop.touch()
            proc.join(timeout=5)

    def test_blocking_with_timeout(self, tmp_path: Path) -> None:
        proc, stop = _start_holder(tmp_path, _hold_swap_lock_target)
        try:
            t0 = time.monotonic()
            with pytest.raises(LockTimeout), swap_lock(blocking=True, timeout=0.5):
                pass
            elapsed = time.monotonic() - t0
            assert 0.4 <= elapsed <= 2.0, f"expected ~0.5s wait, got {elapsed:.2f}s"
        finally:
            stop.touch()
            proc.join(timeout=5)

    def test_blocking_succeeds_once_holder_releases(self, tmp_path: Path) -> None:
        proc, stop = _start_holder(tmp_path, _hold_swap_lock_target)
        release_after = tmp_path / "release.thread"
        release_after.touch()
        import threading

        def release_holder() -> None:
            time.sleep(0.2)
            stop.touch()

        t = threading.Thread(target=release_holder)
        t.start()
        try:
            with swap_lock(blocking=True, timeout=5.0):
                pass
        finally:
            t.join(timeout=5)
            proc.join(timeout=5)

    def test_provenance_record_written(self) -> None:
        with swap_lock():
            assert swap_lock_file().exists()
            import json

            data = json.loads(swap_lock_file().read_text())
            assert data["holder_pid"] == os.getpid()
            assert data["holder_start_ns"] == proc_start_ns(os.getpid())
            assert "acquired_at" in data

    def test_kernel_releases_lock_on_process_kill(self, tmp_path: Path) -> None:
        """The whole point of flock - kernel-released on exit, no stale-pid hazard.

        SIGKILL the holder, then verify a new acquire succeeds without
        any manual cleanup. Regression test for the previous design's
        pidfile-with-liveness-check approach.
        """
        proc, _stop = _start_holder(tmp_path, _hold_swap_lock_target)
        try:
            # Force-kill the holder; we never write to the stop file.
            assert proc.pid is not None
            os.kill(proc.pid, signal.SIGKILL)
            proc.join(timeout=5)
            # Lock should be acquirable now - the kernel released it.
            with swap_lock():
                pass
        finally:
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5)


# ---------------------------------------------------------------------------
# workflows_lock
# ---------------------------------------------------------------------------


def _hold_workflows_lock_target(
    xdg_data_home: str, started_path: str, stop_path: str
) -> None:  # pragma: no cover - executed in child
    os.environ["XDG_DATA_HOME"] = xdg_data_home
    from pathlib import Path

    from autosre.locks import workflows_lock as child_workflows_lock

    with child_workflows_lock():
        Path(started_path).touch()
        while not Path(stop_path).exists():
            time.sleep(0.05)


class TestWorkflowsLock:
    def test_acquire_release(self) -> None:
        with workflows_lock() as fd:
            assert fd >= 0
        assert workflows_lock_file().exists()

    def test_two_holders_serialize(self, tmp_path: Path) -> None:
        proc, stop = _start_holder(tmp_path, _hold_workflows_lock_target)
        # Default is blocking with 30s timeout; we should get it after release.
        import threading

        def release_holder() -> None:
            time.sleep(0.2)
            stop.touch()

        t = threading.Thread(target=release_holder)
        t.start()
        try:
            with workflows_lock(blocking=True, timeout=5.0):
                pass
        finally:
            t.join(timeout=5)
            proc.join(timeout=5)

    def test_nonblocking_raises_on_contention(self, tmp_path: Path) -> None:
        proc, stop = _start_holder(tmp_path, _hold_workflows_lock_target)
        try:
            with pytest.raises(LockTimeout), workflows_lock(blocking=False):
                pass
        finally:
            stop.touch()
            proc.join(timeout=5)


# ---------------------------------------------------------------------------
# Two-lock independence (the Codex P1 regression)
# ---------------------------------------------------------------------------


class TestTwoLockIndependence:
    """Plan §1.1: ``.swap.lock`` and ``workflows.lock`` are independent.

    A long-running swap that is *waiting* (holding ``.swap.lock``) must not
    block ``workflow renew`` / ``release`` operations (which only need
    ``workflows.lock``). Without this independence, a preempted ppt-craft
    workflow could not release its registry entry, which would either
    timeout the swap or rely on TTL expiry.
    """

    def test_swap_lock_held_does_not_block_workflows_lock(self, tmp_path: Path) -> None:
        proc, stop = _start_holder(tmp_path, _hold_swap_lock_target)
        try:
            # While the child holds .swap.lock, we should be able to take
            # .workflows.lock immediately (non-blocking).
            with workflows_lock(blocking=False):
                pass
        finally:
            stop.touch()
            proc.join(timeout=5)

    def test_workflows_lock_held_does_not_block_swap_lock(self, tmp_path: Path) -> None:
        proc, stop = _start_holder(tmp_path, _hold_workflows_lock_target)
        try:
            with swap_lock(blocking=False):
                pass
        finally:
            stop.touch()
            proc.join(timeout=5)


# ---------------------------------------------------------------------------
# is_swap_lock_held_by - the orphan-marker reconciliation primitive
# ---------------------------------------------------------------------------


def _hold_swap_and_signal_pid_target(
    xdg_data_home: str, pid_path: str, stop_path: str
) -> None:  # pragma: no cover - executed in child
    """Child target: acquire swap lock, write pid+start_ns to ``pid_path``, block."""
    os.environ["XDG_DATA_HOME"] = xdg_data_home
    import json
    from pathlib import Path

    from autosre.locks import swap_lock as child_swap_lock
    from autosre.state import proc_start_ns as child_proc_start_ns

    with child_swap_lock():
        Path(pid_path).write_text(
            json.dumps({"pid": os.getpid(), "start_ns": child_proc_start_ns(os.getpid())})
        )
        while not Path(stop_path).exists():
            time.sleep(0.05)


class TestIsSwapLockHeldBy:
    def test_reports_live_holder(self, tmp_path: Path) -> None:
        import json

        pid_path = tmp_path / "holder.json"
        stop_path = tmp_path / "holder.stop"
        ctx = multiprocessing.get_context("fork")
        proc = ctx.Process(
            target=_hold_swap_and_signal_pid_target,
            args=(str(tmp_path), str(pid_path), str(stop_path)),
        )
        proc.start()
        for _ in range(200):
            if pid_path.exists():
                break
            time.sleep(0.05)
        else:
            proc.terminate()
            proc.join(timeout=5)
            pytest.fail("holder did not write pid in time")
        try:
            data = json.loads(pid_path.read_text())
            assert is_swap_lock_held_by(data["pid"], data["start_ns"]) is True
        finally:
            stop_path.touch()
            proc.join(timeout=5)

    def test_reports_false_after_holder_exits(self, tmp_path: Path) -> None:
        import json

        pid_path = tmp_path / "holder.json"
        stop_path = tmp_path / "holder.stop"
        ctx = multiprocessing.get_context("fork")
        proc = ctx.Process(
            target=_hold_swap_and_signal_pid_target,
            args=(str(tmp_path), str(pid_path), str(stop_path)),
        )
        proc.start()
        for _ in range(200):
            if pid_path.exists():
                break
            time.sleep(0.05)
        data = json.loads(pid_path.read_text())
        stop_path.touch()
        proc.join(timeout=5)
        # The holder exited cleanly; lock is released; the recorded pid+start_ns
        # is no longer the active holder.
        assert is_swap_lock_held_by(data["pid"], data["start_ns"]) is False

    def test_reports_false_for_dead_pid(self) -> None:
        # PID 2^22 is well above the default kernel max.
        assert is_swap_lock_held_by(4_194_303, 1) is False

    def test_reports_false_when_pid_alive_but_did_not_take_lock(self) -> None:
        # Our test process is alive but isn't holding .swap.lock.
        my_start = proc_start_ns(os.getpid())
        assert my_start is not None
        assert is_swap_lock_held_by(os.getpid(), my_start) is False

    def test_reports_false_when_lock_file_missing(self) -> None:
        # No lock file yet; nothing to check against.
        assert is_swap_lock_held_by(os.getpid(), 0) is False
