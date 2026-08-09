"""Tests for ``autosre/workflows.py`` - workflow registry + reconciliation.

Plan §1.3 coverage:

* register / renew / release happy-paths
* ``--owner-pid`` is required (EInval)
* Renew/release on a workflow that doesn't exist (ENotFound)
* Same-recipe registration is allowed while a swap is in progress;
  different-recipe is rejected with EAgain
* Orphan-marker reconciliation: a marker with a dead holder is cleared
  on first encounter (this is the codex P1 regression test)
* PID-recycled marker is also reconciled
* Live marker (real swap_lock-held process) is NOT cleared
* Dead workflows are swept on every register
* Preempt-signal write/check/clear round-trip
* ``request_preempt`` refuses non-preemptible workflows
* ``conflicting_workflows`` partitions correctly
"""

from __future__ import annotations

import multiprocessing
import os
import time
from typing import TYPE_CHECKING

import pytest

from autosre.state import (
    SwapInProgress,
    WorkflowsState,
    load_workflows_state,
    proc_start_ns,
    save_workflows_state,
)
from autosre.workflows import (
    EAgain,
    EInval,
    ENotFound,
    RegisterRequest,
    clear_preempt_signal,
    clear_swap_in_progress,
    conflicting_workflows,
    list_workflows,
    preempt_signal_set,
    reconcile_swap_marker,
    register,
    release,
    renew,
    request_preempt,
    set_swap_in_progress,
)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


@pytest.fixture(autouse=True)
def _isolate_xdg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))


def _my_pid_and_start() -> tuple[int, int]:
    pid = os.getpid()
    start = proc_start_ns(pid)
    assert start is not None
    return pid, start


# ---------------------------------------------------------------------------
# register / renew / release
# ---------------------------------------------------------------------------


class TestRegister:
    def test_register_appends_to_active(self) -> None:
        pid, _ = _my_pid_and_start()
        w = register(
            RegisterRequest(
                workflow="meeting-scribe",
                owner_pid=pid,
                required_recipe="qwen3.6-fp8",
                preemptible=False,
            )
        )
        assert w.workflow == "meeting-scribe"
        assert w.owner_pid == pid
        assert w.preemptible is False
        assert list_workflows()[0].workflow == "meeting-scribe"

    def test_register_requires_owner_pid(self) -> None:
        with pytest.raises(EInval):
            register(
                RegisterRequest(
                    workflow="x",
                    owner_pid=0,
                    required_recipe="qwen3.6-fp8",
                    preemptible=False,
                )
            )

    def test_register_requires_workflow_name(self) -> None:
        pid, _ = _my_pid_and_start()
        with pytest.raises(EInval):
            register(
                RegisterRequest(
                    workflow="",
                    owner_pid=pid,
                    required_recipe="qwen3.6-fp8",
                    preemptible=False,
                )
            )

    def test_register_requires_recipe(self) -> None:
        pid, _ = _my_pid_and_start()
        with pytest.raises(EInval):
            register(
                RegisterRequest(
                    workflow="x",
                    owner_pid=pid,
                    required_recipe="",
                    preemptible=False,
                )
            )

    def test_register_rejects_dead_pid(self) -> None:
        with pytest.raises(EInval, match="not alive"):
            register(
                RegisterRequest(
                    workflow="x",
                    owner_pid=4_194_303,
                    required_recipe="qwen3.6-fp8",
                    preemptible=False,
                )
            )


class TestRenewRelease:
    def test_renew_updates_last_renewed_at(self) -> None:
        pid, _ = _my_pid_and_start()
        register(
            RegisterRequest(
                workflow="meeting-scribe",
                owner_pid=pid,
                required_recipe="qwen3.6-fp8",
                preemptible=False,
            )
        )
        original = list_workflows()[0].last_renewed_at
        time.sleep(1.1)  # ensure the second-resolution timestamp differs
        renewed = renew("meeting-scribe", pid)
        assert renewed.last_renewed_at != original

    def test_renew_can_extend_ttl(self) -> None:
        pid, _ = _my_pid_and_start()
        register(
            RegisterRequest(
                workflow="x",
                owner_pid=pid,
                required_recipe="qwen3.6-fp8",
                preemptible=True,
                ttl_seconds=60,
            )
        )
        renewed = renew("x", pid, ttl_seconds=7200)
        assert renewed.ttl_seconds == 7200

    def test_renew_missing_raises(self) -> None:
        with pytest.raises(ENotFound):
            renew("ghost", os.getpid())

    def test_release_removes_entry(self) -> None:
        pid, _ = _my_pid_and_start()
        register(
            RegisterRequest(
                workflow="x",
                owner_pid=pid,
                required_recipe="qwen3.6-fp8",
                preemptible=False,
            )
        )
        assert release("x", pid) is True
        assert list_workflows() == []

    def test_release_missing_returns_false(self) -> None:
        assert release("ghost", os.getpid()) is False


# ---------------------------------------------------------------------------
# swap_in_progress register gate
# ---------------------------------------------------------------------------


class TestRegisterGate:
    def test_same_recipe_allowed_during_swap(self) -> None:
        pid, start = _my_pid_and_start()
        # Manually plant a "live" marker pointing at our own pid.
        # We don't actually hold .swap.lock, so reconcile would clear it
        # - we patch is_swap_lock_held_by for this test below.
        with mock_swap_lock_held({(pid, start)}):
            set_swap_in_progress("qwen3.6-fp8", "test", pid, start)
            assert load_workflows_state().swap_in_progress is not None
            # Same recipe → allowed
            register(
                RegisterRequest(
                    workflow="ppt-craft",
                    owner_pid=pid,
                    required_recipe="qwen3.6-fp8",
                    preemptible=True,
                )
            )
            assert any(w.workflow == "ppt-craft" for w in list_workflows())

    def test_different_recipe_refused_during_swap(self) -> None:
        pid, start = _my_pid_and_start()
        with mock_swap_lock_held({(pid, start)}):
            set_swap_in_progress("qwen3-vl-32b-fp8", "test", pid, start)
            with pytest.raises(EAgain, match="swap in progress"):
                register(
                    RegisterRequest(
                        workflow="meeting-scribe",
                        owner_pid=pid,
                        required_recipe="qwen3.6-fp8",
                        preemptible=False,
                    )
                )

    def test_orphan_marker_cleared_then_register_succeeds(self) -> None:
        """The codex P1 regression: a dead holder must not wedge the registry."""
        # Plant a marker with a definitely-dead pid.
        state = WorkflowsState(
            active=[],
            swap_in_progress=SwapInProgress(
                target_recipe="qwen3-vl-32b-fp8",
                initiator="test",
                started_at="2026-05-19T00:00:00Z",
                holder_pid=4_194_303,
                holder_start_ns=1,
            ),
        )
        save_workflows_state(state)

        # No mock - reconcile will see the dead pid and clear the marker.
        pid, _ = _my_pid_and_start()
        register(
            RegisterRequest(
                workflow="meeting-scribe",
                owner_pid=pid,
                required_recipe="qwen3.6-fp8",
                preemptible=False,
            )
        )
        assert any(w.workflow == "meeting-scribe" for w in list_workflows())
        assert load_workflows_state().swap_in_progress is None

    def test_pid_recycled_marker_is_orphaned(self) -> None:
        """Holder pid is alive but its start_ns doesn't match - pid recycled."""
        pid, _ = _my_pid_and_start()
        state = WorkflowsState(
            active=[],
            swap_in_progress=SwapInProgress(
                target_recipe="qwen3-vl-32b-fp8",
                initiator="test",
                started_at="2026-05-19T00:00:00Z",
                holder_pid=pid,
                holder_start_ns=999_999_999_999,  # wrong start_ns
            ),
        )
        save_workflows_state(state)
        assert reconcile_swap_marker() is True
        assert load_workflows_state().swap_in_progress is None


# ---------------------------------------------------------------------------
# Live marker (with .swap.lock actually held) is NOT cleared
# ---------------------------------------------------------------------------


def _hold_swap_lock_with_marker_target(
    xdg_data_home: str,
    started_path: str,
    stop_path: str,
) -> None:  # pragma: no cover - child process
    """Child target: take swap_lock + set live marker, signal ready, block."""
    os.environ["XDG_DATA_HOME"] = xdg_data_home
    from pathlib import Path

    from autosre.locks import swap_lock as child_swap_lock
    from autosre.state import proc_start_ns as child_proc_start_ns
    from autosre.workflows import set_swap_in_progress as child_set_marker

    with child_swap_lock():
        my_start = child_proc_start_ns(os.getpid())
        assert my_start is not None
        child_set_marker(
            target_recipe="qwen3-vl-32b-fp8",
            initiator="ppt-craft",
            holder_pid=os.getpid(),
            holder_start_ns=my_start,
        )
        Path(started_path).touch()
        while not Path(stop_path).exists():
            time.sleep(0.05)


class TestLiveMarkerNotCleared:
    def test_live_marker_survives_reconcile(self, tmp_path: Path) -> None:
        started = tmp_path / "started"
        stop = tmp_path / "stop"
        ctx = multiprocessing.get_context("fork")
        proc = ctx.Process(
            target=_hold_swap_lock_with_marker_target,
            args=(str(tmp_path), str(started), str(stop)),
        )
        proc.start()
        try:
            for _ in range(200):
                if started.exists():
                    break
                time.sleep(0.05)
            else:
                pytest.fail("child did not become ready in time")

            # From this parent process: reconcile should NOT clear the marker.
            cleared = reconcile_swap_marker()
            assert cleared is False
            assert load_workflows_state().swap_in_progress is not None
        finally:
            stop.touch()
            proc.join(timeout=5)


# ---------------------------------------------------------------------------
# Dead-workflow sweep
# ---------------------------------------------------------------------------


class TestDeadWorkflowSweep:
    def test_dead_owner_is_swept_on_register(self) -> None:
        # Plant a dead workflow directly.
        state = load_workflows_state()
        from autosre.state import Workflow

        state.active.append(
            Workflow(
                workflow="ghost",
                preemptible=True,
                required_recipe="qwen3.6-fp8",
                owner_pid=4_194_303,
                owner_start_ns=1,
                started_at="2026-05-19T00:00:00Z",
                last_renewed_at="2026-05-19T00:00:00Z",
                ttl_seconds=1800,
            )
        )
        save_workflows_state(state)

        pid, _ = _my_pid_and_start()
        register(
            RegisterRequest(
                workflow="meeting-scribe",
                owner_pid=pid,
                required_recipe="qwen3.6-fp8",
                preemptible=False,
            )
        )
        names = {w.workflow for w in list_workflows()}
        assert "ghost" not in names
        assert "meeting-scribe" in names

    def test_expired_workflow_signal_file_cleared(self, tmp_path: Path) -> None:
        """A dead owner (SIGKILL) can't clear its own preempt signal; the
        expiry sweep must unlink it so a later registration at the same
        path doesn't yield spuriously."""
        from autosre.state import Workflow

        signal_path = tmp_path / "preempt" / "loop.signal"
        signal_path.parent.mkdir(parents=True)
        signal_path.write_text('{"requested_by": "swap", "at": "2026-06-09T00:00:00Z"}')

        state = load_workflows_state()
        state.active.append(
            Workflow(
                workflow="ghost-preemptible",
                preemptible=True,
                required_recipe="qwen3.6-fp8",
                owner_pid=4_194_303,
                owner_start_ns=1,
                started_at="2026-06-09T00:00:00Z",
                last_renewed_at="2026-06-09T00:00:00Z",
                ttl_seconds=1800,
                preempt_signal_path=str(signal_path),
            )
        )
        save_workflows_state(state)
        assert preempt_signal_set(str(signal_path)) is True

        # Any sweep-triggering call (register here) must drop the entry
        # AND its stale signal file.
        pid, _ = _my_pid_and_start()
        register(
            RegisterRequest(
                workflow="meeting-scribe",
                owner_pid=pid,
                required_recipe="qwen3.6-fp8",
                preemptible=False,
            )
        )
        assert "ghost-preemptible" not in {w.workflow for w in list_workflows()}
        assert preempt_signal_set(str(signal_path)) is False

    def test_expired_workflow_without_signal_path_still_swept(self) -> None:
        """The sweep must not blow up on entries that never declared a
        signal path (non-preemptible workflows)."""
        from autosre.state import Workflow

        state = load_workflows_state()
        state.active.append(
            Workflow(
                workflow="ghost-plain",
                preemptible=False,
                required_recipe="qwen3.6-fp8",
                owner_pid=4_194_303,
                owner_start_ns=1,
                started_at="2026-06-09T00:00:00Z",
                last_renewed_at="2026-06-09T00:00:00Z",
                ttl_seconds=1800,
            )
        )
        save_workflows_state(state)
        assert "ghost-plain" not in {w.workflow for w in list_workflows()}


# ---------------------------------------------------------------------------
# request_preempt
# ---------------------------------------------------------------------------


class TestPreemptSignal:
    def test_request_preempt_writes_file(self, tmp_path: Path) -> None:
        pid, _ = _my_pid_and_start()
        signal_path = tmp_path / "preempt" / "deck.signal"
        register(
            RegisterRequest(
                workflow="ppt-craft",
                owner_pid=pid,
                required_recipe="qwen3.6-fp8",
                preemptible=True,
                preempt_signal_path=str(signal_path),
            )
        )
        assert preempt_signal_set(str(signal_path)) is False
        assert request_preempt("ppt-craft", pid, requested_by="meeting-scribe") is True
        assert preempt_signal_set(str(signal_path)) is True
        clear_preempt_signal(str(signal_path))
        assert preempt_signal_set(str(signal_path)) is False

    def test_request_preempt_refused_for_non_preemptible(self) -> None:
        pid, _ = _my_pid_and_start()
        register(
            RegisterRequest(
                workflow="meeting-scribe",
                owner_pid=pid,
                required_recipe="qwen3.6-fp8",
                preemptible=False,
            )
        )
        with pytest.raises(EInval, match="non-preemptible"):
            request_preempt("meeting-scribe", pid, requested_by="ppt-craft")

    def test_request_preempt_missing_workflow(self) -> None:
        with pytest.raises(ENotFound):
            request_preempt("ghost", os.getpid(), requested_by="x")


# ---------------------------------------------------------------------------
# conflicting_workflows
# ---------------------------------------------------------------------------


class TestConflictingWorkflows:
    def test_partitions_by_recipe_and_preemptibility(self, tmp_path: Path) -> None:
        pid, start = _my_pid_and_start()
        # meeting-scribe (non-preempt, qwen3.6)
        register(
            RegisterRequest(
                workflow="meeting-scribe",
                owner_pid=pid,
                required_recipe="qwen3.6-fp8",
                preemptible=False,
            )
        )
        # ppt-craft (preempt, qwen3.6). Register with a LIVE pid + its real
        # start_ns so the dead-owner sweep keeps it and the preempt partition
        # is actually asserted (a fake start_ns made the old assertion vacuous).
        register(
            RegisterRequest(
                workflow="ppt-craft",
                owner_pid=pid,
                required_recipe="qwen3.6-fp8",
                preemptible=True,
                owner_start_ns=start,
            )
        )
        # When target is VL, both conflict (different recipe).
        non_preempt, preempt = conflicting_workflows("qwen3-vl-32b-fp8")
        names_np = {w.workflow for w in non_preempt}
        names_p = {w.workflow for w in preempt}
        assert names_np == {"meeting-scribe"}
        assert names_p == {"ppt-craft"}


# ---------------------------------------------------------------------------
# clear_swap_in_progress
# ---------------------------------------------------------------------------


class TestClearMarker:
    def test_clear_removes_marker(self) -> None:
        pid, start = _my_pid_and_start()
        set_swap_in_progress("qwen3-vl-32b-fp8", "test", pid, start)
        assert load_workflows_state().swap_in_progress is not None
        clear_swap_in_progress()
        assert load_workflows_state().swap_in_progress is None

    def test_clear_when_no_marker_is_noop(self) -> None:
        clear_swap_in_progress()
        clear_swap_in_progress()  # repeated calls are fine


# ---------------------------------------------------------------------------
# Helper: patch is_swap_lock_held_by for tests that plant fake markers
# ---------------------------------------------------------------------------


from contextlib import contextmanager  # noqa: E402, I001 - test-helper import kept near its consumer (intentional grouping)
from unittest import mock  # noqa: E402 - test-helper import kept near its consumer (intentional grouping)


@contextmanager
def mock_swap_lock_held(live_holders: set[tuple[int, int]]) -> Iterator[None]:
    """Patch ``is_swap_lock_held_by`` so the given (pid, start_ns) tuples are live."""

    def fake(pid: int, start_ns: int) -> bool:
        return (pid, start_ns) in live_holders

    with mock.patch("autosre.workflows.is_swap_lock_held_by", side_effect=fake):
        yield
