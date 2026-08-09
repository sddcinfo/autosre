"""Tests for ``autosre/state.py`` - durable writes + state schemas.

Covers the Layer 1.1 surface from plans/nifty-munching-sedgewick.md:

* :func:`atomic_durable_write` - fsync-discipline + atomic rename
* :class:`DesiredState`, :class:`CurrentState`, :class:`WorkflowsState`
  round-trips
* :class:`SwapInProgress` schema (pid + start_ns identity)
* :func:`load_current_state` one-shot migration from legacy ``active.json``
* :func:`proc_is_live` pid + start_ns liveness probe (the building block
  the orphan-marker reconciler will use in Layer 1.3)

Lock-based and reconciliation tests land in Layer 1.2 / 1.3.
"""

from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING
from unittest import mock

import pytest

if TYPE_CHECKING:
    from pathlib import Path

from autosre.state import (
    SwapInProgress,
    Workflow,
    WorkflowsState,
    append_swap_log,
    atomic_durable_write,
    load_workflows_state,
    proc_is_live,
    proc_start_ns,
    save_workflows_state,
    swap_log_file,
    workflows_file,
)


@pytest.fixture(autouse=True)
def _isolate_xdg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every test gets a fresh XDG_DATA_HOME so state files don't leak across tests."""
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))


# ---------------------------------------------------------------------------
# atomic_durable_write
# ---------------------------------------------------------------------------


class TestAtomicDurableWrite:
    """Durability contract: fsync(temp) + rename + fsync(parent dir)."""

    def test_writes_content(self, tmp_path: Path) -> None:
        target = tmp_path / "x.json"
        atomic_durable_write(target, '{"a": 1}')
        assert target.read_text() == '{"a": 1}'

    def test_overwrites_existing(self, tmp_path: Path) -> None:
        target = tmp_path / "x.json"
        target.write_text("old")
        atomic_durable_write(target, "new")
        assert target.read_text() == "new"

    def test_creates_parent_directory(self, tmp_path: Path) -> None:
        target = tmp_path / "nested" / "deep" / "x.json"
        atomic_durable_write(target, "hi")
        assert target.read_text() == "hi"

    def test_calls_fsync_on_file_and_parent_dir(self, tmp_path: Path) -> None:
        """fsync must be called once on the temp file fd AND once on the parent dir fd.

        The parent-dir fsync is the contract codex flagged in P1 - without it
        the rename can be lost after power failure even though the file's
        bytes survived. This is the regression test.
        """
        target = tmp_path / "x.json"
        fsync_calls: list[int] = []
        real_fsync = os.fsync

        def tracking_fsync(fd: int) -> None:
            fsync_calls.append(fd)
            real_fsync(fd)

        with mock.patch.object(os, "fsync", side_effect=tracking_fsync):
            atomic_durable_write(target, "data")

        assert len(fsync_calls) == 2, "expected fsync on temp fd AND parent dir fd"

    def test_uses_atomic_rename_not_write_in_place(self, tmp_path: Path) -> None:
        """Write goes through a temp file and renames into place.

        Verify by patching os.rename to throw - the target must remain
        untouched in that case (rather than being half-written).
        """
        target = tmp_path / "x.json"
        target.write_text("original")
        with (
            mock.patch("pathlib.Path.rename", side_effect=RuntimeError("boom")),
            pytest.raises(RuntimeError),
        ):
            atomic_durable_write(target, "replacement")
        assert target.read_text() == "original"

    def test_temp_file_cleaned_up_on_failure(self, tmp_path: Path) -> None:
        """If anything fails, the temp file must not be left lying around."""
        target = tmp_path / "x.json"
        with (
            mock.patch("pathlib.Path.rename", side_effect=RuntimeError("boom")),
            pytest.raises(RuntimeError),
        ):
            atomic_durable_write(target, "data")
        # No .tmp.<pid> sibling left behind
        siblings = list(tmp_path.iterdir())
        assert all(".tmp." not in s.name for s in siblings)


# ---------------------------------------------------------------------------
# WorkflowsState
# ---------------------------------------------------------------------------


class TestWorkflowsState:
    def test_empty_state_when_file_missing(self) -> None:
        state = load_workflows_state()
        assert state.active == []
        assert state.swap_in_progress is None

    def test_round_trip_with_workflows_and_marker(self) -> None:
        state = WorkflowsState(
            active=[
                Workflow(
                    workflow="meeting-scribe",
                    preemptible=False,
                    required_recipe="qwen3.6-fp8",
                    owner_pid=12345,
                    owner_start_ns=4823109237,
                    started_at="2026-05-19T12:00:00Z",
                    last_renewed_at="2026-05-19T12:05:00Z",
                    ttl_seconds=1800,
                    scope="session-abc",
                )
            ],
            swap_in_progress=SwapInProgress(
                target_recipe="qwen3-vl-32b-fp8",
                initiator="ppt-craft",
                started_at="2026-05-19T12:10:00Z",
                holder_pid=67890,
                holder_start_ns=4823200001,
            ),
        )
        save_workflows_state(state)
        loaded = load_workflows_state()
        assert len(loaded.active) == 1
        assert loaded.active[0].workflow == "meeting-scribe"
        assert loaded.active[0].owner_start_ns == 4823109237
        assert loaded.swap_in_progress is not None
        assert loaded.swap_in_progress.target_recipe == "qwen3-vl-32b-fp8"
        assert loaded.swap_in_progress.holder_pid == 67890

    def test_find_locates_workflow_by_workflow_and_pid(self) -> None:
        w = Workflow(
            workflow="meeting-scribe",
            preemptible=False,
            required_recipe="qwen3.6-fp8",
            owner_pid=12345,
            owner_start_ns=1,
            started_at="t",
            last_renewed_at="t",
            ttl_seconds=10,
        )
        state = WorkflowsState(active=[w])
        assert state.find("meeting-scribe", 12345) is w
        assert state.find("meeting-scribe", 99999) is None
        assert state.find("other-workflow", 12345) is None


# ---------------------------------------------------------------------------
# proc_start_ns / proc_is_live
# ---------------------------------------------------------------------------


class TestProcLiveness:
    def test_proc_start_ns_returns_value_for_self(self) -> None:
        my_start_ns = proc_start_ns(os.getpid())
        assert my_start_ns is not None
        assert my_start_ns > 0

    def test_proc_start_ns_returns_none_for_unlikely_pid(self) -> None:
        # PID 2^22 is well above the default kernel max (~32768/4M).
        assert proc_start_ns(4_194_303) is None

    def test_proc_is_live_with_correct_start_ns(self) -> None:
        my_start = proc_start_ns(os.getpid())
        assert my_start is not None
        assert proc_is_live(os.getpid(), my_start) is True

    def test_proc_is_live_with_mismatched_start_ns_returns_false(self) -> None:
        """The pid is alive but its start_ns doesn't match - pid was recycled.

        This is the regression that orphan-marker reconciliation will rely
        on in Layer 1.3.
        """
        assert proc_is_live(os.getpid(), 999_999_999_999) is False

    def test_proc_is_live_returns_false_for_dead_pid(self) -> None:
        assert proc_is_live(4_194_303, 1) is False


# ---------------------------------------------------------------------------
# append_swap_log
# ---------------------------------------------------------------------------


class TestSwapLog:
    def test_appends_jsonl_event(self) -> None:
        append_swap_log({"outcome": "ok", "from": "a", "to": "b"})
        contents = swap_log_file().read_text().strip().splitlines()
        assert len(contents) == 1
        parsed = json.loads(contents[0])
        assert parsed["outcome"] == "ok"
        assert parsed["from"] == "a"
        assert parsed["to"] == "b"
        assert "ts" in parsed

    def test_multiple_appends_accumulate(self) -> None:
        append_swap_log({"outcome": "ok"})
        append_swap_log({"outcome": "rolled_back"})
        contents = swap_log_file().read_text().strip().splitlines()
        assert len(contents) == 2


# ---------------------------------------------------------------------------
# Path helpers all resolve under XDG_DATA_HOME
# ---------------------------------------------------------------------------


class TestPaths:
    def test_all_paths_under_xdg_data_home(self, tmp_path: Path) -> None:
        for path in (
            workflows_file(),
            swap_log_file(),
        ):
            assert path.is_relative_to(tmp_path)
