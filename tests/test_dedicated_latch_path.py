"""Latch placement: machine-scoped, never per-user.

Regression tests for the 2026-07-09 split brain: the boot reconcile ran as
delladmin and read a different XDG latch file than the operator session that
had entered aidp mode, so it skipped the scribe restore entirely. These tests
exercise the real ``_latch_path`` resolution, so unlike test_dedicated.py
they must NOT monkeypatch it away.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from autosre import dedicated
from autosre.paths import machine_state_dir

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def test_latch_is_machine_scoped_across_users(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two users (two XDG state homes) must read the one latch they share."""
    monkeypatch.setenv("AUTOSRE_MACHINE_STATE_DIR", str(tmp_path / "machine"))

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "home-operator"))
    dedicated.write_latch(dedicated.Latch(mode="aidp", phase="done", snapshot={"k": 1}))

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "home-delladmin"))
    latch = dedicated.read_latch()
    assert (latch.mode, latch.phase, latch.snapshot) == ("aidp", "done", {"k": 1})


def test_read_falls_back_to_legacy_xdg_until_first_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A box upgraded mid-mode keeps its mode: the old per-user file still reads."""
    monkeypatch.setenv("AUTOSRE_MACHINE_STATE_DIR", str(tmp_path / "machine"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg-state"))

    legacy = tmp_path / "xdg-state" / "autosre" / "dedicated-mode.json"
    legacy.parent.mkdir(parents=True)
    legacy.write_text(json.dumps({"mode": "dedicated", "phase": "done", "snapshot": {}}))

    assert dedicated.read_latch().mode == "dedicated"

    dedicated.write_latch(dedicated.Latch(mode="shared", phase="done"))
    assert not legacy.exists(), "write must retire the legacy copy"
    assert dedicated.read_latch().mode == "shared"


def test_machine_file_wins_over_stale_legacy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AUTOSRE_MACHINE_STATE_DIR", str(tmp_path / "machine"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg-state"))

    legacy = tmp_path / "xdg-state" / "autosre" / "dedicated-mode.json"
    legacy.parent.mkdir(parents=True)
    legacy.write_text(json.dumps({"mode": "imagegen", "phase": "done", "snapshot": {}}))
    (tmp_path / "machine").mkdir()
    (tmp_path / "machine" / "dedicated-mode.json").write_text(
        json.dumps({"mode": "shared", "phase": "done", "snapshot": {}})
    )

    assert dedicated.read_latch().mode == "shared"


def test_latch_dir_is_world_writable_for_the_other_user(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The dir must end up 0777 so the boot user can rename over the operator's file."""
    monkeypatch.setenv("AUTOSRE_MACHINE_STATE_DIR", str(tmp_path / "machine"))
    dedicated.write_latch(dedicated.Latch())
    assert (machine_state_dir().stat().st_mode & 0o777) == 0o777
