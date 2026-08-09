"""Tests for the k3s browserless client (``autosre/services/browserless.py``).

k3s-only: no docker lifecycle. The client derives the CDP URL from the pinned
ClusterIP, exposes the recordings dir, and prunes stale recordings.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import pytest

from autosre.config import K3S_BROWSER_URL
from autosre.services.browserless import BrowserlessService, _file_mode

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(autouse=True)
def _isolate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.delenv("AUTOSRE_BROWSER_TOKEN", raising=False)
    monkeypatch.delenv("AUTOSRE_BROWSER_RECORDING_DIR", raising=False)


class TestCdpWsUrl:
    def test_derives_ws_from_pinned_clusterip(self) -> None:
        # K3S_BROWSER_URL is http://10.96.0.33:3010 -> ws://10.96.0.33:3010
        netloc = K3S_BROWSER_URL.split("://", 1)[1]
        assert BrowserlessService().cdp_ws_url() == f"ws://{netloc}"

    def test_record_appends_param(self) -> None:
        assert BrowserlessService().cdp_ws_url(record=True).endswith("?record=true")

    def test_token_from_env_is_included(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("AUTOSRE_BROWSER_TOKEN", "secret123")
        url = BrowserlessService().cdp_ws_url()
        assert url.endswith("?token=secret123")
        rec = BrowserlessService().cdp_ws_url(record=True)
        assert "token=secret123" in rec and "record=true" in rec


class TestRecordDir:
    def test_default_under_xdg(self, tmp_path: Path) -> None:
        assert BrowserlessService().record_dir.is_relative_to(tmp_path)

    def test_env_override(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        override = tmp_path / "recs"
        monkeypatch.setenv("AUTOSRE_BROWSER_RECORDING_DIR", str(override))
        assert BrowserlessService().record_dir == override


class TestPruneRecordings:
    def test_deletes_old_files_keeps_fresh(self, tmp_path: Path) -> None:
        import os

        svc = BrowserlessService()
        rec = svc.record_dir
        rec.mkdir(parents=True, exist_ok=True)
        old = rec / "old.webm"
        fresh = rec / "fresh.webm"
        old.write_bytes(b"x")
        fresh.write_bytes(b"y")
        past = time.time() - 100_000
        os.utime(old, (past, past))

        deleted = svc.prune_recordings(max_age_seconds=86400)
        assert deleted == 1
        assert not old.exists()
        assert fresh.exists()

    def test_missing_dir_returns_zero(self) -> None:
        assert BrowserlessService().prune_recordings() == 0


def test_file_mode_helper(tmp_path: Path) -> None:
    p = tmp_path / "f"
    p.write_text("x")
    p.chmod(0o600)
    assert _file_mode(p) == 0o600
