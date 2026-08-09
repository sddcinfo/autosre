"""Pytest configuration and fixtures."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

# Redirect the proxy request-log off the shared k3s hostPath BEFORE autosre.metrics
# imports and freezes PROXY_LOG_PATH. is_k3s_mode() is a hardcoded True shim, so
# _resolve_proxy_log_path() returns /data/autosre/proxy-requests.jsonl, which is
# absent and unwritable on a CI runner (the proxy-logger tests hit PermissionError).
# setdefault so the k3s pod's own AUTOSRE_PROXY_LOG_PATH still wins in production.
_proxy_log = Path(tempfile.gettempdir()) / "autosre-test-proxy" / "proxy-requests.jsonl"
_proxy_log.parent.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("AUTOSRE_PROXY_LOG_PATH", str(_proxy_log))


@pytest.fixture(autouse=True)
def _isolate_xdg(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Redirect all XDG dirs to a per-test tmp dir.

    Resolvers in ``autosre.config`` read ``config_dir() / "k3s.yaml"`` to decide
    host vs. k3s mode. Without isolation, a host that happens to be running in
    k3s mode leaks its real ``~/.config/autosre/k3s.yaml`` into the suite and
    flips localhost-expecting tests to ClusterIPs. Point every XDG base at a
    fresh tmp dir so tests are hermetic regardless of host state.
    """
    for var in ("XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "XDG_CACHE_HOME"):
        monkeypatch.setenv(var, str(tmp_path / var.lower()))
    # Same hermeticity for the machine-scoped dir (the dedicated-mode latch):
    # without this, a latch-writing test would touch the real /data/autosre.
    monkeypatch.setenv("AUTOSRE_MACHINE_STATE_DIR", str(tmp_path / "machine-state"))


@pytest.fixture
def mock_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Set up test environment variables."""
    monkeypatch.setenv("XDG_DATA_HOME", "/tmp/autosre-test")
    monkeypatch.setenv("HF_TOKEN", "test-token")
