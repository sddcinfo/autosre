"""browserless/chromium client for autosre's Browser Run MCP (k3s-only).

browserless runs as the ``autosre-browser`` k3s Deployment at the pinned
ClusterIP (``config.get_browser_url()``). There is no host container lifecycle:
the MCP server (``autosre/mcp_servers/browser.py``) just connects to the pod
over CDP. Recording is opt-in per ``browser_session_open(record=True)``; the pod
writes finished ``.webm`` files to ``RECORDING_PATH=/recordings``, which the
chart hostPath-mounts to ``record_dir`` so the host MCP can discover them.
"""

from __future__ import annotations

import os
import stat
import time
from typing import TYPE_CHECKING, ClassVar
from urllib.parse import urlsplit

from autosre import paths
from autosre.config import get_browser_url

if TYPE_CHECKING:
    from pathlib import Path


def _env_int(key: str, default: int) -> int:
    raw = os.environ.get(key)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


class BrowserlessService:
    """Thin client for the ``autosre-browser`` k3s pod.

    No docker lifecycle: the pod is managed by helm (``autosre k3s up``). The
    MCP server uses ``cdp_ws_url`` to connect over CDP, ``record_dir`` to find
    finished recordings, and ``prune_recordings`` to GC stale ones.
    """

    DEFAULT_RECORDING_TTL_SECONDS: ClassVar[int] = 86400

    def __init__(self) -> None:
        self._record_dir = paths.data_dir() / "browser-recordings"

    @property
    def record_dir(self) -> Path:
        """Host directory where the pod's recordings hostPath-mount lands.

        Overridable via ``AUTOSRE_BROWSER_RECORDING_DIR`` so the chart and the
        MCP agree on one path.
        """
        override = os.environ.get("AUTOSRE_BROWSER_RECORDING_DIR")
        if override:
            from pathlib import Path as _Path

            return _Path(override)
        return self._record_dir

    def cdp_ws_url(self, *, record: bool = False) -> str:
        """WebSocket URL for ``connect_over_cdp`` against the browser pod.

        Derived from the pinned ClusterIP. An optional token (the pod runs
        token-less on the internal ClusterIP by default) is read from
        ``AUTOSRE_BROWSER_TOKEN`` for deployments that set one via a Secret.
        With ``record=True`` appends ``record=true``; browserless picks the
        filename and the MCP renames it on close.
        """
        parts = urlsplit(get_browser_url())
        scheme = "wss" if parts.scheme == "https" else "ws"
        base = f"{scheme}://{parts.netloc}"
        params: list[str] = []
        token = os.environ.get("AUTOSRE_BROWSER_TOKEN")
        if token:
            params.append(f"token={token}")
        if record:
            params.append("record=true")
        return f"{base}?{'&'.join(params)}" if params else base

    def prune_recordings(self, max_age_seconds: int | None = None) -> int:
        """Delete ``.webm`` recordings older than ``max_age_seconds`` (default 24h)."""
        if max_age_seconds is None:
            max_age_seconds = _env_int(
                "AUTOSRE_BROWSER_RECORDING_TTL", self.DEFAULT_RECORDING_TTL_SECONDS
            )
        record_dir = self.record_dir
        if not record_dir.exists():
            return 0
        cutoff = time.time() - max_age_seconds
        deleted = 0
        for path in record_dir.glob("*.webm"):
            try:
                if path.stat().st_mtime < cutoff:
                    path.unlink()
                    deleted += 1
            except OSError:
                continue
        return deleted


def _file_mode(path: Path) -> int:
    """Test helper: return the unix permission bits of ``path``."""
    return stat.S_IMODE(path.stat().st_mode)
