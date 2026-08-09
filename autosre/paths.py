"""XDG-compliant path helpers for autosre state, config, cache, and logs.

All state-producing subsystems in autosre route their paths through this
module so that test fixtures can redirect everything with a single
`XDG_DATA_HOME` / `XDG_CONFIG_HOME` / `XDG_STATE_HOME` / `XDG_CACHE_HOME`
override.

All XDG resolution lives here; ``autosre/state.py`` builds the per-file
helpers (``current_file``, ``desired_file``, ``workflows_file``) on top of
:func:`data_dir`. ``backends/base.py``'s ``load_active_state`` /
``save_active_state`` / ``clear_active_state`` shims delegate to the same
state module.
"""

from __future__ import annotations

import contextlib
import os
from pathlib import Path

_MACHINE_STATE_DEFAULT = Path("/data/autosre/state")


def machine_state_dir() -> Path:
    """Machine-scoped state directory, one per box, shared by every user.

    XDG state is per-user, which split-brained the dedicated-mode GPU latch:
    the boot reconcile (delladmin) read a different latch file than the
    interactive operator who entered the mode, concluded the box was shared,
    and skipped the whole restore (2026-07-09). State that coordinates the
    box itself, not a user, belongs here. ``AUTOSRE_MACHINE_STATE_DIR``
    overrides for tests and CI runners, where /data does not exist.

    Creation is best effort only: /data may be root-owned on some boxes, and
    writers that need cross-user permissions escalate themselves (see
    ``dedicated.write_latch``).
    """
    raw = os.environ.get("AUTOSRE_MACHINE_STATE_DIR")
    directory = Path(raw) if raw else _MACHINE_STATE_DEFAULT
    with contextlib.suppress(OSError):
        directory.mkdir(parents=True, exist_ok=True)
    return directory


def _xdg(env_var: str, default_relative: str) -> Path:
    """Return ``$env_var`` if set, otherwise ``$HOME/default_relative``."""
    raw = os.environ.get(env_var)
    if raw:
        return Path(raw)
    return Path.home() / default_relative


def data_dir() -> Path:
    """XDG data directory for autosre (``$XDG_DATA_HOME/autosre``)."""
    directory = _xdg("XDG_DATA_HOME", ".local/share") / "autosre"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def config_dir() -> Path:
    """XDG config directory for autosre (``$XDG_CONFIG_HOME/autosre``)."""
    directory = _xdg("XDG_CONFIG_HOME", ".config") / "autosre"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def state_dir() -> Path:
    """XDG state directory for autosre (``$XDG_STATE_HOME/autosre``)."""
    directory = _xdg("XDG_STATE_HOME", ".local/state") / "autosre"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def cache_dir() -> Path:
    """XDG cache directory for autosre (``$XDG_CACHE_HOME/autosre``)."""
    directory = _xdg("XDG_CACHE_HOME", ".cache") / "autosre"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


# ---------------------------------------------------------------------------
# Subsystem-specific subdirs. Every caller uses these helpers instead of
# hand-rolling paths so the XDG overrides work transparently.
# ---------------------------------------------------------------------------


def capabilities_index_file() -> Path:
    """On-disk cache for the MCP capabilities catalog."""
    return data_dir() / "capabilities-index.json"
