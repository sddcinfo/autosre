"""Durable state for autosre's workflow registry.

k3s-only: there is no host model-swap state (``desired.json`` / ``current.json``
are gone - the deployed model is the helm/k3s source of truth). What remains is
the workflow registry plus its ``swap_in_progress`` coordination marker:

* ``workflows.json`` - the workflow registry plus the ``swap_in_progress``
                        marker. Mutated under ``workflows.lock`` only.

All writes go through :func:`atomic_durable_write`, which performs
``fsync(temp_fd) → rename → fsync(parent_dir_fd)`` to survive power loss.
The helper is lock-free; callers acquire the lock appropriate to the file
they are writing (see ``autosre/locks.py``).
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

from .paths import data_dir

if TYPE_CHECKING:
    from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------


def workflows_file() -> Path:
    """Path to ``workflows.json``."""
    return data_dir() / "workflows.json"


def swap_log_file() -> Path:
    """Append-only swap-marker event log (workflow registry coordination)."""
    return data_dir() / "swap_log.jsonl"


def swap_lock_file() -> Path:
    """Path to the ``.swap.lock`` flock file (held for registry swap coordination)."""
    return data_dir() / ".swap.lock"


def workflows_lock_file() -> Path:
    """Path to the ``.workflows.lock`` flock file (held for registry writes)."""
    return data_dir() / ".workflows.lock"


# ---------------------------------------------------------------------------
# Durable write helper
# ---------------------------------------------------------------------------


def atomic_durable_write(path: Path, data: str) -> None:
    """Write ``data`` to ``path`` durably and atomically.

    Sequence: write to a sibling temp file → ``fsync(temp_fd)`` →
    ``rename(temp, path)`` → ``fsync(parent_dir_fd)``. The parent-dir fsync is
    what makes the rename itself durable across power loss; without it, the
    file's contents survive but the directory entry can be lost.

    The helper is lock-free. Callers must hold whichever flock guards the
    target path (``.swap.lock`` for ``desired.json``/``current.json``,
    ``.workflows.lock`` for ``workflows.json``).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        try:
            os.write(fd, data.encode("utf-8"))
            os.fsync(fd)
        finally:
            os.close(fd)
        tmp.rename(path)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    dir_fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def append_swap_log(event: dict[str, Any]) -> None:
    """Append a JSON-line event to ``swap_log.jsonl`` (workflow swap markers).

    Appends are O_APPEND-safe so concurrent writers don't truncate each other.
    A single ``write()`` of a line <= PIPE_BUF (4 KiB on Linux) is atomic.
    """
    log_path = swap_log_file()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **event})
    fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(fd, (line + "\n").encode("utf-8"))
    finally:
        os.close(fd)


# ---------------------------------------------------------------------------
# Process identity (used by lease-like markers and the workflow registry)
# ---------------------------------------------------------------------------


def proc_start_ns(pid: int) -> int | None:
    """Return the process start time (``starttime``, field 22) of ``pid``.

    Returns ``None`` if the process is dead or we can't read its stat. The
    value is the kernel's monotonic-since-boot ticks; we never interpret it,
    we just compare for equality so pid recycling is detected.
    """
    from pathlib import Path

    try:
        with Path(f"/proc/{pid}/stat").open("rb") as f:
            stat = f.read()
    except FileNotFoundError, PermissionError:
        return None
    rparen = stat.rfind(b")")
    if rparen < 0:
        return None
    fields = stat[rparen + 2 :].split()
    if len(fields) < 20:
        return None
    try:
        return int(fields[19])
    except ValueError:
        return None


def proc_is_live(pid: int, expected_start_ns: int) -> bool:
    """True iff ``pid`` exists AND its current start time matches.

    The start_ns check is what defeats pid recycling: if the kernel handed
    out the same pid to an unrelated process after a crash, the new process
    has a different start_ns and we treat the old registration as expired.
    """
    actual = proc_start_ns(pid)
    return actual is not None and actual == expected_start_ns


# ---------------------------------------------------------------------------
# WorkflowsState - registry + swap_in_progress marker
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class Workflow:
    """A registered active workflow.

    ``preempt_signal_path`` is set only for preemptible workflows; the swap
    primitive writes a file there to ask the workflow to yield.
    """

    workflow: str
    preemptible: bool
    required_recipe: str
    owner_pid: int
    owner_start_ns: int
    started_at: str
    last_renewed_at: str
    ttl_seconds: int
    scope: str = ""
    preempt_signal_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Workflow:
        return cls(
            workflow=str(data["workflow"]),
            preemptible=bool(data["preemptible"]),
            required_recipe=str(data["required_recipe"]),
            owner_pid=int(data["owner_pid"]),
            owner_start_ns=int(data["owner_start_ns"]),
            started_at=str(data["started_at"]),
            last_renewed_at=str(data["last_renewed_at"]),
            ttl_seconds=int(data["ttl_seconds"]),
            scope=str(data.get("scope", "")),
            preempt_signal_path=(
                str(data["preempt_signal_path"])
                if data.get("preempt_signal_path") is not None
                else None
            ),
        )

    def is_live(self, now_epoch: float | None = None) -> bool:
        """True iff the owning process is still our generation AND TTL not expired.

        Timestamps are written with :func:`time.gmtime` (UTC); we parse them
        with :func:`calendar.timegm` for the inverse - using ``time.mktime``
        here would re-interpret the UTC stamp as local time and shift it by
        the timezone offset (caught by tests in non-UTC environments).
        """
        import calendar

        if now_epoch is None:
            now_epoch = time.time()
        if not proc_is_live(self.owner_pid, self.owner_start_ns):
            return False
        try:
            renewed = calendar.timegm(time.strptime(self.last_renewed_at, "%Y-%m-%dT%H:%M:%SZ"))
        except ValueError, TypeError:
            return False
        return (renewed + self.ttl_seconds) > now_epoch


@dataclass(slots=True)
class SwapInProgress:
    """Marker tying a pending swap to the process that started it.

    ``holder_pid`` + ``holder_start_ns`` are the provenance check that
    defeats wedged markers: if the swap process dies, the kernel releases
    ``.swap.lock`` but this marker can remain. Reconciliation
    (``_reconcile_swap_marker``) verifies the holder is still alive *and*
    still flock-holding ``.swap.lock`` before honoring the marker; if not,
    the marker is treated as orphaned and cleared.
    """

    target_recipe: str
    initiator: str
    started_at: str
    holder_pid: int
    holder_start_ns: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SwapInProgress:
        return cls(
            target_recipe=str(data["target_recipe"]),
            initiator=str(data["initiator"]),
            started_at=str(data["started_at"]),
            holder_pid=int(data["holder_pid"]),
            holder_start_ns=int(data["holder_start_ns"]),
        )


@dataclass(slots=True)
class WorkflowsState:
    """Whole ``workflows.json`` payload: active set + optional swap marker."""

    active: list[Workflow] = field(default_factory=list)
    swap_in_progress: SwapInProgress | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "active": [w.to_dict() for w in self.active],
            "swap_in_progress": (
                self.swap_in_progress.to_dict() if self.swap_in_progress is not None else None
            ),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WorkflowsState:
        active_raw = data.get("active") or []
        active = [Workflow.from_dict(w) for w in active_raw if isinstance(w, dict)]
        sip_raw = data.get("swap_in_progress")
        sip = SwapInProgress.from_dict(sip_raw) if isinstance(sip_raw, dict) else None
        return cls(active=active, swap_in_progress=sip)

    def find(self, workflow: str, owner_pid: int) -> Workflow | None:
        for w in self.active:
            if w.workflow == workflow and w.owner_pid == owner_pid:
                return w
        return None


def load_workflows_state() -> WorkflowsState:
    """Read ``workflows.json``. Returns an empty state if absent."""
    path = workflows_file()
    if not path.exists():
        return WorkflowsState()
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError, OSError:
        return WorkflowsState()
    if not isinstance(data, dict):
        return WorkflowsState()
    return WorkflowsState.from_dict(data)


def save_workflows_state(state: WorkflowsState) -> None:
    """Write ``workflows.json`` durably. **Caller must hold ``workflows.lock``.**"""
    atomic_durable_write(workflows_file(), json.dumps(state.to_dict()))
