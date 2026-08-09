"""Workflow registry with orphan-marker reconciliation.

Plan §1.3. Provides the primitives:

* :func:`register` - add a workflow to ``workflows.json``.
* :func:`renew` - bump ``last_renewed_at`` + extend TTL.
* :func:`release` - remove a workflow.
* :func:`list_workflows` - return active workflows (filtering dead).
* :func:`request_preempt` - write the preempt-signal file a preemptible
                             workflow polls to know it should yield.
* :func:`reconcile_swap_marker` - public entry point that clears any
                             orphaned ``swap_in_progress`` marker. Called
                             before every gate check so a crashed swap
                             can't wedge the registry.

All mutators take ``.workflows.lock`` (short-held). They do **NOT** take
``.swap.lock``, so a long-running swap that is waiting for preemptible
workflows to yield does not deadlock those workflows' release calls
(plan P1, swap-lock-deadlocks-preemption).

The ``swap_in_progress`` marker carries the swap process's identity
(``holder_pid`` + ``holder_start_ns``) so we can detect when the marker
belongs to a process that has died: a marker is "live" iff the holder is
still alive AND still flock-holds ``.swap.lock`` (see
:func:`autosre.locks.is_swap_lock_held_by`). Dead markers are cleared on
first encounter and emit ``orphan_marker_cleared`` to ``swap_log.jsonl``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from .locks import is_swap_lock_held_by, workflows_lock
from .state import (
    SwapInProgress,
    Workflow,
    WorkflowsState,
    append_swap_log,
    load_workflows_state,
    proc_is_live,
    proc_start_ns,
    save_workflows_state,
)


class WorkflowError(Exception):
    """Base for registry-related errors. Subclasses carry an exit-code hint."""

    exit_code: int = 1


class EInval(WorkflowError):
    """Bad input - e.g. missing ``--owner-pid``. Exit 64."""

    exit_code = 64


class EAgain(WorkflowError):
    """Transient refusal - a swap is in progress to a different recipe. Exit 75."""

    exit_code = 75


class ENotFound(WorkflowError):
    """No matching workflow entry for renew/release. Exit 66."""

    exit_code = 66


# ---------------------------------------------------------------------------
# Time helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ---------------------------------------------------------------------------
# Orphan-marker reconciliation
# ---------------------------------------------------------------------------


def _reconcile_swap_marker_locked(state: WorkflowsState) -> bool:
    """Clear orphaned ``swap_in_progress`` markers. **Caller holds workflows.lock.**

    Returns ``True`` if the marker was orphaned and cleared (state is
    mutated in place; caller is responsible for persisting). Returns
    ``False`` if there was no marker, or if the marker is live.
    """
    sip = state.swap_in_progress
    if sip is None:
        return False
    if is_swap_lock_held_by(sip.holder_pid, sip.holder_start_ns):
        return False
    # Orphaned: the swap process is gone (or its pid was recycled, or it
    # released the lock without clearing the marker). Treat as if absent.
    append_swap_log(
        {
            "outcome": "orphan_marker_cleared",
            "target_recipe": sip.target_recipe,
            "initiator": sip.initiator,
            "holder_pid": sip.holder_pid,
            "started_at": sip.started_at,
        }
    )
    state.swap_in_progress = None
    return True


def reconcile_swap_marker() -> bool:
    """Public entry: open ``workflows.lock``, reconcile, save if changed.

    Returns ``True`` if a marker was cleared. Safe to call from anywhere
    that reads the marker; idempotent if the marker is already absent or
    already live.
    """
    with workflows_lock():
        state = load_workflows_state()
        if _reconcile_swap_marker_locked(state):
            save_workflows_state(state)
            return True
    return False


def _expire_dead_workflows_locked(state: WorkflowsState) -> bool:
    """Drop registry entries whose owner is dead. **Caller holds workflows.lock.**

    Returns ``True`` if any entries were removed. State mutated in place.

    A dead owner can never clear its own preempt signal (the graceful
    ``workflow_helper`` finally-block is skipped on SIGKILL), and a stale
    file at a reused path would make the next registration yield for
    nothing - so the sweep unlinks the signal file along with the entry.
    """
    import contextlib
    from pathlib import Path

    live = []
    removed = False
    now = time.time()
    for w in state.active:
        if w.is_live(now_epoch=now):
            live.append(w)
        else:
            removed = True
            if w.preempt_signal_path:
                with contextlib.suppress(OSError):
                    Path(w.preempt_signal_path).unlink(missing_ok=True)
            append_swap_log(
                {
                    "outcome": "workflow_expired",
                    "workflow": w.workflow,
                    "owner_pid": w.owner_pid,
                    "required_recipe": w.required_recipe,
                    "scope": w.scope,
                }
            )
    state.active = live
    return removed


# ---------------------------------------------------------------------------
# register
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class RegisterRequest:
    """Inputs to :func:`register`. Validation is centralized in :meth:`validate`."""

    workflow: str
    owner_pid: int
    required_recipe: str
    preemptible: bool
    scope: str = ""
    ttl_seconds: int = 1800
    preempt_signal_path: str | None = None
    # Optional override; defaults to /proc/<owner_pid>/stat start time.
    owner_start_ns: int | None = None

    def validate(self) -> None:
        if not self.workflow:
            raise EInval("--workflow is required")
        if self.owner_pid <= 0:
            raise EInval("--owner-pid is required and must be > 0")
        if not self.required_recipe:
            raise EInval("--required-recipe is required")
        if self.ttl_seconds <= 0:
            raise EInval("--ttl must be > 0")


def register(req: RegisterRequest) -> Workflow:
    """Add ``req`` to the workflow registry.

    Behavior:

    * If a swap is in progress to a *different* recipe and its marker is
      live (after orphan reconciliation), raise :class:`EAgain`.
    * If a swap is in progress to the *same* recipe, register is allowed
      (the new workflow helps the swap, not blocks it).
    * Dead pre-existing entries are swept on every register call so the
      registry doesn't accumulate stale rows over time.
    """
    req.validate()
    start_ns = req.owner_start_ns
    if start_ns is None:
        start_ns_val = proc_start_ns(req.owner_pid)
        if start_ns_val is None:
            raise EInval(f"owner pid {req.owner_pid} is not alive")
        start_ns = start_ns_val

    now_iso = _now_iso()
    workflow = Workflow(
        workflow=req.workflow,
        preemptible=req.preemptible,
        required_recipe=req.required_recipe,
        owner_pid=req.owner_pid,
        owner_start_ns=start_ns,
        started_at=now_iso,
        last_renewed_at=now_iso,
        ttl_seconds=req.ttl_seconds,
        scope=req.scope,
        preempt_signal_path=req.preempt_signal_path,
    )

    with workflows_lock():
        state = load_workflows_state()
        marker_cleared = _reconcile_swap_marker_locked(state)
        dead_cleared = _expire_dead_workflows_locked(state)

        sip = state.swap_in_progress
        if sip is not None and sip.target_recipe != req.required_recipe:
            # Live swap to a different recipe - refuse.
            raise EAgain(
                f"swap in progress to {sip.target_recipe}; workflow requires {req.required_recipe}"
            )

        state.active.append(workflow)
        # Always persist - we appended a new entry. The reconcile / sweep
        # outcomes (``marker_cleared`` / ``dead_cleared``) are passed
        # through as flags only for callers that might want to observe
        # them; the save itself is unconditional.
        _ = marker_cleared, dead_cleared
        save_workflows_state(state)

    return workflow


# ---------------------------------------------------------------------------
# renew / release / list
# ---------------------------------------------------------------------------


def renew(workflow: str, owner_pid: int, ttl_seconds: int | None = None) -> Workflow:
    """Bump ``last_renewed_at`` for an existing entry."""
    if owner_pid <= 0:
        raise EInval("--owner-pid is required and must be > 0")
    with workflows_lock():
        state = load_workflows_state()
        target = state.find(workflow, owner_pid)
        if target is None:
            raise ENotFound(f"no active workflow with workflow={workflow} owner_pid={owner_pid}")
        target.last_renewed_at = _now_iso()
        if ttl_seconds is not None:
            if ttl_seconds <= 0:
                raise EInval("--ttl must be > 0")
            target.ttl_seconds = ttl_seconds
        save_workflows_state(state)
    return target


def release(workflow: str, owner_pid: int) -> bool:
    """Remove an entry. Returns ``True`` if something was removed."""
    if owner_pid <= 0:
        raise EInval("--owner-pid is required and must be > 0")
    with workflows_lock():
        state = load_workflows_state()
        before = len(state.active)
        state.active = [
            w for w in state.active if not (w.workflow == workflow and w.owner_pid == owner_pid)
        ]
        removed = len(state.active) < before
        if removed:
            save_workflows_state(state)
        return removed


def list_workflows() -> list[Workflow]:
    """Return the live workflow set after orphan / dead reconciliation."""
    with workflows_lock():
        state = load_workflows_state()
        _reconcile_swap_marker_locked(state)
        if _expire_dead_workflows_locked(state):
            save_workflows_state(state)
        return list(state.active)


# ---------------------------------------------------------------------------
# Preempt signal helpers
# ---------------------------------------------------------------------------


def request_preempt(workflow: str, owner_pid: int, *, requested_by: str) -> bool:
    """Write the preempt-signal file for the named workflow entry.

    Returns ``True`` if the file was created. The signal file lives at the
    path the workflow declared when it registered; preemptible workflows
    poll for its existence at their safe checkpoints (plan §5.1) and
    yield gracefully when they see it.
    """
    import json

    if owner_pid <= 0:
        raise EInval("--owner-pid is required and must be > 0")
    with workflows_lock():
        state = load_workflows_state()
        target = state.find(workflow, owner_pid)
        if target is None:
            raise ENotFound(f"no active workflow with workflow={workflow} owner_pid={owner_pid}")
        if not target.preemptible:
            raise EInval(f"workflow {workflow} (pid {owner_pid}) is non-preemptible")
        signal_path = target.preempt_signal_path
        if signal_path is None:
            raise EInval(
                f"workflow {workflow} (pid {owner_pid}) did not declare a preempt_signal_path",
            )

    from pathlib import Path

    p = Path(signal_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        return False
    p.write_text(json.dumps({"requested_by": requested_by, "at": _now_iso()}))
    return True


def preempt_signal_set(signal_path: str) -> bool:
    """Whether the preempt-signal file at ``signal_path`` currently exists."""
    from pathlib import Path

    return Path(signal_path).exists()


def clear_preempt_signal(signal_path: str) -> None:
    """Remove the preempt-signal file (called by the yielding workflow)."""
    from pathlib import Path

    p = Path(signal_path)
    if p.exists():
        with __import__("contextlib").suppress(FileNotFoundError):
            p.unlink()


# ---------------------------------------------------------------------------
# Swap-marker write/clear (used by autosre model swap, Layer 1.5)
# ---------------------------------------------------------------------------


def set_swap_in_progress(
    target_recipe: str,
    initiator: str,
    holder_pid: int,
    holder_start_ns: int,
) -> None:
    """Mark a swap as in progress. **The caller must already hold ``.swap.lock``.**

    The ``holder_pid`` / ``holder_start_ns`` are the identity used by
    :func:`reconcile_swap_marker` to detect orphans.
    """
    with workflows_lock():
        state = load_workflows_state()
        state.swap_in_progress = SwapInProgress(
            target_recipe=target_recipe,
            initiator=initiator,
            started_at=_now_iso(),
            holder_pid=holder_pid,
            holder_start_ns=holder_start_ns,
        )
        save_workflows_state(state)


def clear_swap_in_progress() -> None:
    """Clear the swap marker once the swap completes (or is rolling back)."""
    with workflows_lock():
        state = load_workflows_state()
        if state.swap_in_progress is not None:
            state.swap_in_progress = None
            save_workflows_state(state)


def conflicting_workflows(target_recipe: str) -> tuple[list[Workflow], list[Workflow]]:
    """Partition the registry into (non-preemptible, preemptible) conflicts.

    A "conflict" is any active workflow whose ``required_recipe`` differs
    from ``target_recipe``. Same-recipe workflows are non-conflicting and
    aren't returned.
    """
    workflows = list_workflows()
    non_preempt = [w for w in workflows if w.required_recipe != target_recipe and not w.preemptible]
    preempt = [w for w in workflows if w.required_recipe != target_recipe and w.preemptible]
    return non_preempt, preempt


# Re-export proc liveness primitives so callers don't have to dual-import.
__all__ = [
    "EAgain",
    "EInval",
    "ENotFound",
    "RegisterRequest",
    "Workflow",
    "WorkflowError",
    "clear_preempt_signal",
    "clear_swap_in_progress",
    "conflicting_workflows",
    "list_workflows",
    "preempt_signal_set",
    "proc_is_live",
    "proc_start_ns",
    "reconcile_swap_marker",
    "register",
    "release",
    "renew",
    "request_preempt",
    "set_swap_in_progress",
]
