"""Shared workflow-helper module for meeting-scribe and ppt-craft.

Plan §1.3 / §4. This is the single source of truth for caller-side
workflow registration + renewal + preempt-yield checks. Both
meeting-scribe (recording sessions) and ppt-craft (deck generation
phases) import this module and use the same primitives.

Public API:

* :func:`register_workflow` - context manager. On enter: optionally
  swap to the required recipe, register in ``workflows.json``, start a
  background renewal thread. On exit (try/finally): release the
  registration and stop the renewal thread.
* :class:`WorkflowHandle` - yielded by ``register_workflow``. Exposes
  :meth:`WorkflowHandle.preempt_signal_set` so a long-running caller
  (e.g. ppt-craft phase 3 between critic batches) can yield gracefully
  when meeting-scribe asks to swap.

Locking is handled inside the registry primitives we delegate to
(``autosre.workflows.register`` etc.); callers see a plain Python API.

Pid/start-ns identity is captured from ``os.getpid()`` + the live
``/proc/<pid>/stat`` reading at register time - never from a helper
subprocess (the codex P0 regression). The renewal thread is a daemon
thread that exits on context-manager exit OR when the workflow process
itself dies.
"""

from __future__ import annotations

import contextlib
import logging
import os
import sys
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .workflows import (
    RegisterRequest,
    Workflow,
    clear_preempt_signal,
    preempt_signal_set,
    register,
    release,
    renew,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

_log = logging.getLogger(__name__)


@dataclass(slots=True)
class WorkflowHandle:
    """Returned by :func:`register_workflow`. Owns the renewal thread.

    The context-manager exit path stops the renewal thread and releases
    the registry entry, so callers normally don't interact with these
    fields. The one method worth using inline is
    :meth:`preempt_signal_set` - a preemptible caller polls it at safe
    checkpoints (between critic batches, between repair iterations) and
    aborts gracefully when it returns True.
    """

    workflow_name: str
    owner_pid: int
    preempt_signal_path: str | None
    _stop_event: threading.Event
    _renew_thread: threading.Thread | None
    _release_called: bool = False

    def preempt_signal_set(self) -> bool:
        """Whether a preempt-request file was planted at our signal path.

        Returns ``False`` for non-preemptible workflows (no signal path).
        """
        if self.preempt_signal_path is None:
            return False
        return preempt_signal_set(self.preempt_signal_path)

    def clear_preempt_signal(self) -> None:
        """Clear our preempt-signal file (called by the yielding caller)."""
        if self.preempt_signal_path is not None:
            clear_preempt_signal(self.preempt_signal_path)


def _renew_loop(
    workflow_name: str,
    owner_pid: int,
    ttl_seconds: int,
    stop_event: threading.Event,
) -> None:
    """Background loop that calls :func:`renew` every ``ttl_seconds / 3``.

    Exits when ``stop_event`` is set OR if renew raises (which would
    indicate the entry was already released elsewhere - we log and stop
    rather than retrying forever).
    """
    interval = max(ttl_seconds / 3, 5.0)
    while not stop_event.is_set():
        if stop_event.wait(timeout=interval):
            return
        try:
            renew(workflow_name, owner_pid, ttl_seconds=ttl_seconds)
        except Exception as exc:
            _log.warning(
                "workflow_helper renewal stopped for %s (pid=%d): %s",
                workflow_name,
                owner_pid,
                exc,
            )
            return


def _deployed_model_matches(required_recipe: str) -> bool:
    """True iff the k3s vLLM pod currently serves ``required_recipe``.

    k3s-only: the running model is the helm/k3s source of truth and cannot be
    hot-swapped. We compare the recipe's full model id (and the bare key) to
    what ``/v1/models`` advertises. Unreachable vLLM reads as "not matching".
    """
    import httpx

    from .backends.vllm import VllmBackend
    from .config import get_vllm_url

    required_id = VllmBackend.models.get(required_recipe, required_recipe)
    try:
        with httpx.Client(timeout=3) as client:
            r = client.get(f"{get_vllm_url()}/v1/models")
            if r.status_code == 200:
                served = {str(m.get("id")) for m in (r.json().get("data") or [])}
                return required_id in served or required_recipe in served
    except Exception:
        return False
    return False


def _ensure_recipe_loaded(required_recipe: str, *, banner: bool = True) -> None:
    """Verify the deployed k3s vLLM serves the recipe this workflow needs.

    k3s-only: the running model is the helm/k3s source of truth and cannot be
    hot-swapped from a workflow. A match is a no-op; a mismatch is a hard
    failure - the operator must edit ``helm/autosre/values.yaml`` and run
    ``autosre k3s up`` to change the served model. The caller (a meeting-scribe
    session-start or ppt-craft phase entry) treats the failure as fatal.
    """
    if _deployed_model_matches(required_recipe):
        return
    if banner:
        sys.stderr.write(
            f"  workflow needs recipe {required_recipe} but the k3s vLLM serves a different model\n"
        )
    msg = (
        f"deployed k3s vLLM does not serve recipe {required_recipe}; edit "
        f"helm/autosre/values.yaml and run `autosre k3s up` to change the model"
    )
    raise RuntimeError(msg)


@contextlib.contextmanager
def register_workflow(
    *,
    workflow: str,
    required_recipe: str,
    preemptible: bool,
    scope: str = "",
    ttl_seconds: int = 1800,
    preempt_signal_path: str | None = None,
    auto_swap: bool = True,
    banner: bool = True,
) -> Iterator[WorkflowHandle]:
    """Register a workflow and start background renewal.

    :param workflow:             Workflow name (e.g. ``meeting-scribe``).
    :param required_recipe:      Recipe key this workflow depends on
                                 (e.g. ``qwen3.6-nvfp4``).
    :param preemptible:          ``True`` for batch workflows that yield
                                 to real-time ones; ``False`` for the
                                 reverse.
    :param scope:                Free-form identifier (e.g.
                                 ``session-<uuid>``, ``deck-<uuid>``).
    :param ttl_seconds:          Registration TTL. The renewal thread
                                 refreshes every ``ttl_seconds / 3``.
    :param preempt_signal_path:  Path the preempt-signal file lives at
                                 (required for preemptible workflows;
                                 ignored otherwise).
    :param auto_swap:            k3s-only: the model cannot be hot-swapped, so
                                 this only controls the banner. Either way the
                                 deployed k3s vLLM must already serve
                                 ``required_recipe`` or registration errors out.
    :param banner:               Whether to print a banner when the deployed
                                 model does not match.

    Yields a :class:`WorkflowHandle`. On normal context exit the renewal
    thread is stopped and the registration is released. Exceptions
    propagate; the release still happens via the ``finally`` block.
    """
    if preemptible and preempt_signal_path is None:
        msg = "preemptible workflows must declare preempt_signal_path"
        raise ValueError(msg)

    if not _deployed_model_matches(required_recipe):
        if auto_swap:
            _ensure_recipe_loaded(required_recipe, banner=banner)
        else:
            msg = (
                f"workflow {workflow} requires recipe {required_recipe} but the "
                f"deployed k3s vLLM serves a different model; edit "
                f"helm/autosre/values.yaml and run `autosre k3s up` first"
            )
            raise RuntimeError(msg)

    pid = os.getpid()
    w: Workflow = register(
        RegisterRequest(
            workflow=workflow,
            owner_pid=pid,
            required_recipe=required_recipe,
            preemptible=preemptible,
            scope=scope,
            ttl_seconds=ttl_seconds,
            preempt_signal_path=preempt_signal_path,
        )
    )

    stop_event = threading.Event()
    renew_thread = threading.Thread(
        target=_renew_loop,
        args=(workflow, pid, ttl_seconds, stop_event),
        daemon=True,
        name=f"autosre-renew-{workflow}-{pid}",
    )
    renew_thread.start()

    handle = WorkflowHandle(
        workflow_name=workflow,
        owner_pid=pid,
        preempt_signal_path=w.preempt_signal_path,
        _stop_event=stop_event,
        _renew_thread=renew_thread,
    )
    try:
        yield handle
    finally:
        stop_event.set()
        # The daemon thread will exit on its next interval check; don't
        # block the caller for up to ttl/3 seconds waiting for it.
        with contextlib.suppress(Exception):
            release(workflow, pid)
        handle.clear_preempt_signal()
        handle._release_called = True  # noqa: SLF001 - same-module handle internal - release-state mutation is intentional


__all__ = ["WorkflowHandle", "register_workflow"]
