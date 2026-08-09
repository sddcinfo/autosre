"""K3s coordination for the dropbox subsystem.

Once the dropbox proxy + filebrowser move into k3s, host-side mutating CLI
operations (``autosre dropbox init`` / ``autosre dropbox passwd``) must
quiesce the running pod before touching ``/data/dropbox/config/filebrowser.db``
to avoid concurrent SQLite writers.

The on-disk sentinel ``<data_dir>/.k3s-managed`` (dropped by the deployment's
initContainer) signals that the workload is k3s-managed. Truth is determined
by combining the sentinel with a live ``kubectl get deployment`` check:

- sentinel + live deployment   → k3s-managed; wrap mutations in :func:`scoped_down`
- no sentinel + no deployment  → host-managed; nothing to coordinate
- no sentinel + live deployment → **hard error** (:class:`K3sCoordError`); a
  stale host install or in-flight migration must not race the pod
- sentinel + no deployment     → host-managed; sentinel is stale, caller may
  want to ``rm`` it, but the host CLI is safe to run

This module is intentionally subprocess-driven so the autosre Python deps
stay lean (no kubernetes client). All ``kubectl`` calls go through
``sudo -E kubectl --kubeconfig=/etc/rancher/k3s/k3s.yaml`` because the
k3s kubeconfig is root-owned on this appliance.
"""

from __future__ import annotations

import contextlib
import json
import logging
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import subprocess
    from collections.abc import Iterator

log = logging.getLogger(__name__)

KUBECONFIG_PATH = Path("/etc/rancher/k3s/k3s.yaml")
DEFAULT_NAMESPACE = "autosre"
DEFAULT_DEPLOYMENT = "autosre-dropbox"
SENTINEL_FILENAME = ".k3s-managed"

SCALE_DOWN_TIMEOUT_S = 60.0
SCALE_UP_TIMEOUT_S = 120.0
POLL_INTERVAL_S = 1.0
KUBECTL_TIMEOUT_S = 30.0


class K3sCoordError(RuntimeError):
    """Raised when k3s state is inconsistent with host expectations."""


def _kubectl(*args: str, timeout: float = KUBECTL_TIMEOUT_S) -> subprocess.CompletedProcess[str]:
    """Run ``sudo -E kubectl --kubeconfig=<k3s.yaml> <args...>``.

    The k3s kubeconfig at ``/etc/rancher/k3s/k3s.yaml`` is root-owned, so we
    always go via ``sudo -E``. ``check=False`` because the contextmanager
    inspects ``returncode`` itself.
    """
    from autosre.k3s_cmd import kubectl as _shared_kubectl

    return _shared_kubectl(*args, timeout=timeout)


def _deployment_exists(namespace: str, deployment: str) -> bool:
    result = _kubectl("-n", namespace, "get", "deployment", deployment, "-o", "name")
    return result.returncode == 0 and result.stdout.strip() != ""


def sentinel_path(data_dir: Path) -> Path:
    """Resolve the on-disk sentinel path for a given dropbox data_dir."""
    return Path(data_dir) / SENTINEL_FILENAME


def is_k3s_managed(
    data_dir: Path,
    namespace: str = DEFAULT_NAMESPACE,
    deployment: str = DEFAULT_DEPLOYMENT,
) -> bool:
    """Return True iff BOTH the sentinel exists AND the deployment is live.

    Callers that need to *fail closed* on the mixed state (deployment live
    but sentinel missing) should call :func:`check_consistency` separately.
    """
    if not sentinel_path(data_dir).exists():
        return False
    return _deployment_exists(namespace, deployment)


def check_consistency(
    data_dir: Path,
    namespace: str = DEFAULT_NAMESPACE,
    deployment: str = DEFAULT_DEPLOYMENT,
) -> None:
    """Refuse to proceed when k3s state is inconsistent with the sentinel.

    Specifically, raise :class:`K3sCoordError` when the deployment is live
    but the sentinel is missing - a host CLI mutation in that state would
    race the live pod against ``filebrowser.db``.

    The other inconsistent direction (sentinel present, deployment absent)
    is not an error: the host CLI is safe to run, the sentinel is just
    stale. :func:`scoped_down` handles that case by yielding without scaling.
    """
    sentinel_present = sentinel_path(data_dir).exists()
    deployment_present = _deployment_exists(namespace, deployment)
    if deployment_present and not sentinel_present:
        raise K3sCoordError(
            f"k3s deployment {namespace}/{deployment} is live but the sentinel "
            f"{sentinel_path(data_dir)} is missing. Refusing to mutate "
            "filebrowser.db while a k3s pod owns it. Either `touch` the "
            "sentinel (if this is intentional) or remove the deployment first."
        )


def _current_status_replicas(namespace: str, deployment: str) -> int:
    """Return ``.status.replicas``, treating an empty field as zero.

    Kubernetes omits ``status.replicas`` once a Deployment has fully scaled
    down (a known kubectl ``--for=jsonpath=...=0`` foot-gun), so polling
    with empty-as-zero is the safe approach.
    """
    result = _kubectl(
        "-n",
        namespace,
        "get",
        "deployment",
        deployment,
        "-o",
        "jsonpath={.status.replicas}",
    )
    raw = result.stdout.strip()
    if not raw:
        return 0
    try:
        return int(raw)
    except ValueError:
        return 0


def _deployment_selector(namespace: str, deployment: str) -> str:
    """Return the deployment's pod selector as a ``k=v,k=v`` label query."""
    result = _kubectl(
        "-n",
        namespace,
        "get",
        "deployment",
        deployment,
        "-o",
        "jsonpath={.spec.selector.matchLabels}",
    )
    raw = result.stdout.strip()
    if not raw:
        return ""
    try:
        labels = json.loads(raw)
    except ValueError, TypeError:
        return ""
    return ",".join(f"{k}={v}" for k, v in sorted(labels.items()))


def _pods_present(namespace: str, selector: str) -> bool:
    """True while any pod matching ``selector`` still exists."""
    result = _kubectl("-n", namespace, "get", "pods", "-l", selector, "-o", "name")
    return bool(result.stdout.strip())


def _wait_pods_terminated(namespace: str, deployment: str, timeout: float) -> None:
    """Wait until the deployment's pods are GONE, not merely until
    ``status.replicas`` reads zero.

    Kubernetes drops a pod from ``status.replicas`` the instant it enters
    Terminating, but the process keeps running (and keeps its bbolt EXCLUSIVE
    lock on filebrowser.db) through the termination grace period. Polling pod
    existence is what actually proves the lock is released; status.replicas==0
    is a necessary first gate but not sufficient.
    """
    deadline = time.monotonic() + timeout
    selector = _deployment_selector(namespace, deployment)
    while time.monotonic() < deadline:
        replicas_zero = _current_status_replicas(namespace, deployment) == 0
        # Without a selector we cannot probe pods; fall back to status.replicas
        # (better than hanging), but the selector path is the correct one.
        if replicas_zero and (not selector or not _pods_present(namespace, selector)):
            return
        time.sleep(POLL_INTERVAL_S)
    raise K3sCoordError(
        f"timeout after {timeout}s waiting for {namespace}/{deployment} pods to terminate"
    )


@contextlib.contextmanager
def scoped_down(
    namespace: str = DEFAULT_NAMESPACE,
    deployment: str = DEFAULT_DEPLOYMENT,
) -> Iterator[None]:
    """Quiesce a k3s Deployment for the duration of the wrapped body.

    Sequence:
      1. If the deployment does not exist, log a warning and yield without
         scaling (handles stale-sentinel + post-rollback cleanly).
      2. ``kubectl scale --replicas=0`` and poll ``.status.replicas`` until
         it reads zero (empty-string-as-zero, so this never hangs).
      3. Yield.
      4. Always (``try/finally``) restore ``--replicas=1`` and wait for the
         Deployment's ``Available`` condition.
    """
    if not _deployment_exists(namespace, deployment):
        log.warning(
            "k3s deployment %s/%s not found - running host op without scale-down. "
            "If you have already migrated to k3s, the deployment was removed; "
            "consider clearing the sentinel.",
            namespace,
            deployment,
        )
        yield
        return

    log.info("scaling %s/%s to 0 replicas", namespace, deployment)
    scaled_down = _kubectl("-n", namespace, "scale", f"deployment/{deployment}", "--replicas=0")
    if scaled_down.returncode != 0:
        raise K3sCoordError(f"kubectl scale --replicas=0 failed: {scaled_down.stderr.strip()}")
    _wait_pods_terminated(namespace, deployment, SCALE_DOWN_TIMEOUT_S)

    try:
        yield
    finally:
        log.info("scaling %s/%s back to 1 replica", namespace, deployment)
        restored = _kubectl("-n", namespace, "scale", f"deployment/{deployment}", "--replicas=1")
        if restored.returncode != 0:
            log.error("kubectl scale --replicas=1 failed: %s", restored.stderr.strip())
            # Loudly fail the operation: a silent log line leaves the dropbox
            # pod at 0 replicas behind a success exit. EXCEPT when the body is
            # already raising - re-raising here would mask the original error.
            if sys.exc_info()[0] is None:
                raise K3sCoordError(f"kubectl scale --replicas=1 failed: {restored.stderr.strip()}")
        else:
            wait = _kubectl(
                "-n",
                namespace,
                "wait",
                "--for=condition=Available=True",
                f"deployment/{deployment}",
                f"--timeout={int(SCALE_UP_TIMEOUT_S)}s",
            )
            if wait.returncode != 0:
                log.warning(
                    "deployment %s/%s did not become Available within %ss: %s",
                    namespace,
                    deployment,
                    SCALE_UP_TIMEOUT_S,
                    wait.stderr.strip(),
                )
