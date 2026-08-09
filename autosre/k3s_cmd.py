"""Shared host-side k3s command runner.

The k3s kubeconfig (``/etc/rancher/k3s/k3s.yaml``) is root-owned on the
appliance, so every host-side ``kubectl`` call must go through
``sudo -E kubectl --kubeconfig=<path>``. Centralizing it here means watch,
the k3s-enable ClusterIP resolution, and the dropbox coordinator all share
one access path (and one privilege model) instead of each re-deriving it.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

# Root-owned kubeconfig written by k3s on the appliance.
KUBECONFIG_PATH = Path("/etc/rancher/k3s/k3s.yaml")

_DEFAULT_TIMEOUT_S = 30.0


def _cmd(args: tuple[str, ...]) -> list[str]:
    return ["sudo", "-E", "kubectl", f"--kubeconfig={KUBECONFIG_PATH}", *args]


def kubectl(*args: str, timeout: float = _DEFAULT_TIMEOUT_S) -> subprocess.CompletedProcess[str]:
    """Run ``sudo -E kubectl --kubeconfig=<k3s.yaml> <args>`` and capture output.

    ``check=False`` - callers inspect ``returncode`` themselves.
    """
    return subprocess.run(
        _cmd(args),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def kubectl_popen(*args: str) -> subprocess.Popen[str]:
    """Spawn a streaming ``kubectl`` (e.g. ``logs -f``) with stdout as a pipe.

    Line-buffered text mode, ``stderr`` folded into ``stdout`` - a drop-in for
    the ``docker logs --follow`` tailer ``autosre watch`` used pre-k3s.
    """
    return subprocess.Popen(
        _cmd(args),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
