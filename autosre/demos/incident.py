"""Live SRE-incident demo: inject a k3s fault, then let the local model fix it.

Unlike the YAML-phase presentation scenarios in ``runner.py``, this is a
self-contained, hands-on demo. It:

1. Injects a real fault into the live k3s cluster, scoped to a *secondary*
   meeting-scribe backend so core transcription (ASR) and translation are
   never touched. The default fault points the ``meeting-scribe-pyannote``
   (speaker diarization) Deployment at a non-existent image tag and scales it
   up, so the pod fails to start (``ImagePullBackOff``). meeting-scribe
   surfaces this as a "speaker diarization unavailable" warning.
2. Captures the Deployment's prior image + replica count to a state file so
   the fault is always reversible (``autosre demo incident --restore``),
   independent of whether the model finishes.
3. Generates a short, operator-voice kickoff prompt and hands it to
   ``autosre claude`` so the local model investigates with ``kubectl`` and
   remediates.

Everything goes through ``autosre.k3s_cmd.kubectl`` (the shared
``sudo -E kubectl --kubeconfig=<k3s.yaml>`` access path), so the demo runs
with the same privilege model as the rest of autosre's k3s tooling.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

from autosre.k3s_cmd import kubectl
from autosre.paths import state_dir

if TYPE_CHECKING:
    from pathlib import Path

DEFAULT_NAMESPACE = "meeting-scribe"
_STATE_FILENAME = "incident-demo.json"

# A tag that cannot exist in any registry, so the pod lands in ImagePullBackOff
# fast and unambiguously instead of running a real (wrong) image.
_BAD_TAG = "0.0.0-demo-fault-missing"


class IncidentError(RuntimeError):
    """A kubectl step failed or the cluster is not in the expected shape."""


@dataclass(frozen=True)
class Fault:
    """A reversible, demoable fault scoped to one k3s Deployment."""

    fault_id: str
    summary: str  # one-line description of what injection does
    namespace: str
    deployment: str
    kickoff: str  # short, sharp investigation prompt (operator voice)


# Registry of available faults. Default targets diarization (pyannote), a
# secondary backend: it is optional, warning-only, and runs only after a
# meeting finishes, so breaking it never disrupts a live meeting's ASR or
# translation.
FAULTS: dict[str, Fault] = {
    "diarize-broken-image": Fault(
        fault_id="diarize-broken-image",
        summary=(
            "Point the meeting-scribe-pyannote (speaker diarization) Deployment at a "
            "non-existent image tag and scale it to 1, so the pod fails to start."
        ),
        namespace=DEFAULT_NAMESPACE,
        deployment="meeting-scribe-pyannote",
        kickoff=(
            "I just got a warning on meeting-scribe that speaker diarization is "
            "unavailable - the pyannote backend won't start. Can you investigate "
            "and fix it?"
        ),
    ),
}

DEFAULT_FAULT = "diarize-broken-image"


# ── state file ──────────────────────────────────────────────────


def state_file() -> Path:
    """Path to the injected-fault state file (the restore source of truth)."""
    return state_dir() / _STATE_FILENAME


def load_state() -> dict[str, object] | None:
    """Return the recorded fault state, or None when no fault is live."""
    path = state_file()
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
    except OSError, ValueError:
        return None
    return data if isinstance(data, dict) else None


def _save_state(state: dict[str, object]) -> None:
    path = state_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2) + "\n")


def clear_state() -> None:
    """Remove the fault state file (the fault is considered no longer tracked)."""
    state_file().unlink(missing_ok=True)


# ── kubectl helpers ─────────────────────────────────────────────


def _kubectl_ok(*args: str, timeout: float = 30.0) -> str:
    """Run kubectl, raising :class:`IncidentError` on non-zero exit."""
    cp = kubectl(*args, timeout=timeout)
    if cp.returncode != 0:
        detail = (cp.stderr or cp.stdout or "kubectl failed").strip()
        raise IncidentError(detail[:300])
    return cp.stdout.strip()


def _deploy_exists(namespace: str, name: str) -> bool:
    return kubectl("-n", namespace, "get", "deploy", name, "-o", "name").returncode == 0


def _jsonpath(namespace: str, name: str, path: str) -> str:
    return _kubectl_ok("-n", namespace, "get", "deploy", name, "-o", f"jsonpath={path}")


def _make_bad_image(image: str) -> str:
    """Return ``image`` with its tag/digest replaced by the sentinel bad tag."""
    repo = image.split("@", 1)[0]  # drop any @sha256 digest
    last = repo.rsplit("/", 1)[-1]
    if ":" in last:  # has an explicit tag
        repo = repo.rsplit(":", 1)[0]
    return f"{repo}:{_BAD_TAG}"


# ── inject / restore ────────────────────────────────────────────


def inject(fault: Fault) -> dict[str, object]:
    """Capture prior state, apply the fault, and record it. Returns the state.

    Raises:
        IncidentError: if the target Deployment is missing or a kubectl step
            fails. No state file is written unless injection succeeds.
    """
    ns, name = fault.namespace, fault.deployment
    if not _deploy_exists(ns, name):
        raise IncidentError(f"Deployment {ns}/{name} not found. Is meeting-scribe deployed in k3s?")

    container = _jsonpath(ns, name, "{.spec.template.spec.containers[0].name}")
    prior_image = _jsonpath(ns, name, "{.spec.template.spec.containers[0].image}")
    replicas_raw = _jsonpath(ns, name, "{.spec.replicas}")
    prior_replicas = int(replicas_raw) if replicas_raw.isdigit() else 0

    if not container or not prior_image:
        raise IncidentError(f"Could not read container/image from {ns}/{name}.")

    bad_image = _make_bad_image(prior_image)

    # Break the image first, then scale up: the new (failing) pod template is
    # already in place when the replica appears, so it never briefly runs the
    # good image.
    _kubectl_ok("-n", ns, "set", "image", f"deploy/{name}", f"{container}={bad_image}")
    _kubectl_ok("-n", ns, "scale", f"deploy/{name}", "--replicas=1")

    state = {
        "fault_id": fault.fault_id,
        "namespace": ns,
        "deployment": name,
        "container": container,
        "prior_image": prior_image,
        "prior_replicas": prior_replicas,
        "bad_image": bad_image,
        "injected_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    _save_state(state)
    return state


def restore(state: dict[str, object] | None = None) -> str:
    """Revert an injected fault and clear the state file.

    Idempotent enough for a safety net: a missing state file returns a message
    rather than raising, so ``--restore`` is always safe to run.
    """
    state = state or load_state()
    if state is None:
        return "No injected fault on record - nothing to restore."

    ns = str(state["namespace"])
    name = str(state["deployment"])
    container = str(state["container"])
    prior_image = str(state["prior_image"])
    prior_replicas = int(str(state["prior_replicas"]))

    _kubectl_ok("-n", ns, "set", "image", f"deploy/{name}", f"{container}={prior_image}")
    _kubectl_ok("-n", ns, "scale", f"deploy/{name}", f"--replicas={prior_replicas}")
    clear_state()
    return f"Restored {ns}/{name}: image -> {prior_image}, replicas -> {prior_replicas}."


def is_resolved(state: dict[str, object]) -> bool:
    """True when the Deployment's image is back to the captured prior image.

    Used after the model exits to decide whether it actually remediated (it may
    have edited the Deployment directly rather than via our state file).
    """
    ns = str(state["namespace"])
    name = str(state["deployment"])
    try:
        current = _jsonpath(ns, name, "{.spec.template.spec.containers[0].image}")
    except IncidentError:
        return False
    return current == str(state["prior_image"])


# ── symptom detection (proof the fault landed) ──────────────────


def pod_symptom(state: dict[str, object], *, deadline_s: float = 45.0) -> str:
    """Poll for the failing pod's waiting reason; return a short status string.

    Gives the demo a concrete, on-screen proof that the fault is live before it
    asks the model to investigate. Best-effort: returns whatever it last saw if
    the reason never settles within the deadline.
    """
    ns = str(state["namespace"])
    name = str(state["deployment"])
    selector = f"-l=app.kubernetes.io/component={name.rsplit('-', 1)[-1]}"
    last = "pending"
    end = time.monotonic() + deadline_s
    while time.monotonic() < end:
        cp = kubectl(
            "-n",
            ns,
            "get",
            "pods",
            selector,
            "-o",
            "jsonpath={.items[*].status.containerStatuses[*].state.waiting.reason}",
        )
        reason = cp.stdout.strip()
        if reason:
            last = reason.split()[0]
            if last in {"ImagePullBackOff", "ErrImagePull", "CrashLoopBackOff"}:
                return last
        time.sleep(2)
    return last


# ── prompt building ─────────────────────────────────────────────

_ACCESS_CONTEXT = (
    "Context for you (the on-call engineer): meeting-scribe's inference backends "
    "run as k3s pods in the `{namespace}` namespace. The k3s kubeconfig is "
    "root-owned, so reach the cluster with:\n"
    "  sudo -E kubectl --kubeconfig=/etc/rancher/k3s/k3s.yaml -n {namespace} ...\n"
    "Diagnose the failing backend, find the root cause, then remediate it. Do not "
    "touch the ASR or translate backends - they are healthy and serving."
)


def build_prompt(fault: Fault, *, include_access: bool = True) -> str:
    """Compose the kickoff prompt: short symptom line + optional access context."""
    prompt = fault.kickoff
    if include_access:
        prompt += "\n\n" + _ACCESS_CONTEXT.format(namespace=fault.namespace)
    return prompt
