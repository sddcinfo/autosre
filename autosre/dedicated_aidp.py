"""aidp mode: reprofile the 35B as the AI Data Platform demo's RAG backend.

`up_aidp` pauses meeting-scribe and bounces the vLLM onto the SMALLER
values-aidp.yaml profile (util 0.40, 64k context) so the aidp data stack
(Trino, Elasticsearch, Milvus GPU, embedding vLLM, Spark jobs in namespace
``aidp``) fits the unified pool beside it. Scaling the aidp Deployments up
is NOT done here: `sddc k3s mode aidp` owns that, after this latch commits.

aidp is TRANSIENT like the benchmark spike: a reboot or crash mid-switch
reconciles by restoring the shared baseline, never by re-entering aidp. The
volatile marker file backs that promise at the pod level: aidp GPU pods gate
their init on /run/aidp/active, which this module writes on up and removes
on down, and which a reboot clears for free (tmpfs).
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from autosre.dedicated import (
    _AUTOSRE_NS,
    _BASE_VALUES,
    _CHART,
    _HELM_WAIT_TIMEOUT,
    _SCRIBE_NS,
    _VLLM_DEPLOY,
    NON_TERMINAL_PODS,
    Latch,
    Runner,
    SnapshotError,
    _proxy_url,
    read_latch,
    record_gpu_profile_cas,
    snapshot,
    write_latch,
)

AIDP_NS = "aidp"
_AIDP_VALUES = _CHART / "values-aidp.yaml"
_ACTIVE_MARKER = Path("/run/aidp/active")


def write_active_marker() -> tuple[bool, str]:
    """Create the volatile activation marker (root-owned tmpfs path, hence sudo)."""
    p = subprocess.run(
        ["sudo", "-n", "install", "-D", "-m", "0644", "/dev/null", str(_ACTIVE_MARKER)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    return p.returncode == 0, (p.stdout + p.stderr).strip()


def remove_active_marker() -> tuple[bool, str]:
    p = subprocess.run(
        ["sudo", "-n", "rm", "-f", str(_ACTIVE_MARKER)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    return p.returncode == 0, (p.stdout + p.stderr).strip()


def clone_coherence_error(runner: Runner) -> str | None:
    """Refuse the aidp upgrade when the local chart cannot faithfully restate prod.

    The helm upgrade re-applies the FULL base values, so a stale clone (for
    example an appliance /data/repos checkout still carrying the previous
    model or image) would silently roll production back as a side effect of
    entering aidp mode. The chart path is derived from this installed
    package's own clone, so the checks left are: the overlay exists, and the
    base values' vLLM image + model id match what is LIVE right now.
    """
    if not _AIDP_VALUES.exists():
        return (
            f"values-aidp.yaml not found in {_CHART}; this clone predates the aidp "
            "profile. Sync it (git_sync / gb10 upgrade) before entering aidp mode."
        )
    try:
        import yaml

        vals = yaml.safe_load(_BASE_VALUES.read_text()) or {}
    except OSError as e:
        return f"cannot read base values {_BASE_VALUES}: {e}"
    img = vals.get("images", {}).get("vllm", {})
    chart_image = f"{img.get('repository', '')}:{img.get('tag', '')}"
    chart_digest = img.get("digest", "")
    chart_model = vals.get("vllm", {}).get("model", {}).get("id", "")

    rc, live_image = runner.kubectl(
        "get",
        "deploy",
        _VLLM_DEPLOY,
        "-n",
        _AUTOSRE_NS,
        "-o",
        "jsonpath={.spec.template.spec.containers[0].image}",
    )
    if rc != 0:
        return f"cannot read live vLLM image: {live_image[:200]}"
    rc, live_args = runner.kubectl(
        "get",
        "deploy",
        _VLLM_DEPLOY,
        "-n",
        _AUTOSRE_NS,
        "-o",
        "jsonpath={.spec.template.spec.containers[0].args}",
    )
    if rc != 0:
        return f"cannot read live vLLM args: {live_args[:200]}"

    image_ok = live_image == chart_image or (bool(chart_digest) and chart_digest in live_image)
    if not image_ok:
        return (
            f"chart vLLM image {chart_image!r} does not match live {live_image!r}; "
            "the clone is stale and a helm upgrade would roll production back. Sync it first."
        )
    if chart_model and chart_model not in live_args:
        return (
            f"chart model id {chart_model!r} not present in the live vLLM args; "
            "the clone is stale and a helm upgrade would roll production back. Sync it first."
        )
    return None


def up_aidp(runner: Runner, *, dry_run: bool = False) -> dict[str, Any]:
    """Enter aidp mode. Failure-atomic via the latch (aidp-up:* phases)."""
    latch = read_latch()
    if latch.mode == "aidp" and latch.phase == "done":
        return {"ok": True, "mode": "aidp", "noop": True}

    # Resume a crashed switch with ITS snapshot; a fresh one would record the
    # already-paused scribe (0 replicas) as the restore target.
    resuming = latch.phase.startswith("aidp-up:") and bool(latch.snapshot)
    if not resuming and not (latch.mode == "shared" and latch.phase == "done"):
        return {
            "ok": False,
            "phase": "precondition",
            "error": (
                f"aidp-up requires the shared baseline (got mode={latch.mode} "
                f"phase={latch.phase}); run `dedicated down` first."
            ),
        }

    coherence = clone_coherence_error(runner)
    if coherence:
        return {"ok": False, "phase": "clone_coherence", "error": coherence}

    if resuming:
        snap = latch.snapshot
    else:
        try:
            snap = snapshot(runner)
        except SnapshotError as e:
            return {"ok": False, "phase": "snapshot", "error": str(e)[:300], "resumable": True}

    helm_args = [
        "upgrade",
        "autosre",
        str(_CHART),
        "-n",
        _AUTOSRE_NS,
        "-f",
        str(_BASE_VALUES),
        "-f",
        str(_AIDP_VALUES),
        "--wait",
        "--timeout",
        _HELM_WAIT_TIMEOUT,
    ]
    if dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "snapshot": snap,
            "plan": ["scale_scribe_down", "wait_scribe_gone", "helm_upgrade_aidp", "marker"],
        }

    write_latch(Latch(mode="shared", phase="aidp-up:start", snapshot=snap))

    rc, out = runner.kubectl("scale", "deploy", "-n", _SCRIBE_NS, "--all", "--replicas=0")
    if rc != 0:
        return {"ok": False, "phase": "scale_scribe_down", "error": out[:300]}
    # Unified memory: the vLLM bounce must not race scribe teardown, or the two
    # can transiently overcommit the pool (the imagegen-vacate lesson).
    rc, out = runner.kubectl(
        "wait", "--for=delete", "pod", NON_TERMINAL_PODS, "-n", _SCRIBE_NS, "--timeout=300s"
    )
    if rc != 0:
        return {"ok": False, "phase": "wait_scribe_gone", "error": out[:300], "resumable": True}
    write_latch(Latch(mode="shared", phase="aidp-up:scribe_down", snapshot=snap))

    rc, out = runner.helm(*helm_args)
    if rc != 0:
        return {"ok": False, "phase": "helm_upgrade_aidp", "error": out[:300]}
    write_latch(Latch(mode="shared", phase="aidp-up:upgraded", snapshot=snap))

    rc, out = runner.kubectl(
        "rollout", "status", f"deploy/{_VLLM_DEPLOY}", "-n", _AUTOSRE_NS, "--timeout=600s"
    )
    ready = rc == 0 and runner.http_ok(f"{_proxy_url()}/v1/models")
    if not ready:
        return {"ok": False, "phase": "readiness", "error": out[:300], "resumable": True}

    ok, err = write_active_marker()
    if not ok:
        # Fail closed: without the marker the aidp GPU pods hold in Init, so
        # reporting success here would strand `sddc k3s mode aidp` later.
        return {"ok": False, "phase": "marker", "error": err[:300], "resumable": True}

    record_gpu_profile_cas(runner, "aidp", "autosre")
    write_latch(Latch(mode="aidp", phase="done", snapshot=snap))
    return {"ok": True, "mode": "aidp"}


def teardown_aidp_stack(runner: Runner) -> tuple[bool, str]:
    """Park the aidp namespace: marker off, all Deployments to 0, pods gone.

    Runs BEFORE the base helm restore in `down`, so the 0.60 vLLM never loads
    while aidp GPU pods (Milvus, the embedding slice) still hold unified
    memory. Tolerates a missing namespace (chart not deployed).
    """
    remove_active_marker()
    rc, out = runner.kubectl("get", "ns", AIDP_NS, "-o", "name")
    if rc != 0:
        return True, "aidp namespace absent"
    rc, out = runner.kubectl("scale", "deploy", "-n", AIDP_NS, "--all", "--replicas=0")
    if rc != 0:
        return False, f"scale aidp to 0 failed: {out[:300]}"
    rc, out = runner.kubectl(
        "wait", "--for=delete", "pod", NON_TERMINAL_PODS, "-n", AIDP_NS, "--timeout=300s"
    )
    if rc != 0:
        return False, f"aidp pods not gone: {out[:300]}"
    return True, "aidp stack parked"
