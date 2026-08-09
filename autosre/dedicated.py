"""Dedicated-mode switch - flip the GB10 between SHARED (autosre vLLM + meeting-scribe
co-resident) and DEDICATED (meeting-scribe scaled to 0, vLLM on the coding overlay)
for the autoswe loop.

Failure-atomic + reversible (plan P1 #4/#5/#6):
  * `up`/`down` write a TRANSACTION RECORD before the first mutating step and mark
    each phase as it completes, so a crash mid-switch can be resumed/rolled back
    (not a half-switched dead end).
  * `up` refuses unless the system is at the canonical SHARED baseline (so the
    recorded restore target - base values + recorded scribe replicas - is faithful).
  * `down` stops autoswe.service FIRST (so the loop can't keep running against the
    wrong mode), then restores.
  * The desired mode is a durable LATCH reconciled on boot by autosre-mode-reconcile
    (NOT ExecStop) so a reboot preserves dedicated mode and only an explicit operator
    `down` restores shared.

All cluster I/O goes through an injectable Runner so the orchestration is unit-tested
without a live cluster. Nothing here scales infra unless `up`/`down` is actually run.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

_AUTOSRE_NS = "autosre"
_SCRIBE_NS = "meeting-scribe"
_AUTOSWE_NS = "autoswe"
_AUTOSWE_RELEASE = "autoswe"
_ORCHESTRATOR_SELECTOR = "app.kubernetes.io/component=orchestrator"
_GPU_PROFILE_CM = "meeting-scribe-gpu-profile"
_GPU_PROFILE_NS = "kube-system"
_VLLM_DEPLOY = "autosre-vllm-local"
_VLLM_SELECTOR = "app.kubernetes.io/component=vllm-local"
# Throwaway single-tenant staging created by the NVFP4 spike harness
# (benchmarks/spike_nvfp4_mtp/staging.py). down() and the spike branch of reconcile()
# must delete these and WAIT for the pod to go BEFORE restoring production through Helm:
# a reboot or reconcile with the spike Deployment still in etcd would otherwise load
# production vLLM while the challenger still holds the 128 GB unified GPU (two model
# servers, unified-memory OOM). The harness records the live names via
# record_spike_staging; these are the fallback when the latch carries no recorded entry.
_SPIKE_STAGING_NS = "autosre"
_SPIKE_STAGING_DEPLOY = "spike-vllm"
_SPIKE_STAGING_SVC = "spike-vllm"
_SPIKE_STAGING_SELECTOR = "app=spike-vllm"
# helm's default --wait timeout is 300s; an NVFP4 cold start measured 271s
# PodScheduled -> Ready on a contended boot (weights 18s, engine init 200s), so
# the default leaves ~30s of margin. 900s = worst observed x3, also covering an
# image re-pull.
_HELM_WAIT_TIMEOUT = "900s"
_CHART = Path(__file__).resolve().parents[1] / "helm" / "autosre"
_BASE_VALUES = _CHART / "values.yaml"
_CODING_VALUES = _CHART / "values-coding.yaml"
# Single source of the vLLM priority-preemption monkeypatch. values.yaml defaults
# vllm.preempt.patchPy to "" and the chart refuses to render an empty patch, so
# EVERY helm upgrade that re-renders the chart must stream it in via --set-file
# (same as the k3s deploy path), or the translation-priority guarantee disappears.
_PREEMPT_PY = Path(__file__).resolve().parent / "backends" / "vllm_priority_preempt.py"


def _preempt_set_file() -> list[str]:
    """helm args that inject the preempt patch from its single source file."""
    return ["--set-file", f"vllm.preempt.patchPy={_PREEMPT_PY}"]


def _latch_path() -> Path:
    from autosre.paths import machine_state_dir

    return machine_state_dir() / "dedicated-mode.json"


def _legacy_latch_path() -> Path:
    """The pre-2026-07-09 per-user XDG location, kept only as a read fallback."""
    from autosre.paths import state_dir

    return state_dir() / "dedicated-mode.json"


def _ensure_latch_dir(directory: Path) -> None:
    """Make the machine latch dir exist and stay writable by every operator.

    Mode 0777 without the sticky bit is deliberate: the latch is replaced by
    atomic rename, and a sticky dir refuses to rename over a file another
    user owns (the interactive operator writes the latch, delladmin's boot
    reconcile rewrites it). The sudo fallback covers a box where the parent
    is root-owned or the dir was first created by another user without the
    group bits.
    """

    def _writable() -> bool:
        return directory.is_dir() and os.access(directory, os.W_OK)

    if not _writable():
        with contextlib.suppress(OSError):
            directory.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        directory.chmod(0o777)
    if _writable() and (directory.stat().st_mode & 0o777) == 0o777:
        return
    for cmd in (["mkdir", "-p", str(directory)], ["chmod", "0777", str(directory)]):
        subprocess.run(
            ["sudo", "-n", *cmd], capture_output=True, text=True, timeout=30, check=False
        )
    if not _writable():
        raise RuntimeError(
            f"machine state dir {directory} is not writable and sudo -n could not fix it; "
            f"run: sudo mkdir -p {directory} && sudo chmod 0777 {directory}"
        )


class Runner(Protocol):
    def kubectl(self, *args: str) -> tuple[int, str]: ...
    def helm(self, *args: str) -> tuple[int, str]: ...
    def systemctl(self, *args: str) -> tuple[int, str]: ...
    def http_ok(self, url: str) -> bool: ...


# Drain gates select pods with this instead of --all: pods in a terminal phase
# hold no memory and never self-delete (Completed Argo step pods, evicted
# Failed pods), so waiting on them wedges the gate forever. The 2026-07-10
# boot-repair hung on the previous day's Completed pipeline pods exactly this
# way. kubectl exits 0 immediately when the selector matches nothing.
NON_TERMINAL_PODS = "--field-selector=status.phase!=Succeeded,status.phase!=Failed"

_KUBECTL_ARG_TIMEOUT = re.compile(r"^--timeout=(\d+)s$")


def _outer_timeout(args: tuple[str, ...]) -> float:
    """Subprocess kill timeout for a kubectl call: always outlives kubectl's own
    --timeout. The old fixed 120s outer limit killed a `wait --timeout=300s`
    mid-flight and surfaced as a raw TimeoutExpired traceback instead of a
    resumable phase error (2026-07-10)."""
    for a in args:
        m = _KUBECTL_ARG_TIMEOUT.match(a)
        if m:
            return float(m.group(1)) + 30.0
    return 120.0


class LiveRunner:
    """Real cluster runner (privileged kubectl via k3s_cmd, helm/systemctl via subprocess)."""

    def kubectl(self, *args: str) -> tuple[int, str]:
        from autosre import k3s_cmd

        r = k3s_cmd.kubectl(*args, timeout=_outer_timeout(args))
        return r.returncode, (r.stdout + r.stderr).strip()

    def helm(self, *args: str) -> tuple[int, str]:
        p = subprocess.run(
            ["sudo", "-E", "helm", "--kubeconfig=/etc/rancher/k3s/k3s.yaml", *args],
            capture_output=True,
            text=True,
            timeout=900,
            check=False,
        )
        return p.returncode, (p.stdout + p.stderr).strip()

    def systemctl(self, *args: str) -> tuple[int, str]:
        p = subprocess.run(
            ["systemctl", "--user", *args], capture_output=True, text=True, timeout=60, check=False
        )
        return p.returncode, (p.stdout + p.stderr).strip()

    def http_ok(self, url: str) -> bool:
        import urllib.request

        try:
            with urllib.request.urlopen(url, timeout=10) as resp:  # noqa: S310
                return bool(resp.status == 200)
        except Exception:
            return False


@dataclass
class Latch:
    mode: str = "shared"  # "shared" | "dedicated"
    phase: str = "done"  # transaction phase (resume/rollback marker)
    snapshot: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps({"mode": self.mode, "phase": self.phase, "snapshot": self.snapshot})


def read_latch() -> Latch:
    # The legacy fallback keeps an upgrade honest: a box that entered a mode
    # on the old per-user code must not read as "shared" until the first new
    # write lands. write_latch retires the invoking user's legacy copy.
    for path in (_latch_path(), _legacy_latch_path()):
        try:
            d = json.loads(path.read_text())
        except OSError, json.JSONDecodeError:
            continue
        return Latch(
            mode=d.get("mode", "shared"),
            phase=d.get("phase", "done"),
            snapshot=d.get("snapshot", {}),
        )
    return Latch()


def write_latch(latch: Latch) -> None:
    # The module docstring promises a durable latch reconciled on boot, so
    # the write must survive power loss: temp file + fsync + rename +
    # parent-dir fsync (atomic_durable_write), not a bare write_text+replace.
    from autosre.state import atomic_durable_write

    path = _latch_path()
    _ensure_latch_dir(path.parent)
    atomic_durable_write(path, latch.to_json())
    with contextlib.suppress(OSError):
        _legacy_latch_path().unlink(missing_ok=True)


class SnapshotError(RuntimeError):
    """A snapshot read (kubectl) failed; the mode switch must not proceed.

    Recording an empty snapshot instead would make ``down`` "restore"
    nothing and report ok=True with meeting-scribe left at 0 replicas.
    """


def _scribe_replicas(runner: Runner) -> dict[str, int]:
    rc, out = runner.kubectl(
        "get",
        "deploy",
        "-n",
        _SCRIBE_NS,
        "-o",
        "jsonpath={range .items[*]}{.metadata.name}={.spec.replicas}{'\\n'}{end}",
    )
    if rc != 0:
        # {} would be indistinguishable from "no scribe deployments exist",
        # which silently becomes an empty restore target. Fail closed.
        raise SnapshotError(f"kubectl get deploy -n {_SCRIBE_NS} failed: {out[:300]}")
    reps: dict[str, int] = {}
    for line in out.splitlines():
        if "=" in line:
            name, n = line.rsplit("=", 1)
            with contextlib.suppress(ValueError):
                reps[name.strip()] = int(n)
    return reps


def _vllm_image(runner: Runner) -> str:
    rc, out = runner.kubectl(
        "get",
        "deploy",
        _VLLM_DEPLOY,
        "-n",
        _AUTOSRE_NS,
        "-o",
        "jsonpath={.spec.template.spec.containers[0].image}",
    )
    return out if rc == 0 else ""


def _vllm_replicas(runner: Runner) -> int:
    rc, out = runner.kubectl(
        "get", "deploy", _VLLM_DEPLOY, "-n", _AUTOSRE_NS, "-o", "jsonpath={.spec.replicas}"
    )
    out = out.strip()
    if rc == 0 and out.isdigit():
        return int(out)
    return 1


def _proxy_url() -> str:
    from autosre.config import get_proxy_url

    return get_proxy_url()


def snapshot(runner: Runner) -> dict[str, Any]:
    return {
        "scribe_replicas": _scribe_replicas(runner),
        "vllm_image": _vllm_image(runner),
        "captured_unix": int(time.time()),
    }


def snapshot_imagegen(runner: Runner) -> dict[str, Any]:
    """Snapshot for the imagegen vacate: scribe replicas + the vLLM replica count
    (both are scaled to 0 so the SwarmUI pod gets the whole GPU). The restore path
    brings vLLM back via the base helm upgrade, but we record its replicas so the
    snapshot is complete and auditable."""
    return {
        "scribe_replicas": _scribe_replicas(runner),
        "vllm_replicas": _vllm_replicas(runner),
        "vllm_image": _vllm_image(runner),
        "captured_unix": int(time.time()),
    }


def _autoswe_chart_dir() -> Path | None:
    """Locate the autoswe Helm chart: AUTOSWE_CHART_DIR, else the appliance default."""
    env = os.environ.get("AUTOSWE_CHART_DIR")
    if env:
        p = Path(env)
        return p if (p / "Chart.yaml").is_file() else None
    default = Path("/data/repos/autoswe/helm/autoswe")
    return default if (default / "Chart.yaml").is_file() else None


def reconcile_orchestrator(runner: Runner, replicas: int) -> tuple[str, bool]:
    """Scale ONLY the autoswe orchestrator (by component label) to 0/1 to gate the GPU.

    Mirror of meeting-scribe's reconcile: prefer `helm upgrade --reuse-values` of the
    autoswe chart so the desired state is declarative (a later upgrade won't revert it)
    and journey-server is untouched; fall back to a label-scoped `kubectl scale
    statefulset` (never --all). Best effort - the in-pod Lease guarantees one writer."""
    chart = _autoswe_chart_dir()
    if (
        chart is not None
        and runner.helm("status", _AUTOSWE_RELEASE, "-n", _AUTOSWE_NS, "-o", "json")[0] == 0
    ):
        rc, _out = runner.helm(
            "upgrade",
            _AUTOSWE_RELEASE,
            str(chart),
            "-n",
            _AUTOSWE_NS,
            "--reuse-values",
            "--set",
            f"orchestrator.replicaCount={replicas}",
        )
        if rc == 0:
            return ("helm", True)
    rc, _out = runner.kubectl(
        "scale",
        "-n",
        _AUTOSWE_NS,
        "statefulset",
        "-l",
        _ORCHESTRATOR_SELECTOR,
        f"--replicas={replicas}",
    )
    return ("kubectl", rc == 0)


def record_gpu_profile_cas(runner: Runner, profile: str, owner: str, *, attempts: int = 5) -> bool:
    """Write profile/owner into the gpu-profile ConfigMap via resourceVersion CAS.

    The same single source of truth meeting-scribe writes; CAS (read rv -> modify ->
    `kubectl replace` which enforces rv -> retry on 409) so neither writer loses the
    other's update. updatedAt is audit-only. Uses a temp manifest file (the Runner has
    no stdin seam). Best effort - never raises."""
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    for _ in range(max(1, attempts)):
        rc, out = runner.kubectl(
            "get", "configmap", _GPU_PROFILE_CM, "-n", _GPU_PROFILE_NS, "-o", "json"
        )
        if rc != 0:
            rc2, out2 = runner.kubectl(
                "create",
                "configmap",
                _GPU_PROFILE_CM,
                "-n",
                _GPU_PROFILE_NS,
                f"--from-literal=profile={profile}",
                f"--from-literal=owner={owner}",
                f"--from-literal=updatedAt={now}",
            )
            if rc2 == 0:
                return True
            if "already exists" in out2.lower():
                continue
            return False
        try:
            obj = json.loads(out)
        except json.JSONDecodeError:
            return False
        data = obj.setdefault("data", {})
        data.update({"profile": profile, "owner": owner, "updatedAt": now})
        fd, path = tempfile.mkstemp(suffix=".json")
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(obj, f)  # keeps metadata.resourceVersion -> replace is a CAS
            rc3, out3 = runner.kubectl("replace", "-f", path)
        finally:
            with contextlib.suppress(OSError):
                Path(path).unlink()
        if rc3 == 0:
            return True
        low = out3.lower()
        if "conflict" in low or "please apply your changes to the latest version" in low:
            continue
        return False
    return False


def up(runner: Runner, *, dry_run: bool = False) -> dict[str, Any]:
    """Enter dedicated mode. Failure-atomic via the latch transaction record."""
    latch = read_latch()
    if latch.mode == "dedicated" and latch.phase == "done":
        return {"ok": True, "mode": "dedicated", "noop": True}

    # Resume: if a prior `up` is mid-flight (phase up:*), REUSE its snapshot. Taking
    # a fresh snapshot now would record the already-scaled-down scribe (0 replicas)
    # as the restore target, so `down` would never bring scribe back (P1 #5/#6).
    resuming = latch.phase.startswith("up:") and bool(latch.snapshot)
    # Refuse unless the system is at the canonical SHARED baseline (the module
    # docstring's promise, same gate as up_imagegen). Snapshotting from e.g. an
    # imagegen latch would record scribe at 0 replicas as the restore target and
    # load the coding vLLM while the SwarmUI pod still holds unified memory.
    if not resuming and not (latch.mode == "shared" and latch.phase == "done"):
        return {
            "ok": False,
            "phase": "precondition",
            "error": (
                f"dedicated-up requires the shared baseline (got mode={latch.mode} "
                f"phase={latch.phase}); run `dedicated down` first."
            ),
        }
    if resuming:
        snap = latch.snapshot
    else:
        try:
            snap = snapshot(runner)
        except SnapshotError as e:
            return {"ok": False, "phase": "snapshot", "error": str(e)[:300], "resumable": True}
    plan = [
        ("scale_scribe_down", ["scale", "deploy", "-n", _SCRIBE_NS, "--all", "--replicas=0"]),
        (
            "helm_upgrade_coding",
            [
                "upgrade",
                "autosre",
                str(_CHART),
                "-n",
                _AUTOSRE_NS,
                "-f",
                str(_BASE_VALUES),
                "-f",
                str(_CODING_VALUES),
                *_preempt_set_file(),
                "--wait",
                "--timeout",
                _HELM_WAIT_TIMEOUT,
            ],
        ),
    ]
    if dry_run:
        return {"ok": True, "dry_run": True, "snapshot": snap, "plan": [p[0] for p in plan]}

    # transaction record BEFORE the first mutating step (resume/rollback source)
    write_latch(Latch(mode="shared", phase="up:start", snapshot=snap))

    rc, out = runner.kubectl(*plan[0][1])
    if rc != 0:
        return {"ok": False, "phase": "scale_scribe_down", "error": out[:300]}
    write_latch(Latch(mode="shared", phase="up:scribe_down", snapshot=snap))

    rc, out = runner.helm(*plan[1][1])
    if rc != 0:
        return {"ok": False, "phase": "helm_upgrade_coding", "error": out[:300]}
    write_latch(Latch(mode="shared", phase="up:upgraded", snapshot=snap))

    # readiness gate: rollout + /v1/models before declaring dedicated
    rc, out = runner.kubectl(
        "rollout", "status", f"deploy/{_VLLM_DEPLOY}", "-n", _AUTOSRE_NS, "--timeout=600s"
    )
    ready = rc == 0 and runner.http_ok(f"{_proxy_url()}/v1/models")
    if not ready:
        return {"ok": False, "phase": "readiness", "error": out[:300], "resumable": True}

    # GPU is now dedicated: hand it to the orchestrator (scale to 1) and record the
    # profile in the shared source-of-truth CM. Best effort - the GPU is already
    # switched; an operator can retry these without re-running the whole transaction.
    reconcile_orchestrator(runner, 1)
    record_gpu_profile_cas(runner, "dedicated", "autosre")

    write_latch(Latch(mode="dedicated", phase="done", snapshot=snap))
    return {"ok": True, "mode": "dedicated"}


def up_imagegen(runner: Runner, *, dry_run: bool = False) -> dict[str, Any]:
    """Enter imagegen mode: vacate the GPU entirely (scribe -> 0 AND vLLM -> 0) so a
    SwarmUI/ComfyUI pod gets all 128 GB. Failure-atomic via the latch transaction
    record (ig-up:* phases), distinct from coding's up:* so a crash mid-vacate is
    never resumed as a coding upgrade. Refuses to start unless the system is at the
    canonical SHARED baseline, so the recorded restore snapshot is faithful."""
    latch = read_latch()
    if latch.mode == "imagegen" and latch.phase == "done":
        return {"ok": True, "mode": "imagegen", "noop": True}

    # Resume a crashed vacate: REUSE its snapshot (re-snapshotting now would record
    # the already-scaled-down scribe/vLLM as the restore target).
    resuming = latch.phase.startswith("ig-up:") and bool(latch.snapshot)
    if not resuming and not (latch.mode == "shared" and latch.phase == "done"):
        return {
            "ok": False,
            "phase": "precondition",
            "error": (
                f"imagegen-up requires the shared baseline (got mode={latch.mode} "
                f"phase={latch.phase}); run `dedicated down` first."
            ),
        }

    if resuming:
        snap = latch.snapshot
    else:
        try:
            snap = snapshot_imagegen(runner)
        except SnapshotError as e:
            return {"ok": False, "phase": "snapshot", "error": str(e)[:300], "resumable": True}
    plan = [
        ("scale_scribe_down", ["scale", "deploy", "-n", _SCRIBE_NS, "--all", "--replicas=0"]),
        ("scale_vllm_down", ["scale", "deploy", _VLLM_DEPLOY, "-n", _AUTOSRE_NS, "--replicas=0"]),
    ]
    if dry_run:
        return {"ok": True, "dry_run": True, "snapshot": snap, "plan": [p[0] for p in plan]}

    write_latch(Latch(mode="shared", phase="ig-up:start", snapshot=snap))

    rc, out = runner.kubectl(*plan[0][1])
    if rc != 0:
        return {"ok": False, "phase": "scale_scribe_down", "error": out[:300]}
    write_latch(Latch(mode="shared", phase="ig-up:scribe_down", snapshot=snap))

    rc, out = runner.kubectl(*plan[1][1])
    if rc != 0:
        return {"ok": False, "phase": "scale_vllm_down", "error": out[:300]}
    write_latch(Latch(mode="shared", phase="ig-up:vllm_down", snapshot=snap))

    # readiness gate: EVERY GPU tenant must be fully GONE (memory released) before
    # we declare imagegen. The GB10 has 128 GB of UNIFIED memory, so a SwarmUI pod
    # loading a model while a still-terminating vLLM (~84 GB) or scribe (~10 GB)
    # pod holds the device is a hard OOM. Waiting for both deletions is the gate
    # that enforces the mutual exclusion the whole mode exists for.
    for ns, sel in ((_AUTOSRE_NS, _VLLM_SELECTOR), (_SCRIBE_NS, None)):
        args = ["wait", "--for=delete", "pod", "-n", ns, "--timeout=300s"]
        args += ["-l", sel] if sel else [NON_TERMINAL_PODS]
        rc, out = runner.kubectl(*args)
        if rc != 0:
            return {"ok": False, "phase": "drain", "error": out[:300], "resumable": True}

    write_latch(Latch(mode="imagegen", phase="done", snapshot=snap))
    return {"ok": True, "mode": "imagegen"}


def up_spike(runner: Runner, *, dry_run: bool = False) -> dict[str, Any]:
    """Vacate the GPU for a benchmark-spike tenant: scale scribe -> 0 AND vLLM -> 0 and
    wait for both pods to fully delete (unified memory released) before a challenger
    loads. Latch mode=spike, sp-up:* phases - distinct from imagegen so a crashed vacate
    is never resumed as an imagegen up. The spike is TRANSIENT: unlike dedicated/imagegen
    it is not a durable desired mode, so a crash mid-vacate or a reboot reconciles by
    RESTORING the shared baseline (via `down`), never by re-vacating - the box is never
    stranded at 0 waiting for a tenant that will not arrive. Finalize with `down`
    (reject -> committed shared baseline) or `promote_spike` (challenger win)."""
    latch = read_latch()
    if latch.mode == "spike" and latch.phase == "done":
        return {"ok": True, "mode": "spike", "noop": True}

    resuming = latch.phase.startswith("sp-up:") and bool(latch.snapshot)
    if not resuming and not (latch.mode == "shared" and latch.phase == "done"):
        return {
            "ok": False,
            "phase": "precondition",
            "error": (
                f"spike-up requires the shared baseline (got mode={latch.mode} "
                f"phase={latch.phase}); run `dedicated down` first."
            ),
        }
    if resuming:
        snap = latch.snapshot
    else:
        try:
            snap = snapshot_imagegen(runner)
        except SnapshotError as e:
            return {"ok": False, "phase": "snapshot", "error": str(e)[:300], "resumable": True}
    plan = [
        ("scale_scribe_down", ["scale", "deploy", "-n", _SCRIBE_NS, "--all", "--replicas=0"]),
        ("scale_vllm_down", ["scale", "deploy", _VLLM_DEPLOY, "-n", _AUTOSRE_NS, "--replicas=0"]),
    ]
    if dry_run:
        return {"ok": True, "dry_run": True, "snapshot": snap, "plan": [p[0] for p in plan]}

    write_latch(Latch(mode="shared", phase="sp-up:start", snapshot=snap))
    rc, out = runner.kubectl(*plan[0][1])
    if rc != 0:
        return {"ok": False, "phase": "scale_scribe_down", "error": out[:300]}
    write_latch(Latch(mode="shared", phase="sp-up:scribe_down", snapshot=snap))
    rc, out = runner.kubectl(*plan[1][1])
    if rc != 0:
        return {"ok": False, "phase": "scale_vllm_down", "error": out[:300]}
    write_latch(Latch(mode="shared", phase="sp-up:vllm_down", snapshot=snap))

    # Same hard mutual-exclusion gate as imagegen: both GPU tenants must be fully
    # GONE (128 GB unified pool released) before a challenger loads, else OOM.
    for ns, sel in ((_AUTOSRE_NS, _VLLM_SELECTOR), (_SCRIBE_NS, None)):
        args = ["wait", "--for=delete", "pod", "-n", ns, "--timeout=300s"]
        args += ["-l", sel] if sel else [NON_TERMINAL_PODS]
        rc, out = runner.kubectl(*args)
        if rc != 0:
            return {"ok": False, "phase": "drain", "error": out[:300], "resumable": True}

    write_latch(Latch(mode="spike", phase="done", snapshot=snap))
    return {"ok": True, "mode": "spike"}


def record_spike_staging(names: dict[str, str]) -> None:
    """Record the throwaway spike staging resources in the current latch snapshot so
    down()/reconcile() delete them BEFORE the Helm production restore. The spike harness
    calls this AFTER up_spike and BEFORE it creates the Deployment/Service, so a crash or
    reboot between apply and teardown still has the cleanup targets on disk. Idempotent:
    re-recording overwrites the entry while preserving the rest of the snapshot (the
    scribe_replicas restore target)."""
    latch = read_latch()
    snap = dict(latch.snapshot)
    snap["spike_staging"] = dict(names)
    write_latch(Latch(mode=latch.mode, phase=latch.phase, snapshot=snap))


def _spike_targets(recorded: dict[str, str] | None) -> tuple[str, str, str, str]:
    """(namespace, deployment, service, selector) for the staging cleanup: the recorded
    names when present, else the well-known defaults."""
    r = recorded or {}
    return (
        r.get("namespace", _SPIKE_STAGING_NS),
        r.get("deployment", _SPIKE_STAGING_DEPLOY),
        r.get("service", _SPIKE_STAGING_SVC),
        r.get("selector", _SPIKE_STAGING_SELECTOR),
    )


def _spike_staging_present(runner: Runner, ns: str, selector: str) -> bool:
    rc, out = runner.kubectl(
        "get", "pods", "-n", ns, "-l", selector, "-o", "jsonpath={.items[*].metadata.name}"
    )
    return rc == 0 and bool(out.strip())


def _delete_spike_staging(runner: Runner, recorded: dict[str, str] | None) -> tuple[bool, str]:
    """Delete the throwaway spike Deployment+Service and WAIT for its pod to go before
    returning. Idempotent: when no staging pod is running the deletes are no-ops and the
    wait is skipped (a `--for=delete` on an absent selector reports "no matching
    resources" and would fail spuriously). Returns (ok, detail); ok is False only when a
    present staging pod fails to drain within the timeout, in which case the caller must
    NOT restore production (two model servers would co-reside on the unified GPU)."""
    ns, deploy, svc, selector = _spike_targets(recorded)
    present = _spike_staging_present(runner, ns, selector)
    runner.kubectl("delete", "deploy", deploy, "-n", ns, "--ignore-not-found", "--wait=false")
    runner.kubectl("delete", "svc", svc, "-n", ns, "--ignore-not-found")
    if not present:
        return True, ""
    rc, out = runner.kubectl(
        "wait", "--for=delete", "pod", "-n", ns, "-l", selector, "--timeout=300s"
    )
    return rc == 0, out


def down(runner: Runner, *, dry_run: bool = False) -> dict[str, Any]:
    """Restore shared mode from EITHER dedicated-coding OR imagegen (or a crashed
    mid-up latch of either). Stops autoswe.service first, then restores from snapshot.
    The base helm upgrade resets vLLM to replicaCount 1, bringing it back regardless
    of whether it went down via the coding overlay (dedicated) or a scale-to-0
    (imagegen). Any throwaway spike staging is deleted (and drained) FIRST so the
    restored production vLLM never co-resides with a challenger on the GPU."""
    latch = read_latch()
    if latch.mode == "shared" and latch.phase == "done":
        return {"ok": True, "mode": "shared", "noop": True}

    # Preserve the mode being torn down in the in-flight records so `status` is
    # truthful. A mid-up latch still reads mode="shared", so infer the real source
    # from the phase prefix (ig-up: => imagegen, aidp-up: => aidp, up: => dedicated).
    if latch.mode != "shared":
        src_mode = latch.mode
    elif latch.phase.startswith("ig-up:"):
        src_mode = "imagegen"
    elif latch.phase.startswith("aidp-up:"):
        src_mode = "aidp"
    else:
        src_mode = "dedicated"
    snap = latch.snapshot or {}
    scribe_reps = snap.get("scribe_replicas", {})
    if dry_run:
        return {"ok": True, "dry_run": True, "restore_scribe": scribe_reps}

    # stop the loop FIRST so it can't keep running against the wrong mode: scale the
    # k8s orchestrator to 0 (it stops using the GPU before the vLLM is reset), and
    # stop the legacy host unit too (belt-and-suspenders during staged retirement).
    reconcile_orchestrator(runner, 0)
    runner.systemctl("stop", "autoswe.service")

    if src_mode == "aidp":
        # Park the aidp stack BEFORE the base helm restore: the 0.60 vLLM must
        # never load while Milvus and the embedding slice still hold unified
        # memory. Lazy import: dedicated_aidp imports this module's primitives.
        from autosre.dedicated_aidp import teardown_aidp_stack

        ok, detail = teardown_aidp_stack(runner)
        if not ok:
            return {"ok": False, "phase": "teardown_aidp", "error": detail[:300], "resumable": True}

    write_latch(Latch(mode=src_mode, phase="down:start", snapshot=snap))

    # Delete any throwaway spike staging and WAIT for its pod to go BEFORE the base helm
    # restore. A reboot/reconcile with the spike Deployment still present would otherwise
    # load production vLLM onto a GPU the challenger still holds. Idempotent no-op for the
    # common dedicated/imagegen/aidp restore (no staging exists).
    ok, detail = _delete_spike_staging(runner, snap.get("spike_staging"))
    if not ok:
        return {
            "ok": False,
            "phase": "spike_staging_drain",
            "error": detail[:300],
            "resumable": True,
        }

    rc, out = runner.helm(
        "upgrade",
        "autosre",
        str(_CHART),
        "-n",
        _AUTOSRE_NS,
        "-f",
        str(_BASE_VALUES),
        *_preempt_set_file(),
        "--wait",
        "--timeout",
        _HELM_WAIT_TIMEOUT,
    )
    if rc != 0:
        return {"ok": False, "phase": "helm_restore", "error": out[:300], "resumable": True}
    write_latch(Latch(mode=src_mode, phase="down:restored", snapshot=snap))

    # scale scribe back to recorded replicas (only those that were enabled)
    for name, n in scribe_reps.items():
        if n and n > 0:
            rc, out = runner.kubectl("scale", f"deploy/{name}", "-n", _SCRIBE_NS, f"--replicas={n}")
            if rc != 0:
                # Latch stays at down:restored with the snapshot intact, so a
                # re-run (or boot reconcile) retries the scribe restore instead
                # of silently leaving scribe at 0 behind an ok=True.
                return {
                    "ok": False,
                    "phase": "restore_scribe",
                    "error": out[:300],
                    "resumable": True,
                }

    # Back at the shared baseline: record it in the shared source-of-truth CM (the
    # orchestrator was already scaled to 0 at the top). Best effort.
    record_gpu_profile_cas(runner, "shared", "autosre")
    write_latch(Latch(mode="shared", phase="done", snapshot={}))
    return {"ok": True, "mode": "shared"}


def promote_spike(
    runner: Runner,
    *,
    image_tag: str,
    model_id: str,
    gpu_mem_util: str,
    quantization: str = "",
    extra_env: dict[str, str] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Finalize a WINNING spike by promoting the shared-production variant in place.

    helm-upgrades the base release (which KEEPS the base-values controls scribe relies
    on under coding load: --scheduling-policy=priority, the preempt patch, shared
    max_num_seqs/max_num_batched_tokens) with ONLY the image tag, model id, quantization,
    and a retuned shared gpu_memory_utilization overridden, then restores scribe to its
    snapshot. While the promoted variant differs from the committed values.yaml the
    recipe-parity sentinel WARNs; landing the promotion in values.yaml (as the NVFP4/0.24
    cutover did) clears it. Clears the latch to shared so boot-reconcile leaves the
    promoted deployment alone (k3s keeps it in etcd across a reboot; only an explicit
    `dedicated down` reverts to the committed base values)."""
    latch = read_latch()
    snap = latch.snapshot or {}
    scribe_reps = snap.get("scribe_replicas", {})
    overrides = [
        "--set",
        "images.vllm.digest=",  # clear any committed digest pin so the tag below is used
        "--set",
        f"images.vllm.tag={image_tag}",
        "--set",
        f"vllm.model.id={model_id}",
        "--set",
        f"vllm.model.quantization={quantization}",  # "" => omit --quantization (NVFP4 auto-detect)
        "--set",
        f"vllm.model.gpuMemoryUtilization={gpu_mem_util}",
    ]
    # Extra container env merged into vllm.env (e.g. VLLM_USE_DEEP_GEMM=0, required for
    # this model family on the stock 0.24.0 image / sm_121). --set-string so a value like
    # "0" stays a string, not a helm int.
    for k, v in (extra_env or {}).items():
        overrides += ["--set-string", f"vllm.env.{k}={v}"]
    if dry_run:
        return {"ok": True, "dry_run": True, "overrides": overrides, "restore_scribe": scribe_reps}

    write_latch(Latch(mode="spike", phase="sp-promote:start", snapshot=snap))
    rc, out = runner.helm(
        "upgrade",
        "autosre",
        str(_CHART),
        "-n",
        _AUTOSRE_NS,
        "-f",
        str(_BASE_VALUES),
        *overrides,
        *_preempt_set_file(),
        "--wait",
        "--timeout",
        _HELM_WAIT_TIMEOUT,
    )
    if rc != 0:
        return {"ok": False, "phase": "helm_promote", "error": out[:300], "resumable": True}
    write_latch(Latch(mode="spike", phase="sp-promote:upgraded", snapshot=snap))

    # helm --set-file only rewrites the preempt ConfigMap; when the rest of the pod
    # template is unchanged (e.g. re-promoting the same model with a patched .pth) k8s
    # does NOT restart the pod, so the STALE hook keeps running (and a bad hook
    # crash-loops the engine on the first scheduled request). Force a fresh pod so the
    # current .pth is always the one loaded; the rollout-status wait below gates on it.
    runner.kubectl("rollout", "restart", f"deploy/{_VLLM_DEPLOY}", "-n", _AUTOSRE_NS)

    rc, out = runner.kubectl(
        "rollout", "status", f"deploy/{_VLLM_DEPLOY}", "-n", _AUTOSRE_NS, "--timeout=600s"
    )
    if rc != 0:
        return {"ok": False, "phase": "readiness", "error": out[:300], "resumable": True}
    for name, n in scribe_reps.items():
        if n and n > 0:
            rc, out = runner.kubectl("scale", f"deploy/{name}", "-n", _SCRIBE_NS, f"--replicas={n}")
            if rc != 0:
                return {
                    "ok": False,
                    "phase": "restore_scribe",
                    "error": out[:300],
                    "resumable": True,
                }

    record_gpu_profile_cas(runner, "shared", "autosre")
    write_latch(Latch(mode="shared", phase="done", snapshot={}))
    return {"ok": True, "mode": "shared", "promoted": True}


def reconcile(runner: Runner) -> dict[str, Any]:
    """Boot reconcile: apply the durable latch's desired mode to the cluster.

    Called by autosre-mode-reconcile.service after k3s is up. A reboot preserves
    dedicated mode (no ExecStop restore) - this re-asserts it idempotently.
    """
    latch = read_latch()
    # The spike is TRANSIENT, not a durable desired mode: a crashed vacate/promote or a
    # reboot in spike mode reconciles by RESTORING the shared baseline (never
    # re-vacating), so the box is never stranded at 0 waiting for a benchmark tenant
    # that is not coming back. down() deletes any leftover spike staging (etcd-restored
    # after a reboot) and waits for it to drain before the Helm restore, so production
    # never co-resides with the challenger on the GPU.
    if (
        latch.phase.startswith("sp-up:")
        or latch.phase.startswith("sp-promote:")
        or latch.mode == "spike"
    ):
        return down(runner)
    # aidp is TRANSIENT like the spike: a reboot in aidp mode restores the shared
    # baseline (never re-enters aidp). The /run/aidp/active marker is already gone
    # (tmpfs), so any etcd-restored aidp GPU pods are parked in Init until this
    # down() scales them away.
    if latch.mode == "aidp" or latch.phase.startswith("aidp-up:"):
        return down(runner)
    # In-flight transactions: resume by phase PREFIX, which is unambiguous across
    # modes (ig-up:* is never resumed as a coding up:*, and vice versa).
    if latch.phase.startswith("ig-up:"):
        return up_imagegen(runner)
    if latch.phase.startswith("up:"):
        return up(runner)
    if latch.phase.startswith("down:"):
        return down(runner)
    # Terminal modes: re-assert the durable desired mode (idempotent; the up_*
    # functions no-op if the cluster is already there).
    if latch.mode == "imagegen":
        return up_imagegen(runner)
    if latch.mode == "dedicated":
        return up(runner)
    return {"ok": True, "mode": "shared", "noop": True}
