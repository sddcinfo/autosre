"""CPU-only docker-image preflight for a pinned vLLM image, run via k3s.

There is no docker daemon on this box (containerd via k3s is the only
runtime), so the probes run inside a single throwaway pod built from the
target image rather than `docker run`. One pod for every probe also means
the image pull only happens once: this doubles as a containerd pre-warm for
the image, which is why the pull wait is generous and its progress is
printed as it happens rather than done silently.

Each probe is a single kubectl exec: a one-line `python3 -c ...` or a plain
shell command, no GPU resource requested anywhere in the pod spec.

Usage:
    python preflight_image.py --image vllm/vllm-openai:v0.25.0 --out preflight.json
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

_NAMESPACE = "default"
_MIN_VLLM_VERSION = (0, 25)
_POD_WAIT_POLL_S = 5.0
# BackOff/Error states mean the pull or the container itself already failed;
# no amount of extra waiting fixes those, so bail out immediately.
_FATAL_WAITING_REASONS = {
    "ErrImagePull",
    "ImagePullBackOff",
    "CrashLoopBackOff",
    "InvalidImageName",
}


@dataclass
class ProbeResult:
    name: str
    argv: list[str]
    returncode: int
    stdout: str
    stderr: str


class PreflightError(Exception):
    """Operational failure (kubectl/pod lifecycle), distinct from a probe just failing."""


def _run(
    cmd: list[str], *, input_bytes: bytes | None = None, timeout: float | None = None
) -> subprocess.CompletedProcess[bytes]:
    try:
        return subprocess.run(
            cmd, input=input_bytes, capture_output=True, timeout=timeout, check=False
        )
    except subprocess.TimeoutExpired as exc:
        raise PreflightError(f"command timed out after {timeout}s: {' '.join(cmd)}") from exc
    except OSError as exc:
        raise PreflightError(f"failed to run {cmd[0]}: {exc}") from exc


def _pod_manifest(name: str, namespace: str, image: str) -> dict[str, Any]:
    return {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {"name": name, "namespace": namespace, "labels": {"app": "spike-preflight"}},
        "spec": {
            "restartPolicy": "Never",
            "containers": [
                {
                    "name": "preflight",
                    "image": image,
                    # Override whatever ENTRYPOINT/CMD the image ships (vllm serve, most
                    # likely) so the container just sits there for kubectl exec probes.
                    "command": ["/bin/sh", "-c", "sleep 3600"],
                    "resources": {
                        "requests": {"cpu": "500m", "memory": "1Gi"},
                        "limits": {"cpu": "2", "memory": "4Gi"},
                    },
                }
            ],
        },
    }


def _create_pod(name: str, namespace: str, image: str) -> None:
    manifest = json.dumps(_pod_manifest(name, namespace, image)).encode()
    cp = _run(["kubectl", "apply", "-f", "-"], input_bytes=manifest, timeout=30)
    if cp.returncode != 0:
        raise PreflightError(
            f"kubectl apply failed: {cp.stderr.decode('utf-8', 'replace').strip()}"
        )


def _delete_pod(name: str, namespace: str) -> None:
    _run(
        ["kubectl", "delete", "pod", name, "-n", namespace, "--ignore-not-found", "--wait=true"],
        timeout=90,
    )


def _pod_status(name: str, namespace: str) -> dict[str, Any] | None:
    cp = _run(["kubectl", "get", "pod", name, "-n", namespace, "-o", "json"], timeout=30)
    if cp.returncode != 0:
        return None
    return json.loads(cp.stdout)


def _pod_events(name: str, namespace: str) -> list[dict[str, Any]]:
    cp = _run(
        [
            "kubectl",
            "get",
            "events",
            "-n",
            namespace,
            "--field-selector",
            f"involvedObject.name={name}",
            "-o",
            "json",
        ],
        timeout=30,
    )
    if cp.returncode != 0:
        return []
    return list(json.loads(cp.stdout).get("items", []))


def _wait_for_pod_ready(name: str, namespace: str, timeout_s: float) -> tuple[bool, str]:
    """Poll pod status until Running+Ready, surfacing pull events as they arrive."""
    deadline = time.monotonic() + timeout_s
    start = time.monotonic()
    seen_events: set[tuple[str, str]] = set()
    last_phase = ""
    while time.monotonic() < deadline:
        pod = _pod_status(name, namespace)
        if pod is not None:
            phase = str(pod.get("status", {}).get("phase", "Unknown"))
            if phase != last_phase:
                elapsed = round(time.monotonic() - start, 1)
                print(f"  [{elapsed}s] pod phase={phase}")
                last_phase = phase
            for cs in pod.get("status", {}).get("containerStatuses") or []:
                waiting = cs.get("state", {}).get("waiting") or {}
                if waiting.get("reason") in _FATAL_WAITING_REASONS:
                    return False, f"{waiting.get('reason')}: {waiting.get('message', '')}"
                if cs.get("state", {}).get("running") and cs.get("ready"):
                    return True, "ready"
        for ev in _pod_events(name, namespace):
            key = (str(ev.get("reason")), str(ev.get("message")))
            if key not in seen_events:
                seen_events.add(key)
                elapsed = round(time.monotonic() - start, 1)
                print(f"  [{elapsed}s] event: {ev.get('reason')}: {ev.get('message')}")
        time.sleep(_POD_WAIT_POLL_S)
    return False, f"timed out after {timeout_s}s waiting for the pod to become ready"


def _exec_probe(
    name: str, pod: str, namespace: str, argv: list[str], timeout: float
) -> ProbeResult:
    cp = _run(["kubectl", "exec", pod, "-n", namespace, "--", *argv], timeout=timeout)
    return ProbeResult(
        name=name,
        argv=argv,
        returncode=cp.returncode,
        stdout=cp.stdout.decode("utf-8", "replace").strip(),
        stderr=cp.stderr.decode("utf-8", "replace").strip(),
    )


def _run_probes(pod: str, namespace: str, exec_timeout: float) -> list[ProbeResult]:
    probes: list[ProbeResult] = []

    def probe(probe_name: str, argv: list[str]) -> ProbeResult:
        r = _exec_probe(probe_name, pod, namespace, argv, exec_timeout)
        probes.append(r)
        return r

    probe("vllm_version", ["python3", "-c", "import vllm; print(vllm.__version__)"])
    vllm_dir_probe = probe(
        "vllm_package_dir",
        ["python3", "-c", "import vllm, os; print(os.path.dirname(vllm.__file__))"],
    )
    probe(
        "torch_version",
        ["python3", "-c", "import torch; print(torch.__version__, torch.version.cuda)"],
    )

    vllm_dir = (
        vllm_dir_probe.stdout.splitlines()[0]
        if vllm_dir_probe.returncode == 0 and vllm_dir_probe.stdout
        else ""
    )
    if vllm_dir:
        probe("laguna_in_model_registry", ["grep", "-ril", "laguna", vllm_dir])
        probe("poolside_v1_in_parsers", ["grep", "-ril", "poolside_v1", vllm_dir])
    else:
        probes.append(
            ProbeResult("laguna_in_model_registry", [], 2, "", "vllm package dir not resolved")
        )
        probes.append(
            ProbeResult("poolside_v1_in_parsers", [], 2, "", "vllm package dir not resolved")
        )

    probe(
        "flashinfer_version", ["python3", "-c", "import flashinfer; print(flashinfer.__version__)"]
    )
    probe("nvcc_version", ["sh", "-c", "command -v nvcc && nvcc --version || echo not-present"])

    return probes


def _vllm_version_ok(raw: str) -> bool:
    token = (raw.split(maxsplit=1)[0] if raw.split() else "").split("+")[0]
    parts = token.split(".")[:2]
    nums = []
    for part in parts:
        digits = "".join(ch for ch in part if ch.isdigit())
        nums.append(int(digits) if digits else 0)
    while len(nums) < 2:
        nums.append(0)
    return tuple(nums) >= _MIN_VLLM_VERSION


def _find(probes: list[ProbeResult], name: str) -> ProbeResult:
    return next(p for p in probes if p.name == name)


def _build_report(
    image: str, namespace: str, pod: str, pull_wait_s: float, probes: list[ProbeResult]
) -> dict[str, Any]:
    vllm_version = _find(probes, "vllm_version")
    laguna = _find(probes, "laguna_in_model_registry")
    poolside = _find(probes, "poolside_v1_in_parsers")

    vllm_ok = vllm_version.returncode == 0 and _vllm_version_ok(vllm_version.stdout)
    laguna_present = laguna.returncode == 0 and bool(laguna.stdout)
    poolside_present = poolside.returncode == 0 and bool(poolside.stdout)

    return {
        "image": image,
        "namespace": namespace,
        "pod": pod,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pull_wait_s": round(pull_wait_s, 1),
        "probes": {p.name: asdict(p) for p in probes},
        "checks": {
            "vllm_version_raw": vllm_version.stdout,
            "vllm_version_ok": vllm_ok,
            "vllm_min_version": ".".join(str(n) for n in _MIN_VLLM_VERSION),
            "laguna_present": laguna_present,
            "poolside_v1_present": poolside_present,
        },
        "ok": vllm_ok and laguna_present and poolside_present,
    }


@dataclass
class Args:
    image: str
    out: Path
    namespace: str = _NAMESPACE
    pull_timeout: float = 900.0
    exec_timeout: float = 60.0
    keep_pod: bool = False
    pod_name: str = field(default_factory=lambda: f"spike-preflight-{uuid.uuid4().hex[:8]}")


def _parse_args(argv: list[str] | None = None) -> Args:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, help="pinned image ref to preflight")
    parser.add_argument("--out", required=True, type=Path, help="result JSON path")
    parser.add_argument(
        "--namespace", default=_NAMESPACE, help="k3s namespace for the preflight pod"
    )
    parser.add_argument(
        "--pull-timeout",
        type=float,
        default=900.0,
        help="seconds to wait for the pod to become ready, i.e. the image pull budget (default 900)",
    )
    parser.add_argument(
        "--exec-timeout", type=float, default=60.0, help="seconds per kubectl exec probe"
    )
    parser.add_argument(
        "--keep-pod", action="store_true", help="skip teardown, for interactive debugging"
    )
    ns = parser.parse_args(argv)
    return Args(
        image=ns.image,
        out=ns.out,
        namespace=ns.namespace,
        pull_timeout=ns.pull_timeout,
        exec_timeout=ns.exec_timeout,
        keep_pod=ns.keep_pod,
    )


def main(argv: list[str] | None = None) -> int:
    if shutil.which("kubectl") is None:
        print("FAIL: kubectl not found on PATH", file=sys.stderr)
        return 2

    args = _parse_args(argv)
    pod = args.pod_name
    print(f"preflight pod {pod} -n {args.namespace}  image={args.image}")

    try:
        _create_pod(pod, args.namespace, args.image)
    except PreflightError as exc:
        print(f"FAIL: could not create preflight pod: {exc}", file=sys.stderr)
        return 2

    try:
        t0 = time.monotonic()
        ready, detail = _wait_for_pod_ready(pod, args.namespace, args.pull_timeout)
        pull_wait_s = time.monotonic() - t0
        if not ready:
            print(f"FAIL: image never became ready: {detail}", file=sys.stderr)
            return 2

        try:
            probes = _run_probes(pod, args.namespace, args.exec_timeout)
        except PreflightError as exc:
            print(f"FAIL: probe execution failed: {exc}", file=sys.stderr)
            return 2
    finally:
        if args.keep_pod:
            print(f"--keep-pod set; leaving {pod} running for inspection")
        else:
            _delete_pod(pod, args.namespace)

    report = _build_report(args.image, args.namespace, pod, pull_wait_s, probes)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))

    status = "PASS" if report["ok"] else "FAIL"
    checks = report["checks"]
    print(
        f"{status}: vllm={checks['vllm_version_raw'] or 'ERR'} "
        f"(>= {checks['vllm_min_version']}: {checks['vllm_version_ok']}) "
        f"laguna={checks['laguna_present']} poolside_v1={checks['poolside_v1_present']} "
        f"-> {args.out}"
    )
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
