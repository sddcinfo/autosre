"""Throwaway single-tenant vLLM staging Deployment for the NVFP4/MTP spike.

Mirrors ``helm/autosre/templates/deployment-vllm.yaml`` (runtimeClass nvidia, HF-cache
hostPath, mandatory-offline env, /dev/shm) but with a DISTINCT name/label so it never
collides with the production ``autosre-vllm-local`` selector, its podAntiAffinity, or the
pinned ClusterIP ``10.96.0.30``. The challenger is reached over a DYNAMICALLY-assigned
ClusterIP (the exact host->ClusterIP transport production uses), never a port-forward,
whose API-server SPDY hop would distort TTFT.

Privileged cluster I/O goes through ``autosre.k3s_cmd`` (same seam the dedicated-mode
machinery uses). Single-tenant only: this assumes the GPU was already vacated via
``autosre.dedicated.up_spike`` before a challenger is applied.
"""

from __future__ import annotations

import json
import re
import tempfile
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from autosre import k3s_cmd

NS = "autosre"
NAME = "spike-vllm"
PORT = 8015
HF_HOSTPATH = "/data/huggingface"
_SELECTOR = f"app={NAME}"


def _kubectl(*args: str, timeout: int = 120) -> tuple[int, str]:
    r = k3s_cmd.kubectl(*args, timeout=timeout)
    return r.returncode, (r.stdout + r.stderr).strip()


def staging_targets() -> dict[str, str]:
    """The throwaway staging resource identifiers, passed to
    ``autosre.dedicated.record_spike_staging`` so ``down()``/``reconcile()`` can delete
    the Deployment/Service (and wait for the pod to drain) BEFORE restoring production."""
    return {
        "namespace": NS,
        "deployment": NAME,
        "service": NAME,
        "selector": _SELECTOR,
    }


@dataclass
class StagingSpec:
    """One challenger: an image + model + serve args, single tenant, port 8015."""

    label: str  # config id, e.g. "nvfp4_0.24"
    image: str  # full image ref (repo:tag or repo@digest)
    model_id: str
    args: list[str]  # vllm serve args AFTER the model id (single-tenant: no priority/preempt)
    env: dict[str, str] = field(default_factory=dict)
    mem_limit: str = "120Gi"  # pod cgroup ceiling; lower it (e.g. MTP) to force a contained OOM


def _manifest(spec: StagingSpec) -> dict[str, object]:
    env = [
        {"name": "NVIDIA_VISIBLE_DEVICES", "value": "all"},
        {"name": "NVIDIA_DISABLE_REQUIRE", "value": "1"},
        {"name": "HF_HUB_OFFLINE", "value": "1"},
        {"name": "TRANSFORMERS_OFFLINE", "value": "1"},
        {"name": "HF_HUB_CACHE", "value": "/root/.cache/huggingface/hub"},
    ]
    env.extend({"name": k, "value": str(v)} for k, v in spec.env.items())
    probe = {
        "httpGet": {"path": "/health", "port": PORT},
        "initialDelaySeconds": 60,
        "periodSeconds": 10,
        "timeoutSeconds": 10,
        "failureThreshold": 60,
    }
    container = {
        "name": "vllm",
        "image": spec.image,
        "imagePullPolicy": "IfNotPresent",
        "ports": [{"containerPort": PORT, "name": "http", "protocol": "TCP"}],
        "args": [spec.model_id, "--host", "0.0.0.0", "--port", str(PORT), *spec.args],
        "env": env,
        "resources": {
            "limits": {"cpu": "8", "memory": spec.mem_limit},
            "requests": {"cpu": "2", "memory": "8Gi"},
        },
        "volumeMounts": [
            {"name": "hf-cache", "mountPath": "/root/.cache/huggingface"},
            {"name": "shm", "mountPath": "/dev/shm"},
        ],
        "livenessProbe": probe,
        "readinessProbe": probe,
    }
    labels = {"app": NAME}
    annotations = {"spike-config": spec.label}
    deploy = {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": {"name": NAME, "namespace": NS, "labels": labels, "annotations": annotations},
        "spec": {
            "replicas": 1,
            "strategy": {"type": "Recreate"},
            "selector": {"matchLabels": labels},
            "template": {
                "metadata": {"labels": labels, "annotations": annotations},
                "spec": {
                    "runtimeClassName": "nvidia",
                    "containers": [container],
                    "volumes": [
                        {
                            "name": "hf-cache",
                            "hostPath": {"path": HF_HOSTPATH, "type": "DirectoryOrCreate"},
                        },
                        {"name": "shm", "emptyDir": {"medium": "Memory", "sizeLimit": "16Gi"}},
                    ],
                },
            },
        },
    }
    svc = {
        "apiVersion": "v1",
        "kind": "Service",
        "metadata": {"name": NAME, "namespace": NS, "labels": labels},
        # No clusterIP field => k3s allocates dynamically (avoids the pinned .30-.34 band).
        "spec": {
            "type": "ClusterIP",
            "selector": labels,
            "ports": [{"port": PORT, "targetPort": "http", "protocol": "TCP", "name": "http"}],
        },
    }
    return {"apiVersion": "v1", "kind": "List", "items": [deploy, svc]}


def apply(spec: StagingSpec) -> tuple[bool, str]:
    """Create/replace the staging Deployment + Service. Returns (ok, message)."""
    fd, path = tempfile.mkstemp(suffix=".json")
    Path(path).write_text(json.dumps(_manifest(spec)))
    try:
        rc, out = _kubectl("apply", "-f", path)
    finally:
        Path(path).unlink(missing_ok=True)
    return rc == 0, out


def cluster_ip() -> str:
    rc, out = _kubectl("get", "svc", NAME, "-n", NS, "-o", "jsonpath={.spec.clusterIP}")
    return out.strip() if rc == 0 else ""


def base_url() -> str:
    ip = cluster_ip()
    return f"http://{ip}:{PORT}" if ip else ""


def pod_name() -> str:
    rc, out = _kubectl(
        "get", "pods", "-n", NS, "-l", _SELECTOR, "-o", "jsonpath={.items[0].metadata.name}"
    )
    return out.strip() if rc == 0 else ""


def pod_phase() -> str:
    rc, out = _kubectl(
        "get", "pods", "-n", NS, "-l", _SELECTOR, "-o", "jsonpath={.items[0].status.phase}"
    )
    return out.strip() if rc == 0 else ""


def logs(tail: int = 6000) -> str:
    pod = pod_name()
    if not pod:
        return ""
    rc, out = _kubectl("logs", "-n", NS, pod, "--tail", str(tail))
    return out if rc == 0 else ""


def wait_ready(timeout: int = 420, poll: float = 3.0) -> tuple[bool, str]:
    """Poll /health on the dynamic ClusterIP until 200 or timeout. Returns (ready, url)."""
    url = base_url()
    if not url:
        return False, ""
    deadline = time.time() + timeout
    while time.time() < deadline:
        phase = pod_phase()
        if phase in ("Failed", "Succeeded"):
            return False, url
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=5) as r:  # noqa: S310
                if r.status == 200:
                    return True, url
        except Exception:
            pass
        time.sleep(poll)
    return False, url


def teardown(timeout: int = 180) -> bool:
    """Delete the staging Deployment + Service and wait for the pod to fully go
    (unified memory released) before the next challenger loads. Idempotent."""
    _kubectl("delete", "deploy", NAME, "-n", NS, "--ignore-not-found", "--wait=false")
    _kubectl("delete", "svc", NAME, "-n", NS, "--ignore-not-found")
    rc, _ = _kubectl(
        "wait", "--for=delete", "pod", "-n", NS, "-l", _SELECTOR, f"--timeout={timeout}s"
    )
    return rc == 0


# ── vLLM boot-log memory parse (nvidia-smi reports N/A on GB10) ──────────────

_MEM_PATTERNS = {
    "model_weights_gib": re.compile(r"[Mm]odel weights take[s]?\s+([\d.]+)\s*GiB"),
    "available_kv_gib": re.compile(r"[Aa]vailable KV cache memory:\s*([\d.]+)\s*GiB"),
    "kv_cache_tokens": re.compile(r"GPU KV cache size:\s*([\d,]+)\s*tokens"),
    # log format is "Maximum concurrency for N tokens per request: 26.07x" (no "is")
    "max_concurrency": re.compile(r"Maximum concurrency for.*?:\s*([\d.]+)x"),
}


def parse_memory(log_text: str) -> dict[str, float | None]:
    """Extract the boot-time memory breakdown vLLM prints. Values are None when the
    line is absent (older/newer log format). GB10 nvidia-smi cannot report GPU mem."""
    out: dict[str, float | None] = {}
    for key, pat in _MEM_PATTERNS.items():
        m = pat.search(log_text)
        out[key] = float(m.group(1).replace(",", "")) if m else None
    return out


def log_has_fp4_nan(log_text: str) -> bool:
    """True if the CUTLASS sm_121 FP4 NaN / flashinfer FP4 error (TRT-LLM #11368) shows."""
    needles = ("flashinfer_mm_fp4", "FP4 Error", "nan", "NaN")
    lowered = log_text
    return any(n in lowered for n in ("flashinfer_mm_fp4", "FP4 Error")) or bool(
        re.search(r"\bNaN\b", lowered)
    )


# ── vLLM boot-log backend-selection parse ────────────────────────────────────

# Canonical MoE/quant backend names. The resolver picks the LAST match, so a fallback
# line ("flashinfer unavailable on sm_121, using Marlin MoE") resolves to marlin, the
# backend actually selected. deepgemm/cutlass sit first so the accepted A/B values
# (marlin, flashinfer, triton) win when a fallback line names two.
_BACKEND_NAMES = ("deepgemm", "cutlass", "flashinfer", "triton", "marlin")


_SELECTED_RE = re.compile(r"[Uu]sing '([A-Za-z0-9_]+)'[^']*\bMoE backend")


def _selected_backend(lines: list[str]) -> str | None:
    """The backend name a set of log lines resolves to. vLLM 0.25.x's selection line
    ("Using 'X' NvFp4 MoE backend out of potential backends: [...]") names EVERY
    candidate, so substring scanning resolves any such line to whichever name sits last
    in _BACKEND_NAMES regardless of the actual selection. Prefer the quoted selected
    token; fall back to last-substring-wins for older or free-form lines."""
    found: str | None = None
    for line in lines:
        m = _SELECTED_RE.search(line)
        if m:
            token = m.group(1).lower()
            for name in _BACKEND_NAMES:
                if name in token:
                    found = name
                    break
            continue
        low = line.lower()
        for name in _BACKEND_NAMES:
            if name in low:
                found = name
    return found


def parse_backends(log_text: str) -> dict[str, object]:
    """Extract vLLM's backend-selection evidence from the boot log.

    Returns ``{"moe_backend": <normalized name or None>, "evidence": [raw lines]}``.
    vLLM 0.25.x logs the fused-MoE method plus the linear/quant/attention kernel it
    picks; ``--moe-backend`` forces one, but a build lacking the sm_121 tcgen05 tensor
    cores can SILENTLY fall back (e.g. flashinfer -> marlin), which invalidates a backend
    A/B. Match generously and return the raw lines so a caller can assert the selection
    against its accepted backend and keep the evidence in the report."""
    moe_lines: list[str] = []
    kernel_lines: list[str] = []
    for raw in log_text.splitlines():
        line = raw.strip()
        low = line.lower()
        if not any(k in low for k in ("moe", "backend", "kernel", "quant", "linear")):
            continue
        if "moe" in low and any(
            k in low for k in ("backend", "kernel", "method", "using", "expert")
        ):
            moe_lines.append(line)
        elif ("using" in low and "backend" in low) or (
            ("linear" in low or "quant" in low)
            and any(k in low for k in ("method", "kernel", "backend"))
        ):
            kernel_lines.append(line)
    moe_backend = _selected_backend(moe_lines) or _selected_backend(kernel_lines)
    return {"moe_backend": moe_backend, "evidence": moe_lines + kernel_lines}
