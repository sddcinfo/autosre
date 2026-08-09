"""k3s lifecycle helpers for ``autosre start`` / ``stop`` / ``status``.

The stack is k3s-only. vLLM runs as the ``autosre-vllm-local`` Deployment.
``start`` scales it to 1 and waits for the rollout; ``stop`` scales it to 0 and
waits for the pod to be gone (so "GPU freed" is a real promise). Both respect
the dedicated-mode GPU latch: in ``imagegen`` mode (or its in-flight ``ig-up:``
vacate phases) vLLM is intentionally at 0 so SwarmUI gets the whole GB10, and
``start`` must refuse rather than fight the latch.

All cluster calls go through ``dedicated.Runner`` (privileged kubectl via
``k3s_cmd``), so the same fake-Runner test seam covers this module.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import httpx

from .config import get_codex_url, get_proxy_url, get_vllm_url
from .dedicated import (
    _VLLM_DEPLOY,
    _VLLM_SELECTOR,
    LiveRunner,
    Runner,
    _vllm_replicas,
    read_latch,
)

if TYPE_CHECKING:
    from collections.abc import Callable

_AUTOSRE_NS = "autosre"


def live_runner() -> Runner:
    """The real privileged-kubectl runner."""
    return LiveRunner()


def imagegen_block_reason() -> str | None:
    """Return a refusal message if the GPU latch has vacated vLLM, else None.

    ``imagegen`` mode (and its in-flight ``ig-up:`` vacate phases) parks vLLM at
    0 replicas to hand the GB10 to SwarmUI. ``spike`` mode (and its ``sp-up:`` /
    ``sp-promote:`` phases) vacates vLLM for a benchmark challenger. ``shared`` and
    ``dedicated`` modes both keep vLLM resident, so ``start`` proceeds normally there.
    """
    latch = read_latch()
    if latch.mode == "imagegen" or latch.phase.startswith("ig-up:"):
        return (
            "autosre vLLM is vacated for imagegen mode (the GPU is held by SwarmUI). "
            "Run `autosre dedicated down` to restore the coding stack first."
        )
    if (
        latch.mode == "spike"
        or latch.phase.startswith("sp-up:")
        or latch.phase.startswith("sp-promote:")
    ):
        return (
            "autosre vLLM is vacated for a benchmark spike (the GPU is held by a staging "
            "challenger). Run `autosre dedicated down` to restore the coding stack first."
        )
    if latch.mode == "aidp" or latch.phase.startswith("aidp-up:"):
        return (
            "autosre vLLM is reprofiled for the AI Data Platform demo (util 0.40, 64k "
            "context, data stack co-resident). Run `sddc k3s mode coder` to restore the "
            "shared coding stack first."
        )
    return None


def namespace_missing(runner: Runner) -> bool:
    """True if the ``autosre`` namespace / vLLM deployment is not deployed yet."""
    rc, _ = runner.kubectl("get", "deploy", _VLLM_DEPLOY, "-n", _AUTOSRE_NS, "-o", "name")
    return rc != 0


def vllm_replicas(runner: Runner) -> int:
    """Current spec replica count of the vLLM deployment."""
    return _vllm_replicas(runner)


def scale_vllm(runner: Runner, replicas: int) -> tuple[int, str]:
    """Scale the vLLM deployment to ``replicas``."""
    return runner.kubectl(
        "scale", "deploy", _VLLM_DEPLOY, "-n", _AUTOSRE_NS, f"--replicas={replicas}"
    )


def wait_rollout(
    runner: Runner, timeout: int = 600, sleep: Callable[[float], None] = time.sleep
) -> bool:
    """Poll until the vLLM deployment reports at least one ready replica.

    Polls ``status.readyReplicas`` with short kubectl calls rather than a single
    blocking ``kubectl rollout status``: the privileged runner caps each call at
    ~120s, but a cold vLLM takes minutes to load its weights, so one long call
    would always be killed before the pod is Ready.
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        rc, out = runner.kubectl(
            "get",
            "deploy",
            _VLLM_DEPLOY,
            "-n",
            _AUTOSRE_NS,
            "-o",
            "jsonpath={.status.readyReplicas}",
        )
        if rc == 0 and out.strip().isdigit() and int(out.strip()) >= 1:
            return True
        sleep(3.0)
    return False


def wait_pod_gone(
    runner: Runner, timeout: int = 120, sleep: Callable[[float], None] = time.sleep
) -> bool:
    """Poll until no vLLM pod remains (the scale-to-0 promise: GPU freed)."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        rc, out = runner.kubectl(
            "get", "pods", "-n", _AUTOSRE_NS, "-l", _VLLM_SELECTOR, "-o", "name"
        )
        if rc == 0 and not out.strip():
            return True
        sleep(2.0)
    return False


def warmup_vllm(timeout: int = 120) -> bool:
    """Send one real inference request so the first user turn isn't cold.

    Health only proves the container started; it does not compile CUDA kernels.
    We discover the served model id from ``/v1/models`` and drive a 1-token
    chat completion through the real path.
    """
    base = get_vllm_url()
    try:
        with httpx.Client(timeout=10) as client:
            r = client.get(f"{base}/v1/models")
            if r.status_code != 200:
                return False
            data = r.json().get("data") or []
            if not data:
                return False
            model_id = str(data[0].get("id"))
        with httpx.Client(timeout=timeout) as client:
            resp = client.post(
                f"{base}/v1/chat/completions",
                json={
                    "model": model_id,
                    "messages": [{"role": "user", "content": "ok"}],
                    "max_tokens": 1,
                },
            )
            return resp.status_code == 200
    except Exception:
        return False


def ensure_vllm_up(warmup: bool = True) -> tuple[bool, str]:
    """Scale vLLM up and wait for Ready (the programmatic ``--auto-start`` path).

    Returns ``(ok, message)``. Refuses while the GPU is vacated for imagegen.
    """
    block = imagegen_block_reason()
    if block:
        return False, block
    runner = live_runner()
    if namespace_missing(runner):
        return False, "autosre stack not deployed; run 'autosre k3s up' first"
    rc, out = scale_vllm(runner, 1)
    if rc != 0:
        return False, f"scale failed: {out[:200]}"
    if not wait_rollout(runner):
        return False, "vLLM rollout did not become Ready"
    if warmup:
        warmup_vllm()
    return True, "ok"


def pinned_endpoint_health() -> dict[str, bool]:
    """Probe the three pinned autosre endpoints (vLLM, proxy, codex-proxy)."""
    endpoints = {
        "autosre-vllm-local": f"{get_vllm_url()}/v1/models",
        "autosre-proxy": f"{get_proxy_url()}/health",
        "autosre-codex-proxy": f"{get_codex_url()}/health",
    }
    out: dict[str, bool] = {}
    for name, url in endpoints.items():
        try:
            with httpx.Client(timeout=5) as client:
                out[name] = client.get(url).status_code == 200
        except Exception:
            out[name] = False
    return out
