"""Unit tests for the SPIKE vacate/promote path in autosre/dedicated.py, using a
FakeRunner so no live cluster is touched. Covers: shared -> spike vacate, the
shared-baseline precondition, transaction-phase failure-atomicity, the reject restore
(down -> FP8), promote_spike overrides, and the crash/reboot reconcile that RESTORES
shared FP8 (the spike is transient, never re-vacated).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from autosre import dedicated

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(autouse=True)
def _isolate_latch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dedicated, "_latch_path", lambda: tmp_path / "dedicated-mode.json")
    monkeypatch.setattr(dedicated, "_proxy_url", lambda: "http://fake:8011")
    monkeypatch.setattr(dedicated, "_autoswe_chart_dir", lambda: None)


class FakeRunner:
    def __init__(
        self,
        *,
        scale_scribe_rc: int = 0,
        scale_vllm_rc: int = 0,
        wait_rc: int = 0,
        helm_rc: int = 0,
        scribe: dict[str, int] | None = None,
        vllm_replicas: str = "1",
    ) -> None:
        self.calls: list[tuple] = []
        self.scale_scribe_rc = scale_scribe_rc
        self.scale_vllm_rc = scale_vllm_rc
        self.wait_rc = wait_rc
        self.helm_rc = helm_rc
        self.scribe = scribe if scribe is not None else {"meeting-scribe-tts": 1}
        self.vllm_replicas = vllm_replicas

    def kubectl(self, *args: str) -> tuple[int, str]:
        self.calls.append(("kubectl", *args))
        a = " ".join(args)
        if a.startswith("wait --for=delete"):
            return self.wait_rc, ("" if self.wait_rc == 0 else "timed out")
        if a.startswith("rollout status"):
            return 0, ""
        if "scale" in args and dedicated._SCRIBE_NS in args:
            return self.scale_scribe_rc, ("" if self.scale_scribe_rc == 0 else "scribe failed")
        if "scale" in args and dedicated._VLLM_DEPLOY in args:
            return self.scale_vllm_rc, ("" if self.scale_vllm_rc == 0 else "vllm failed")
        if "meeting-scribe" in a and "jsonpath" in a and "metadata.name" in a:
            return 0, "\n".join(f"{k}={v}" for k, v in self.scribe.items())
        if "spec.replicas" in a:
            return 0, self.vllm_replicas
        if "containers[0].image" in a:
            return 0, "vllm@sha256:dead"
        return 0, ""

    def helm(self, *args: str) -> tuple[int, str]:
        self.calls.append(("helm", *args))
        return self.helm_rc, ("" if self.helm_rc == 0 else "helm failed")

    def systemctl(self, *args: str) -> tuple[int, str]:
        self.calls.append(("systemctl", *args))
        return 0, ""

    def http_ok(self, url: str) -> bool:
        self.calls.append(("http", url))
        return True


def _scaled_zero(runner: FakeRunner, ns: str) -> bool:
    return any(
        c[0] == "kubectl" and "scale" in c and ns in c and "--replicas=0" in c for c in runner.calls
    )


# -- up_spike --------------------------------------------------------------


def test_spike_up_happy_path() -> None:
    r = FakeRunner(scribe={"meeting-scribe-tts": 2, "meeting-scribe-pyannote": 1})
    res = dedicated.up_spike(r)
    assert res["ok"] and res["mode"] == "spike"
    assert _scaled_zero(r, dedicated._SCRIBE_NS)
    assert _scaled_zero(r, dedicated._AUTOSRE_NS)
    waits = [c for c in r.calls if c[0] == "kubectl" and "wait" in c and "--for=delete" in c]
    assert any(dedicated._AUTOSRE_NS in c for c in waits)
    assert any(dedicated._SCRIBE_NS in c for c in waits)
    latch = dedicated.read_latch()
    assert latch.mode == "spike" and latch.phase == "done"
    assert latch.snapshot["scribe_replicas"] == {
        "meeting-scribe-tts": 2,
        "meeting-scribe-pyannote": 1,
    }


def test_spike_up_idempotent_noop() -> None:
    dedicated.write_latch(dedicated.Latch(mode="spike", phase="done"))
    r = FakeRunner()
    assert dedicated.up_spike(r).get("noop")
    assert r.calls == []


def test_spike_up_refuses_from_dedicated() -> None:
    dedicated.write_latch(dedicated.Latch(mode="dedicated", phase="done"))
    r = FakeRunner()
    res = dedicated.up_spike(r)
    assert not res["ok"] and res["phase"] == "precondition"
    assert dedicated.read_latch().mode == "dedicated"


def test_spike_up_vllm_scale_failure_atomic() -> None:
    r = FakeRunner(scale_vllm_rc=1)
    res = dedicated.up_spike(r)
    assert not res["ok"] and res["phase"] == "scale_vllm_down"
    assert dedicated.read_latch().phase == "sp-up:scribe_down"


def test_spike_up_drain_failure_does_not_flip_latch() -> None:
    r = FakeRunner(wait_rc=1)
    res = dedicated.up_spike(r)
    assert not res["ok"] and res["phase"] == "drain"
    latch = dedicated.read_latch()
    assert latch.mode != "spike" and latch.phase == "sp-up:vllm_down"


# -- reject restore (down -> FP8) ------------------------------------------


def test_down_restores_from_spike() -> None:
    dedicated.write_latch(
        dedicated.Latch(
            mode="spike",
            phase="done",
            snapshot={"scribe_replicas": {"meeting-scribe-tts": 2}, "vllm_replicas": 1},
        )
    )
    r = FakeRunner()
    res = dedicated.down(r)
    assert res["ok"] and res["mode"] == "shared"
    # base helm upgrade (FP8) + scribe restored to 2
    assert any(c[0] == "helm" and "upgrade" in c for c in r.calls)
    assert any(c[0] == "kubectl" and "scale" in c and "--replicas=2" in c for c in r.calls)
    assert dedicated.read_latch().mode == "shared"


# -- promote_spike (NVFP4 win) ---------------------------------------------


def test_promote_spike_overrides_and_restores_scribe() -> None:
    dedicated.write_latch(
        dedicated.Latch(
            mode="spike",
            phase="done",
            snapshot={"scribe_replicas": {"meeting-scribe-tts": 1}, "vllm_replicas": 1},
        )
    )
    r = FakeRunner()
    res = dedicated.promote_spike(
        r,
        image_tag="v0.24.0-aarch64-cu129-ubuntu2404",
        model_id="nvidia/Qwen3.6-35B-A3B-NVFP4",
        gpu_mem_util="0.68",
        quantization="",
        extra_env={"VLLM_USE_DEEP_GEMM": "0"},
    )
    assert res["ok"] and res.get("promoted")
    helm = next(c for c in r.calls if c[0] == "helm" and "upgrade" in c)
    flat = list(helm)
    # extra env merged into vllm.env as a string set (needed on the 0.24.0 image)
    assert "vllm.env.VLLM_USE_DEEP_GEMM=0" in flat
    # digest cleared so the tag is used; NVFP4 model + omitted quant + retuned util
    assert "images.vllm.digest=" in flat
    assert "images.vllm.tag=v0.24.0-aarch64-cu129-ubuntu2404" in flat
    assert "vllm.model.id=nvidia/Qwen3.6-35B-A3B-NVFP4" in flat
    assert "vllm.model.quantization=" in flat
    assert "vllm.model.gpuMemoryUtilization=0.68" in flat
    # keeps the base-values controls: preempt patch is streamed in
    assert any(str(x).startswith("vllm.preempt.patchPy=") for x in flat)
    # scribe restored + latch back to shared
    assert any(c[0] == "kubectl" and "scale" in c and "--replicas=1" in c for c in r.calls)
    assert dedicated.read_latch().mode == "shared"


# -- reconcile: spike is transient -> restore FP8 --------------------------


def test_reconcile_spike_terminal_restores_shared() -> None:
    dedicated.write_latch(
        dedicated.Latch(
            mode="spike",
            phase="done",
            snapshot={"scribe_replicas": {"meeting-scribe-tts": 1}, "vllm_replicas": 1},
        )
    )
    r = FakeRunner()
    res = dedicated.reconcile(r)
    assert res["ok"] and res["mode"] == "shared"
    # restores (base helm), never re-vacates (no fresh scale-to-0)
    assert any(c[0] == "helm" and "upgrade" in c for c in r.calls)
    assert not _scaled_zero(r, dedicated._AUTOSRE_NS)


def test_reconcile_mid_spike_up_restores_shared() -> None:
    dedicated.write_latch(
        dedicated.Latch(
            mode="shared",
            phase="sp-up:vllm_down",
            snapshot={"scribe_replicas": {"meeting-scribe-tts": 1}, "vllm_replicas": 1},
        )
    )
    r = FakeRunner()
    res = dedicated.reconcile(r)
    assert res["ok"] and res["mode"] == "shared"
    assert any(c[0] == "helm" and "upgrade" in c for c in r.calls)
