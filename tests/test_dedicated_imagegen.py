"""Unit tests for the IMAGEGEN vacate path in autosre/dedicated.py, using a
FakeRunner so no live cluster is touched. Covers: shared -> imagegen, the
shared-baseline precondition, the transaction phases + failure-atomicity, crash
resume, the imagegen -> shared restore, and boot reconcile of the tri-state latch.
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
    # Hermetic: don't let a real /data autoswe chart route orchestrator reconcile
    # through helm (the label-scoped kubectl fallback keeps these assertions stable).
    monkeypatch.setattr(dedicated, "_autoswe_chart_dir", lambda: None)


class FakeRunner:
    """Records calls; answers the read-only kubectl queries dedicated.py issues.

    `scale_rc` lets a test fail a specific scale (scribe vs vllm) to exercise
    failure-atomicity; `wait_rc` fails the vLLM drain gate.
    """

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
        if "scale" in args and dedicated._SCRIBE_NS in args:
            return self.scale_scribe_rc, (
                "" if self.scale_scribe_rc == 0 else "scribe scale failed"
            )
        if "scale" in args and dedicated._VLLM_DEPLOY in args:
            return self.scale_vllm_rc, ("" if self.scale_vllm_rc == 0 else "vllm scale failed")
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


def _scaled(runner: FakeRunner, ns: str) -> bool:
    return any(
        c[0] == "kubectl" and "scale" in c and ns in c and "--replicas=0" in c for c in runner.calls
    )


# -- up_imagegen -----------------------------------------------------------


def test_imagegen_up_happy_path() -> None:
    r = FakeRunner(scribe={"meeting-scribe-tts": 2, "meeting-scribe-pyannote": 1})
    res = dedicated.up_imagegen(r)
    assert res["ok"] and res["mode"] == "imagegen"
    # both scribe AND vllm scaled to 0, then the vLLM-drain wait gate
    assert _scaled(r, dedicated._SCRIBE_NS)
    assert _scaled(r, dedicated._AUTOSRE_NS)
    assert any(c[0] == "kubectl" and "wait" in c and "--for=delete" in c for c in r.calls)
    latch = dedicated.read_latch()
    assert latch.mode == "imagegen" and latch.phase == "done"
    # snapshot records the ORIGINAL scribe replicas for a faithful restore
    assert latch.snapshot["scribe_replicas"] == {
        "meeting-scribe-tts": 2,
        "meeting-scribe-pyannote": 1,
    }
    assert latch.snapshot["vllm_replicas"] == 1


def test_imagegen_up_idempotent_noop() -> None:
    dedicated.write_latch(dedicated.Latch(mode="imagegen", phase="done"))
    r = FakeRunner()
    res = dedicated.up_imagegen(r)
    assert res.get("noop") and res["mode"] == "imagegen"
    assert r.calls == []


def test_imagegen_up_refuses_from_dedicated() -> None:
    dedicated.write_latch(dedicated.Latch(mode="dedicated", phase="done"))
    r = FakeRunner()
    res = dedicated.up_imagegen(r)
    assert not res["ok"] and res["phase"] == "precondition"
    # no mutation - the box stays in coding mode until the operator runs `down`
    assert all(c[0] != "helm" for c in r.calls)
    assert dedicated.read_latch().mode == "dedicated"


def test_imagegen_up_scribe_scale_failure_atomic() -> None:
    r = FakeRunner(scale_scribe_rc=1)
    res = dedicated.up_imagegen(r)
    assert not res["ok"] and res["phase"] == "scale_scribe_down"
    assert dedicated.read_latch().phase == "ig-up:start"


def test_imagegen_up_vllm_scale_failure_atomic() -> None:
    r = FakeRunner(scale_vllm_rc=1)
    res = dedicated.up_imagegen(r)
    assert not res["ok"] and res["phase"] == "scale_vllm_down"
    # scribe already down, latch left recoverable at the prior phase
    assert dedicated.read_latch().phase == "ig-up:scribe_down"


def test_imagegen_up_drain_failure_does_not_flip_latch() -> None:
    r = FakeRunner(wait_rc=1)  # a GPU tenant pod never deletes
    res = dedicated.up_imagegen(r)
    assert not res["ok"] and res["phase"] == "drain"
    latch = dedicated.read_latch()
    assert latch.mode != "imagegen"
    assert latch.phase == "ig-up:vllm_down"


def test_imagegen_up_waits_for_both_vllm_and_scribe_drain() -> None:
    # The OOM-safety gate must wait for BOTH the vLLM pod AND the scribe pods to
    # delete before declaring imagegen (overlapping GPU tenants OOM the 128 GB box).
    r = FakeRunner()
    res = dedicated.up_imagegen(r)
    assert res["ok"]
    waits = [c for c in r.calls if c[0] == "kubectl" and "wait" in c and "--for=delete" in c]
    assert any(dedicated._AUTOSRE_NS in c for c in waits), "must wait for vLLM drain"
    assert any(dedicated._SCRIBE_NS in c for c in waits), "must wait for scribe drain"


def test_imagegen_up_resume_reuses_snapshot() -> None:
    # Crashed mid-vacate with scribe already at 0; the latch holds the GOOD
    # snapshot (scribe was 3). Resume must REUSE it, not re-snapshot the now-zero.
    dedicated.write_latch(
        dedicated.Latch(
            mode="shared",
            phase="ig-up:scribe_down",
            snapshot={"scribe_replicas": {"meeting-scribe-tts": 3}, "vllm_replicas": 1},
        )
    )
    r = FakeRunner(scribe={"meeting-scribe-tts": 0})  # live scribe now 0
    res = dedicated.up_imagegen(r)
    assert res["ok"] and res["mode"] == "imagegen"
    assert dedicated.read_latch().snapshot["scribe_replicas"] == {"meeting-scribe-tts": 3}


def test_imagegen_up_dry_run_no_mutation() -> None:
    r = FakeRunner()
    res = dedicated.up_imagegen(r, dry_run=True)
    assert res["dry_run"] and res["plan"] == ["scale_scribe_down", "scale_vllm_down"]
    assert all(c[0] not in ("helm", "systemctl") for c in r.calls)


# -- down (imagegen -> shared) ---------------------------------------------


def test_down_restores_from_imagegen() -> None:
    dedicated.write_latch(
        dedicated.Latch(
            mode="imagegen",
            phase="done",
            snapshot={"scribe_replicas": {"meeting-scribe-tts": 2}, "vllm_replicas": 1},
        )
    )
    r = FakeRunner()
    res = dedicated.down(r)
    assert res["ok"] and res["mode"] == "shared"
    # autoswe stopped first, then the base helm upgrade brings vLLM back, then scribe
    verbs = [c[0] for c in r.calls]
    assert verbs.index("systemctl") < verbs.index("helm")
    assert any(c[0] == "kubectl" and "scale" in c and "--replicas=2" in c for c in r.calls)
    assert dedicated.read_latch().mode == "shared"


def test_down_from_mid_imagegen_up_records_imagegen_source() -> None:
    # Orchestrator rollback: down() called against a crashed ig-up: latch (mode
    # still "shared"). It must infer imagegen as the source mode, not dedicated.
    dedicated.write_latch(
        dedicated.Latch(
            mode="shared",
            phase="ig-up:scribe_down",
            snapshot={"scribe_replicas": {"meeting-scribe-tts": 1}, "vllm_replicas": 1},
        )
    )
    r = FakeRunner()
    res = dedicated.down(r)
    assert res["ok"] and res["mode"] == "shared"


# -- reconcile (boot, tri-state) -------------------------------------------


def test_reconcile_imagegen_terminal_reasserts() -> None:
    dedicated.write_latch(dedicated.Latch(mode="imagegen", phase="done"))
    r = FakeRunner()
    res = dedicated.reconcile(r)
    assert res.get("noop") and res["mode"] == "imagegen"


def test_reconcile_mid_imagegen_up_resumes_imagegen_not_coding() -> None:
    dedicated.write_latch(
        dedicated.Latch(
            mode="shared",
            phase="ig-up:scribe_down",
            snapshot={"scribe_replicas": {"meeting-scribe-tts": 1}, "vllm_replicas": 1},
        )
    )
    r = FakeRunner()
    res = dedicated.reconcile(r)
    # resumes the vacate to completion (imagegen), never a coding helm upgrade
    assert res["ok"] and res["mode"] == "imagegen"
    assert all("values-coding" not in str(x) for c in r.calls for x in c)
