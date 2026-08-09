"""Unit tests for the spike staging cleanup in autosre/dedicated.py: record_spike_staging
records the throwaway Deployment/Service in the latch, and down() (plus the spike branch
of reconcile()) deletes and drains that staging BEFORE the Helm production restore, so a
reboot/reconcile never puts two model servers on the GPU. FakeRunner, no live cluster.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from autosre import dedicated

if TYPE_CHECKING:
    from pathlib import Path

_STAGING = {
    "namespace": "autosre",
    "deployment": "spike-vllm",
    "service": "spike-vllm",
    "selector": "app=spike-vllm",
}


@pytest.fixture(autouse=True)
def _isolate_latch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dedicated, "_latch_path", lambda: tmp_path / "dedicated-mode.json")
    monkeypatch.setattr(dedicated, "_proxy_url", lambda: "http://fake:8011")
    monkeypatch.setattr(dedicated, "_autoswe_chart_dir", lambda: None)


class FakeRunner:
    """Models whether a staging pod is running (staging_pods) so the present-check gate
    is exercised; records every call so ordering can be asserted."""

    def __init__(
        self,
        *,
        staging_pods: tuple[str, ...] = (),
        helm_rc: int = 0,
        wait_rc: int = 0,
        scribe: dict[str, int] | None = None,
    ) -> None:
        self.calls: list[tuple] = []
        self.staging_pods = list(staging_pods)
        self.helm_rc = helm_rc
        self.wait_rc = wait_rc
        self.scribe = scribe if scribe is not None else {"meeting-scribe-tts": 1}

    def kubectl(self, *args: str) -> tuple[int, str]:
        self.calls.append(("kubectl", *args))
        a = " ".join(args)
        if "get" in args and "pods" in args and dedicated._SPIKE_STAGING_SELECTOR in args:
            return 0, " ".join(self.staging_pods)
        if a.startswith("wait --for=delete") and dedicated._SPIKE_STAGING_SELECTOR in args:
            return self.wait_rc, ("" if self.wait_rc == 0 else "timed out")
        if a.startswith("wait --for=delete"):
            return 0, ""
        if "rollout" in a and "status" in a:
            return 0, ""
        if "meeting-scribe" in a and "jsonpath" in a and "metadata.name" in a:
            return 0, "\n".join(f"{k}={v}" for k, v in self.scribe.items())
        if "containers[0].image" in a:
            return 0, "vllm@sha256:dead"
        if "spec.replicas" in a:
            return 0, "1"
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


def _flat(runner: FakeRunner) -> list[str]:
    return [" ".join(str(x) for x in c) for c in runner.calls]


def _idx(flat: list[str], predicate) -> int:  # type: ignore[no-untyped-def]
    return next(i for i, line in enumerate(flat) if predicate(line))


# -- record_spike_staging --------------------------------------------------


def test_record_spike_staging_preserves_snapshot() -> None:
    dedicated.write_latch(
        dedicated.Latch(
            mode="spike", phase="done", snapshot={"scribe_replicas": {"meeting-scribe-tts": 2}}
        )
    )
    dedicated.record_spike_staging(_STAGING)
    latch = dedicated.read_latch()
    assert latch.mode == "spike" and latch.phase == "done"
    # the restore target survives, the staging targets are recorded alongside it
    assert latch.snapshot["scribe_replicas"] == {"meeting-scribe-tts": 2}
    assert latch.snapshot["spike_staging"]["deployment"] == "spike-vllm"
    assert latch.snapshot["spike_staging"]["selector"] == "app=spike-vllm"


# -- down(): delete staging + drain BEFORE the Helm restore ----------------


def test_down_deletes_staging_before_helm_restore() -> None:
    dedicated.write_latch(
        dedicated.Latch(
            mode="spike",
            phase="done",
            snapshot={"scribe_replicas": {"meeting-scribe-tts": 1}, "spike_staging": _STAGING},
        )
    )
    r = FakeRunner(staging_pods=("spike-vllm-abc",))
    res = dedicated.down(r)
    assert res["ok"] and res["mode"] == "shared"
    flat = _flat(r)
    del_i = _idx(flat, lambda s: s.startswith("kubectl delete deploy spike-vllm"))
    wait_i = _idx(flat, lambda s: "wait --for=delete" in s and "app=spike-vllm" in s)
    helm_i = _idx(flat, lambda s: s.startswith("helm"))
    assert del_i < helm_i, "staging deleted before the Helm production restore"
    assert wait_i < helm_i, "staging drained before the Helm production restore"


def test_down_staging_absent_is_idempotent() -> None:
    dedicated.write_latch(
        dedicated.Latch(
            mode="spike", phase="done", snapshot={"scribe_replicas": {"meeting-scribe-tts": 1}}
        )
    )
    r = FakeRunner(staging_pods=())  # nothing running
    res = dedicated.down(r)
    assert res["ok"] and res["mode"] == "shared"
    # deletes are attempted (ignore-not-found) but NO wait on an absent selector
    waits = [c for c in r.calls if "wait" in c and dedicated._SPIKE_STAGING_SELECTOR in c]
    assert waits == []
    assert any(c[0] == "helm" for c in r.calls)


def test_down_staging_drain_failure_is_resumable() -> None:
    dedicated.write_latch(
        dedicated.Latch(
            mode="spike",
            phase="done",
            snapshot={"scribe_replicas": {"meeting-scribe-tts": 1}, "spike_staging": _STAGING},
        )
    )
    r = FakeRunner(staging_pods=("spike-vllm-abc",), wait_rc=1)
    res = dedicated.down(r)
    assert not res["ok"] and res["phase"] == "spike_staging_drain" and res["resumable"] is True
    # production is NOT restored onto a GPU the challenger still holds
    assert not any(c[0] == "helm" for c in r.calls)
    # latch stays resumable (down:start) so a re-run / boot reconcile retries
    assert dedicated.read_latch().phase == "down:start"


# -- reconcile() spike branch inherits the same cleanup --------------------


def test_reconcile_spike_deletes_staging_before_helm() -> None:
    dedicated.write_latch(
        dedicated.Latch(
            mode="spike",
            phase="done",
            snapshot={"scribe_replicas": {"meeting-scribe-tts": 1}, "spike_staging": _STAGING},
        )
    )
    r = FakeRunner(staging_pods=("spike-vllm-xyz",))
    res = dedicated.reconcile(r)
    assert res["ok"] and res["mode"] == "shared"
    flat = _flat(r)
    del_i = _idx(flat, lambda s: s.startswith("kubectl delete deploy spike-vllm"))
    helm_i = _idx(flat, lambda s: s.startswith("helm"))
    assert del_i < helm_i


def test_non_spike_down_still_idempotent_over_staging() -> None:
    # A dedicated restore with no staging recorded must not spuriously wait: the
    # defensive cleanup finds no staging pod and skips the drain.
    dedicated.write_latch(
        dedicated.Latch(
            mode="dedicated", phase="done", snapshot={"scribe_replicas": {"meeting-scribe-tts": 1}}
        )
    )
    r = FakeRunner(staging_pods=())
    res = dedicated.down(r)
    assert res["ok"] and res["mode"] == "shared"
    waits = [c for c in r.calls if "wait" in c and dedicated._SPIKE_STAGING_SELECTOR in c]
    assert waits == []
