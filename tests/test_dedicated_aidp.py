"""Unit tests for the aidp-mode switch (autosre/dedicated_aidp.py) with a
FakeRunner, no live cluster. Covers the latch transaction, the clone-coherence
guard, the activation marker fail-closed path, and the down()/reconcile()
integration (aidp parks BEFORE the base helm restore; aidp is transient at boot).
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from autosre import dedicated, dedicated_aidp

_REPO = Path(__file__).resolve().parents[1]
_BASE_VALUES = yaml.safe_load((_REPO / "helm" / "autosre" / "values.yaml").read_text())
_CHART_IMG = _BASE_VALUES["images"]["vllm"]
_CHART_IMAGE = f"{_CHART_IMG['repository']}:{_CHART_IMG['tag']}"
_CHART_MODEL = _BASE_VALUES["vllm"]["model"]["id"]


@pytest.fixture(autouse=True)
def _isolate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dedicated, "_latch_path", lambda: tmp_path / "dedicated-mode.json")
    monkeypatch.setattr(dedicated_aidp, "_proxy_url", lambda: "http://fake:8011")
    monkeypatch.setattr(dedicated, "_autoswe_chart_dir", lambda: None)
    monkeypatch.setattr(dedicated_aidp, "write_active_marker", lambda: (True, ""))
    monkeypatch.setattr(dedicated_aidp, "remove_active_marker", lambda: (True, ""))


class FakeRunner:
    """Answers the kubectl shapes up_aidp/teardown use; records every call."""

    def __init__(
        self,
        *,
        helm_rc: int = 0,
        http: bool = True,
        image: str = _CHART_IMAGE,
        args_json: str = f'["{_CHART_MODEL}","--host","0.0.0.0"]',
        scribe: dict[str, int] | None = None,
        kubectl_fail_substr: str | None = None,
    ) -> None:
        self.calls: list[tuple] = []
        self.helm_rc = helm_rc
        self.http = http
        self.image = image
        self.args_json = args_json
        self.scribe = scribe if scribe is not None else {"meeting-scribe-tts": 1}
        self.kubectl_fail_substr = kubectl_fail_substr

    def kubectl(self, *args: str) -> tuple[int, str]:
        self.calls.append(("kubectl", *args))
        a = " ".join(args)
        if self.kubectl_fail_substr and self.kubectl_fail_substr in a:
            return 1, "simulated kubectl failure"
        if "rollout" in a and "status" in a:
            return 0, ""
        if "meeting-scribe" in a and "jsonpath" in a and "metadata.name" in a:
            return 0, "\n".join(f"{k}={v}" for k, v in self.scribe.items())
        if "containers[0].image" in a:
            return 0, self.image
        if "containers[0].args" in a:
            return 0, self.args_json
        return 0, ""

    def helm(self, *args: str) -> tuple[int, str]:
        self.calls.append(("helm", *args))
        return self.helm_rc, ("" if self.helm_rc == 0 else "helm failed")

    def systemctl(self, *args: str) -> tuple[int, str]:
        self.calls.append(("systemctl", *args))
        return 0, ""

    def http_ok(self, url: str) -> bool:
        self.calls.append(("http", url))
        return self.http


def test_up_aidp_happy_path() -> None:
    r = FakeRunner()
    res = dedicated_aidp.up_aidp(r)
    assert res["ok"] and res["mode"] == "aidp"
    latch = dedicated.read_latch()
    assert latch.mode == "aidp" and latch.phase == "done"
    joined = [" ".join(str(p) for p in c) for c in r.calls]
    scale_i = next(i for i, c in enumerate(joined) if "scale deploy -n meeting-scribe" in c)
    wait_i = next(i for i, c in enumerate(joined) if "--for=delete" in c and "meeting-scribe" in c)
    helm_i = next(
        i for i, c in enumerate(joined) if c.startswith("helm") and "values-aidp.yaml" in c
    )
    assert scale_i < wait_i < helm_i


def test_up_aidp_noop_when_already_aidp() -> None:
    dedicated.write_latch(dedicated.Latch(mode="aidp", phase="done"))
    r = FakeRunner()
    res = dedicated_aidp.up_aidp(r)
    assert res["ok"] and res.get("noop") is True
    assert r.calls == []


def test_up_aidp_refuses_from_dedicated() -> None:
    dedicated.write_latch(dedicated.Latch(mode="dedicated", phase="done"))
    res = dedicated_aidp.up_aidp(FakeRunner())
    assert not res["ok"] and res["phase"] == "precondition"


def test_up_aidp_refuses_on_stale_clone() -> None:
    r = FakeRunner(image="vllm/vllm-openai:v0.22.0-old")
    res = dedicated_aidp.up_aidp(r)
    assert not res["ok"] and res["phase"] == "clone_coherence"
    assert "stale" in res["error"]
    # refusal happens before any mutation
    assert not any(c[0] == "helm" for c in r.calls)
    assert dedicated.read_latch().mode == "shared"


def test_up_aidp_marker_failure_is_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dedicated_aidp, "write_active_marker", lambda: (False, "sudo denied"))
    res = dedicated_aidp.up_aidp(FakeRunner())
    assert not res["ok"] and res["phase"] == "marker" and res["resumable"]


def test_down_parks_aidp_before_helm_restore(monkeypatch: pytest.MonkeyPatch) -> None:
    dedicated.write_latch(
        dedicated.Latch(
            mode="aidp", phase="done", snapshot={"scribe_replicas": {"meeting-scribe-tts": 1}}
        )
    )
    order: list[str] = []
    r = FakeRunner()
    real_helm = r.helm

    def helm_spy(*args: str) -> tuple[int, str]:
        order.append("helm")
        return real_helm(*args)

    r.helm = helm_spy  # type: ignore[method-assign]
    monkeypatch.setattr(
        dedicated_aidp,
        "teardown_aidp_stack",
        lambda runner: (order.append("teardown"), (True, "parked"))[1],
    )
    res = dedicated.down(r)
    assert res["ok"] and res["mode"] == "shared"
    assert order.index("teardown") < order.index("helm")


def test_down_aborts_when_aidp_teardown_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    dedicated.write_latch(dedicated.Latch(mode="aidp", phase="done", snapshot={}))
    monkeypatch.setattr(dedicated_aidp, "teardown_aidp_stack", lambda runner: (False, "pods stuck"))
    r = FakeRunner()
    res = dedicated.down(r)
    assert not res["ok"] and res["phase"] == "teardown_aidp" and res["resumable"]
    assert not any(c[0] == "helm" for c in r.calls)


def test_reconcile_treats_aidp_as_transient(monkeypatch: pytest.MonkeyPatch) -> None:
    dedicated.write_latch(dedicated.Latch(mode="aidp", phase="done", snapshot={}))
    monkeypatch.setattr(dedicated_aidp, "teardown_aidp_stack", lambda runner: (True, "parked"))
    res = dedicated.reconcile(FakeRunner())
    assert res["ok"] and res["mode"] == "shared"
    assert dedicated.read_latch().mode == "shared"


def test_teardown_tolerates_missing_namespace() -> None:
    r = FakeRunner(kubectl_fail_substr="get ns aidp")
    ok, detail = dedicated_aidp.teardown_aidp_stack(r)
    assert ok and "absent" in detail


def test_teardown_wait_skips_terminal_pods() -> None:
    """Regression (2026-07-10): the park wait hung on Completed Argo step pods.

    The drain gate exists to prove memory is released; terminal-phase pods hold
    none and never self-delete, so the wait must select non-terminal pods, not
    --all.
    """
    r = FakeRunner()
    ok, _ = dedicated_aidp.teardown_aidp_stack(r)
    assert ok
    waits = [c for c in r.calls if c[0] == "kubectl" and "wait" in c and "--for=delete" in c]
    assert waits, "teardown must gate on pod deletion"
    for c in waits:
        assert "--all" not in c
        assert dedicated.NON_TERMINAL_PODS in c


def test_clone_coherence_accepts_live_match() -> None:
    assert dedicated_aidp.clone_coherence_error(FakeRunner()) is None
