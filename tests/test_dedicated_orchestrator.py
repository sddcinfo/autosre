"""Tests for the Phase-4 autoswe-orchestrator reconcile + gpu-profile CAS helpers
in autosre/dedicated.py. Driven through a recording fake runner, no live cluster.
"""

from __future__ import annotations

import json

from autosre import dedicated


class Rec:
    """Records kubectl/helm calls; serves the CM get/replace a CAS test needs."""

    def __init__(
        self, *, cm: dict | None = None, helm_ok: bool = True, steal_once: bool = False
    ) -> None:
        self.calls: list[tuple] = []
        self.cm = cm  # current ConfigMap "data", or None = absent
        self.rv = 1
        self.helm_ok = helm_ok
        self.steal_once = steal_once

    def kubectl(self, *args: str) -> tuple[int, str]:
        self.calls.append(("kubectl", *args))
        a = list(args)
        if a[:2] == ["get", "configmap"]:
            if self.cm is None:
                return 1, "NotFound"
            return 0, json.dumps(
                {"metadata": {"resourceVersion": str(self.rv)}, "data": dict(self.cm)}
            )
        if a[:2] == ["create", "configmap"]:
            self.cm = {}
            for x in a:
                if x.startswith("--from-literal="):
                    k, v = x.split("=", 1)[1].split("=", 1)
                    self.cm[k] = v
            return 0, "created"
        if a[:2] == ["replace", "-f"]:
            obj = json.loads(open(a[2]).read())  # noqa: SIM115, PTH123 - tiny test read
            want = obj["metadata"]["resourceVersion"]
            if self.steal_once:
                self.rv += 1
                self.steal_once = False
            if want != str(self.rv):
                return (
                    1,
                    "Operation cannot be fulfilled: please apply your changes to the latest version",
                )
            self.rv += 1
            self.cm = obj["data"]
            return 0, "replaced"
        return 0, ""  # scale, etc.

    def helm(self, *args: str) -> tuple[int, str]:
        self.calls.append(("helm", *args))
        return (0 if self.helm_ok else 1), ""

    def systemctl(self, *args: str) -> tuple[int, str]:
        self.calls.append(("systemctl", *args))
        return 0, ""

    def http_ok(self, url: str) -> bool:
        return True


def test_reconcile_helm_path_when_chart_present(monkeypatch, tmp_path) -> None:
    (tmp_path / "Chart.yaml").write_text("name: autoswe\n")
    monkeypatch.setenv("AUTOSWE_CHART_DIR", str(tmp_path))
    r = Rec(helm_ok=True)
    path, ok = dedicated.reconcile_orchestrator(r, 1)
    assert (path, ok) == ("helm", True)
    up = next(c for c in r.calls if c[:2] == ("helm", "upgrade"))
    assert "orchestrator.replicaCount=1" in up
    assert not any("--all" in c for c in r.calls)


def test_reconcile_kubectl_fallback_when_no_chart(monkeypatch) -> None:
    monkeypatch.setattr(dedicated, "_autoswe_chart_dir", lambda: None)
    r = Rec()
    path, ok = dedicated.reconcile_orchestrator(r, 0)
    assert (path, ok) == ("kubectl", True)
    scale = next(c for c in r.calls if "scale" in c)
    assert "statefulset" in scale and "app.kubernetes.io/component=orchestrator" in scale
    assert "--replicas=0" in scale and "--all" not in scale and "deploy" not in scale


def test_cas_creates_when_absent() -> None:
    r = Rec(cm=None)
    assert dedicated.record_gpu_profile_cas(r, "dedicated", "autosre") is True
    assert r.cm["profile"] == "dedicated" and r.cm["owner"] == "autosre"


def test_cas_retries_on_conflict() -> None:
    r = Rec(cm={"profile": "shared", "owner": "x"}, steal_once=True)
    assert dedicated.record_gpu_profile_cas(r, "dedicated", "autosre") is True
    replaces = [c for c in r.calls if c[:2] == ("kubectl", "replace")]
    assert len(replaces) == 2  # first conflicts, second re-reads + wins


def test_up_starts_orchestrator_and_records_profile(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(dedicated, "_latch_path", lambda: tmp_path / "latch.json")
    monkeypatch.setattr(dedicated, "_proxy_url", lambda: "http://fake:8011")
    monkeypatch.setattr(dedicated, "_autoswe_chart_dir", lambda: None)
    r = Rec(cm={"profile": "shared", "owner": "x"})
    res = dedicated.up(r)
    assert res["ok"] and res["mode"] == "dedicated"
    # orchestrator scaled to 1 and the profile recorded dedicated.
    assert any("scale" in c and "--replicas=1" in c for c in r.calls)
    assert r.cm["profile"] == "dedicated" and r.cm["owner"] == "autosre"
