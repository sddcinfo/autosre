"""Tests for the live SRE-incident demo (autosre.demos.incident).

kubectl is mocked end-to-end so these run with no cluster. We assert on the
exact kubectl argv the module issues, since the inject/restore safety
contract (break image + scale up, then revert to the *captured* prior state)
is the whole point of the feature.
"""

from __future__ import annotations

import subprocess

import pytest

from autosre.demos import incident as inc


def _cp(stdout: str = "", returncode: int = 0) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout=stdout, stderr="")


@pytest.fixture(autouse=True)
def _state_in_tmp(tmp_path, monkeypatch):
    """Redirect the state file into a tmp dir so tests never touch real state."""
    monkeypatch.setattr(inc, "state_file", lambda: tmp_path / "incident-demo.json")


class FakeKubectl:
    """Records every kubectl call and answers the read-only probes inject needs."""

    def __init__(self, *, image: str = "ghcr.io/sddcinfo/pyannote:1.2.3", replicas: str = "0"):
        self.calls: list[tuple[str, ...]] = []
        self._image = image
        self._replicas = replicas

    def __call__(self, *args: str, timeout: float = 30.0) -> subprocess.CompletedProcess[str]:
        self.calls.append(args)
        joined = " ".join(args)
        if "jsonpath={.spec.template.spec.containers[0].name}" in joined:
            return _cp("meeting-scribe-pyannote")
        if "jsonpath={.spec.template.spec.containers[0].image}" in joined:
            return _cp(self._image)
        if "jsonpath={.spec.replicas}" in joined:
            return _cp(self._replicas)
        if args[:1] == ("-n",) and "get" in args and "-o" in args and "name" in args:
            return _cp("deployment.apps/meeting-scribe-pyannote")  # _deploy_exists
        return _cp("")


class TestBadImage:
    def test_replaces_tag(self) -> None:
        assert inc._make_bad_image("repo/img:1.2.3") == f"repo/img:{inc._BAD_TAG}"

    def test_adds_tag_when_untagged(self) -> None:
        assert inc._make_bad_image("repo/img") == f"repo/img:{inc._BAD_TAG}"

    def test_strips_digest(self) -> None:
        assert inc._make_bad_image("repo/img@sha256:deadbeef") == f"repo/img:{inc._BAD_TAG}"

    def test_registry_port_not_mistaken_for_tag(self) -> None:
        # host:5000/img has a colon in the registry, not the image name.
        assert inc._make_bad_image("host:5000/img") == f"host:5000/img:{inc._BAD_TAG}"


class TestInject:
    def test_breaks_image_then_scales_up_and_records_prior_state(self, monkeypatch) -> None:
        fake = FakeKubectl(image="ghcr.io/sddcinfo/pyannote:1.2.3", replicas="0")
        monkeypatch.setattr(inc, "kubectl", fake)

        state = inc.inject(inc.FAULTS[inc.DEFAULT_FAULT])

        assert state["prior_image"] == "ghcr.io/sddcinfo/pyannote:1.2.3"
        assert state["prior_replicas"] == 0
        assert state["bad_image"] == f"ghcr.io/sddcinfo/pyannote:{inc._BAD_TAG}"

        mutations = [c for c in fake.calls if "set" in c or "scale" in c]
        assert mutations[0] == (
            "-n",
            "meeting-scribe",
            "set",
            "image",
            "deploy/meeting-scribe-pyannote",
            f"meeting-scribe-pyannote=ghcr.io/sddcinfo/pyannote:{inc._BAD_TAG}",
        )
        assert mutations[1] == (
            "-n",
            "meeting-scribe",
            "scale",
            "deploy/meeting-scribe-pyannote",
            "--replicas=1",
        )
        # State persisted for the restore safety net.
        assert inc.load_state() == state

    def test_missing_deployment_raises_and_writes_no_state(self, monkeypatch) -> None:
        monkeypatch.setattr(inc, "kubectl", lambda *a, **k: _cp(returncode=1))
        with pytest.raises(inc.IncidentError):
            inc.inject(inc.FAULTS[inc.DEFAULT_FAULT])
        assert inc.load_state() is None


class TestRestore:
    def test_reverts_to_captured_state_and_clears(self, monkeypatch) -> None:
        fake = FakeKubectl(image="ghcr.io/sddcinfo/pyannote:1.2.3", replicas="2")
        monkeypatch.setattr(inc, "kubectl", fake)
        inc.inject(inc.FAULTS[inc.DEFAULT_FAULT])
        fake.calls.clear()

        msg = inc.restore()

        assert (
            "-n",
            "meeting-scribe",
            "set",
            "image",
            "deploy/meeting-scribe-pyannote",
            "meeting-scribe-pyannote=ghcr.io/sddcinfo/pyannote:1.2.3",
        ) in fake.calls
        assert (
            "-n",
            "meeting-scribe",
            "scale",
            "deploy/meeting-scribe-pyannote",
            "--replicas=2",
        ) in fake.calls
        assert "Restored" in msg
        assert inc.load_state() is None  # cleared

    def test_no_state_is_safe_noop(self, monkeypatch) -> None:
        monkeypatch.setattr(inc, "kubectl", lambda *a, **k: _cp())
        assert "nothing to restore" in inc.restore().lower()


class TestIsResolved:
    def test_true_when_image_back_to_prior(self, monkeypatch) -> None:
        monkeypatch.setattr(inc, "kubectl", FakeKubectl(image="ghcr.io/sddcinfo/pyannote:1.2.3"))
        state = {
            "namespace": "meeting-scribe",
            "deployment": "meeting-scribe-pyannote",
            "prior_image": "ghcr.io/sddcinfo/pyannote:1.2.3",
        }
        assert inc.is_resolved(state) is True

    def test_false_while_bad_image_live(self, monkeypatch) -> None:
        monkeypatch.setattr(
            inc, "kubectl", FakeKubectl(image=f"ghcr.io/sddcinfo/pyannote:{inc._BAD_TAG}")
        )
        state = {
            "namespace": "meeting-scribe",
            "deployment": "meeting-scribe-pyannote",
            "prior_image": "ghcr.io/sddcinfo/pyannote:1.2.3",
        }
        assert inc.is_resolved(state) is False


class TestPrompt:
    def test_short_kickoff_plus_access_context(self) -> None:
        fault = inc.FAULTS[inc.DEFAULT_FAULT]
        prompt = inc.build_prompt(fault)
        assert prompt.startswith(fault.kickoff)
        assert "meeting-scribe" in prompt
        assert "kubectl" in prompt

    def test_kickoff_only_when_access_excluded(self) -> None:
        fault = inc.FAULTS[inc.DEFAULT_FAULT]
        assert inc.build_prompt(fault, include_access=False) == fault.kickoff
