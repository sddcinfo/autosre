"""Tests for autosre.dropbox.k3s_coord - sentinel + scoped_down semantics."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import pytest

from autosre.dropbox import k3s_coord
from autosre.dropbox.k3s_coord import (
    DEFAULT_DEPLOYMENT,
    DEFAULT_NAMESPACE,
    K3sCoordError,
    check_consistency,
    is_k3s_managed,
    scoped_down,
    sentinel_path,
)

if TYPE_CHECKING:
    from pathlib import Path

    from pytest import MonkeyPatch


@dataclass
class _KubectlStub:
    """Records every kubectl invocation and serves canned responses.

    Each entry in ``responses`` is consumed in order. If exhausted, the
    stub raises so tests fail loudly instead of silently returning empty
    output.
    """

    responses: list[subprocess.CompletedProcess[str]] = field(default_factory=list)
    calls: list[list[str]] = field(default_factory=list)
    # Defaults for the pod-termination probes (`_wait_pods_terminated`): the
    # selector lookup and the `get pods` existence check are served here so
    # per-test response lists stay focused on exists / scale / status / wait.
    # Override to simulate lingering pods.
    selector_resp: subprocess.CompletedProcess[str] | None = None
    pods_resp: subprocess.CompletedProcess[str] | None = None

    def __call__(self, *args: str, timeout: float = 30.0) -> subprocess.CompletedProcess[str]:
        # We capture only the suffix after kubectl args - the wrapper prepends
        # ``sudo -E kubectl --kubeconfig=...`` which is uninteresting to assert.
        self.calls.append(list(args))
        argstr = " ".join(args)
        if "jsonpath={.spec.selector.matchLabels}" in argstr:
            return self.selector_resp or _ok('{"app":"dropbox"}')
        if "get" in args and "pods" in args:
            return self.pods_resp or _ok("")  # no pods = terminated
        if not self.responses:
            msg = f"_KubectlStub ran out of canned responses (call args: {args})"
            raise AssertionError(msg)
        return self.responses.pop(0)


def _ok(stdout: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=[], returncode=0, stdout=stdout, stderr="")


def _err(returncode: int = 1, stderr: str = "boom") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout="", stderr=stderr)


@pytest.fixture
def stub(monkeypatch: MonkeyPatch) -> _KubectlStub:
    s = _KubectlStub()
    monkeypatch.setattr(k3s_coord, "_kubectl", s)
    monkeypatch.setattr(k3s_coord, "POLL_INTERVAL_S", 0)
    monkeypatch.setattr(k3s_coord, "SCALE_DOWN_TIMEOUT_S", 5)
    monkeypatch.setattr(k3s_coord, "SCALE_UP_TIMEOUT_S", 5)
    return s


class TestIsK3sManaged:
    def test_false_when_sentinel_missing(self, tmp_path: Path, stub: _KubectlStub) -> None:
        # No sentinel created. Function must short-circuit without consulting kubectl.
        assert is_k3s_managed(tmp_path) is False
        assert stub.calls == []

    def test_false_when_sentinel_present_but_deployment_absent(
        self, tmp_path: Path, stub: _KubectlStub
    ) -> None:
        sentinel_path(tmp_path).touch()
        stub.responses.append(_err(returncode=1, stderr="not found"))
        assert is_k3s_managed(tmp_path) is False
        assert stub.calls == [
            ["-n", DEFAULT_NAMESPACE, "get", "deployment", DEFAULT_DEPLOYMENT, "-o", "name"]
        ]

    def test_true_when_both_present(self, tmp_path: Path, stub: _KubectlStub) -> None:
        sentinel_path(tmp_path).touch()
        stub.responses.append(_ok(f"deployment.apps/{DEFAULT_DEPLOYMENT}\n"))
        assert is_k3s_managed(tmp_path) is True


class TestCheckConsistency:
    def test_ok_when_both_present(self, tmp_path: Path, stub: _KubectlStub) -> None:
        sentinel_path(tmp_path).touch()
        stub.responses.append(_ok(f"deployment.apps/{DEFAULT_DEPLOYMENT}\n"))
        check_consistency(tmp_path)  # no raise

    def test_ok_when_neither_present(self, tmp_path: Path, stub: _KubectlStub) -> None:
        stub.responses.append(_err(returncode=1, stderr="not found"))
        check_consistency(tmp_path)  # no raise

    def test_ok_when_sentinel_present_and_deployment_absent(
        self, tmp_path: Path, stub: _KubectlStub
    ) -> None:
        # Stale sentinel after rollback - not an error; caller may clean up.
        sentinel_path(tmp_path).touch()
        stub.responses.append(_err(returncode=1, stderr="not found"))
        check_consistency(tmp_path)  # no raise

    def test_raises_when_deployment_live_but_sentinel_missing(
        self, tmp_path: Path, stub: _KubectlStub
    ) -> None:
        stub.responses.append(_ok(f"deployment.apps/{DEFAULT_DEPLOYMENT}\n"))
        with pytest.raises(K3sCoordError, match=r"sentinel.*missing"):
            check_consistency(tmp_path)


class TestScopedDown:
    def test_yields_without_scaling_when_deployment_absent(self, stub: _KubectlStub) -> None:
        stub.responses.append(_err(returncode=1, stderr="not found"))
        with scoped_down():
            pass
        # Only the initial "does the deployment exist" check ran.
        assert len(stub.calls) == 1
        assert "get" in stub.calls[0]

    def test_full_sequence_when_deployment_live(self, stub: _KubectlStub) -> None:
        stub.responses.extend(
            [
                _ok(f"deployment.apps/{DEFAULT_DEPLOYMENT}\n"),  # _deployment_exists
                _ok(),  # scale --replicas=0
                _ok("0"),  # poll status.replicas → 0
                _ok(),  # scale --replicas=1
                _ok(),  # wait --for=condition=Available
            ]
        )

        with scoped_down():
            pass

        # Sequence: exists(get), scale=0, then the pod-termination wait
        # (selector get, status.replicas get, pods get), then scale=1, wait.
        scale_idxs = [i for i, a in enumerate(stub.calls) if len(a) > 2 and a[2] == "scale"]
        assert "--replicas=0" in stub.calls[scale_idxs[0]]
        assert "--replicas=1" in stub.calls[scale_idxs[1]]
        assert any(any("--for=condition=Available=True" in tok for tok in a) for a in stub.calls)
        # The wait probes for actual pod termination, not just status.replicas.
        assert any("pods" in a for a in stub.calls)

    def test_treats_empty_status_replicas_as_zero(self, stub: _KubectlStub) -> None:
        stub.responses.extend(
            [
                _ok(f"deployment.apps/{DEFAULT_DEPLOYMENT}\n"),
                _ok(),
                _ok(""),  # Kubernetes commonly omits .status.replicas once it hits zero
                _ok(),
                _ok(),
            ]
        )
        with scoped_down():
            pass

    def test_restores_replicas_on_exception(self, stub: _KubectlStub) -> None:
        stub.responses.extend(
            [
                _ok(f"deployment.apps/{DEFAULT_DEPLOYMENT}\n"),
                _ok(),
                _ok("0"),
                _ok(),  # scale --replicas=1 inside finally
                _ok(),  # wait inside finally
            ]
        )

        class _BodyError(RuntimeError):
            pass

        with pytest.raises(_BodyError), scoped_down():
            raise _BodyError("simulated CLI failure")

        # Both restoration kubectls fired.
        assert any("--replicas=1" in args for args in stub.calls)
        assert any("wait" in args for args in stub.calls)

    def test_waits_for_pod_termination_not_just_status_replicas(
        self, stub: _KubectlStub, monkeypatch: MonkeyPatch
    ) -> None:
        """A Terminating pod drops from status.replicas immediately but keeps
        its bbolt lock until it exits; the wait must block while pods remain."""
        stub.responses.extend(
            [
                _ok(f"deployment.apps/{DEFAULT_DEPLOYMENT}\n"),  # exists
                _ok(),  # scale --replicas=0
                _ok("0"),  # status.replicas == 0 (pod already Terminating)
                _ok("0"),  # still 0 on the next poll
                _ok(),  # scale --replicas=1
                _ok(),  # wait Available
            ]
        )
        calls = {"n": 0}

        def fake_pods(namespace: str, selector: str) -> bool:
            calls["n"] += 1
            return calls["n"] == 1  # a pod lingers once, then is gone

        monkeypatch.setattr(k3s_coord, "_pods_present", fake_pods)
        with scoped_down():
            pass
        assert calls["n"] >= 2  # blocked until the pod was actually gone

    def test_scale_down_failure_raises(self, stub: _KubectlStub) -> None:
        stub.responses.extend(
            [
                _ok(f"deployment.apps/{DEFAULT_DEPLOYMENT}\n"),
                _err(returncode=1, stderr="forbidden"),
            ]
        )
        with (
            pytest.raises(K3sCoordError, match=r"scale --replicas=0 failed"),
            scoped_down(),
        ):
            pass

    def test_scale_down_timeout_raises(self, stub: _KubectlStub, monkeypatch: MonkeyPatch) -> None:
        stub.responses.append(_ok(f"deployment.apps/{DEFAULT_DEPLOYMENT}\n"))
        stub.responses.append(_ok())  # scale --replicas=0
        # Polling always sees a non-zero replica count; bypass the stub here
        # so the wait loop can spin freely against a tight deadline.
        monkeypatch.setattr(k3s_coord, "_current_status_replicas", lambda *_a, **_k: 1)
        monkeypatch.setattr(k3s_coord, "SCALE_DOWN_TIMEOUT_S", 0.01)

        with pytest.raises(K3sCoordError, match=r"timeout"), scoped_down():
            pytest.fail("body should not run when scale-down times out")


class TestScopedDownScaleBackFailure:
    def test_scale_back_failure_raises_on_clean_body(self, stub: _KubectlStub) -> None:
        """A failed restore must not exit cleanly: callers would print
        success while the deployment stays at 0 replicas."""
        stub.responses.extend(
            [
                _ok(f"deployment.apps/{DEFAULT_DEPLOYMENT}\n"),  # exists
                _ok(),  # scale --replicas=0
                _ok("0"),  # poll status.replicas → 0
                _err(returncode=1, stderr="forbidden"),  # scale --replicas=1 FAILS
            ]
        )
        with pytest.raises(K3sCoordError, match=r"scale --replicas=1 failed"), scoped_down():
            pass

    def test_scale_back_failure_does_not_mask_body_exception(self, stub: _KubectlStub) -> None:
        """When the body is already raising, the restore failure is only
        logged so the original error stays visible."""
        stub.responses.extend(
            [
                _ok(f"deployment.apps/{DEFAULT_DEPLOYMENT}\n"),
                _ok(),
                _ok("0"),
                _err(returncode=1, stderr="forbidden"),  # restore fails too
            ]
        )

        class _BodyError(RuntimeError):
            pass

        with pytest.raises(_BodyError), scoped_down():
            raise _BodyError("original failure")
