"""Tests for ``autosre/workflow_helper.py``.

The helper is the caller-side wrapper used by meeting-scribe and ppt-craft.
k3s-only: the model cannot be hot-swapped, so registration verifies the deployed
k3s vLLM already serves the required recipe (``_deployed_model_matches``) and
errors otherwise. Tests stub that probe.
"""

from __future__ import annotations

import os
import time
from typing import TYPE_CHECKING

import pytest

from autosre.state import load_workflows_state
from autosre.workflow_helper import register_workflow

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(autouse=True)
def _isolate_xdg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))


@pytest.fixture(autouse=True)
def _fake_deployed(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """Stub the deployed-model probe; default serves ``qwen3.6-fp8``."""
    holder = {"model": "qwen3.6-fp8"}
    monkeypatch.setattr(
        "autosre.workflow_helper._deployed_model_matches",
        lambda required_recipe: required_recipe == holder["model"],
    )
    return holder


class TestRegisterWorkflowContextManager:
    def test_register_and_release(self) -> None:
        with register_workflow(
            workflow="meeting-scribe",
            required_recipe="qwen3.6-fp8",
            preemptible=False,
            scope="session-test",
            ttl_seconds=60,
            auto_swap=False,
        ) as handle:
            assert handle.workflow_name == "meeting-scribe"
            assert handle.owner_pid == os.getpid()
            state = load_workflows_state()
            names = {w.workflow for w in state.active}
            assert "meeting-scribe" in names

        # After exit: released
        state = load_workflows_state()
        assert not any(w.workflow == "meeting-scribe" for w in state.active)

    def test_release_on_exception(self) -> None:
        with (
            pytest.raises(RuntimeError, match="boom"),
            register_workflow(
                workflow="x",
                required_recipe="qwen3.6-fp8",
                preemptible=False,
                auto_swap=False,
            ),
        ):
            msg = "boom"
            raise RuntimeError(msg)

        state = load_workflows_state()
        assert not state.active, "registration must be released on exception"

    def test_preemptible_requires_signal_path(self) -> None:
        with (
            pytest.raises(ValueError, match="preempt_signal_path"),
            register_workflow(
                workflow="ppt-craft",
                required_recipe="qwen3.6-fp8",
                preemptible=True,
                # missing preempt_signal_path
                auto_swap=False,
            ),
        ):
            pass


class TestPreemptSignal:
    def test_handle_signal_round_trip(self, tmp_path: Path) -> None:
        signal_path = tmp_path / "preempt.signal"
        with register_workflow(
            workflow="ppt-craft",
            required_recipe="qwen3.6-fp8",
            preemptible=True,
            preempt_signal_path=str(signal_path),
            auto_swap=False,
        ) as handle:
            assert handle.preempt_signal_set() is False
            # Simulate a swap planting the signal
            signal_path.write_text('{"requested_by":"meeting-scribe","at":"now"}')
            assert handle.preempt_signal_set() is True
            # The yielding caller clears it
            handle.clear_preempt_signal()
            assert handle.preempt_signal_set() is False


class TestDeployedModelGate:
    def test_errors_when_deployed_model_mismatched(self, _fake_deployed: dict[str, str]) -> None:
        _fake_deployed["model"] = "other-model"
        with (
            pytest.raises(RuntimeError, match="different model"),
            register_workflow(
                workflow="x",
                required_recipe="qwen3.6-fp8",
                preemptible=False,
                auto_swap=False,
            ),
        ):
            pass

    def test_no_error_when_deployed_model_matches(self) -> None:
        # Deployed model already matches => no-op, registration proceeds.
        with register_workflow(
            workflow="x",
            required_recipe="qwen3.6-fp8",
            preemptible=False,
            auto_swap=True,
            banner=False,
        ):
            pass


class TestRenewalThread:
    def test_renewal_bumps_last_renewed_at(self) -> None:
        with register_workflow(
            workflow="x",
            required_recipe="qwen3.6-fp8",
            preemptible=False,
            ttl_seconds=15,  # min interval = 5s; under 5 it floors to 5
            auto_swap=False,
        ):
            state_before = load_workflows_state()
            assert len(state_before.active) == 1
            renew_before = state_before.active[0].last_renewed_at
            # The wait must exceed the interval (15/3 = 5s).
            time.sleep(6.5)
            state_after = load_workflows_state()
            assert len(state_after.active) == 1
            renew_after = state_after.active[0].last_renewed_at
            assert renew_after != renew_before, (
                f"renewal thread did not bump last_renewed_at "
                f"(before={renew_before}, after={renew_after})"
            )
