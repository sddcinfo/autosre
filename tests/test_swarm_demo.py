"""Tests for ``autosre swarm-demo smoke`` exit-code behavior.

The smoke command must signal failure via its exit code so scripts/CI
can gate on it, not just via red FAIL lines in the output.
"""

from __future__ import annotations

import types
from typing import Any, Self

import pytest
from click.testing import CliRunner

import autosre.commands.swarm_demo as sd_mod
import autosre.demo as demo_mod
from autosre.commands.swarm_demo import swarm_demo


@pytest.fixture()
def _stub_demo(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stub the demo helpers the smoke command imports lazily."""
    monkeypatch.setattr(demo_mod, "_active_config", lambda: {"proxy_port": 8011})
    monkeypatch.setattr(demo_mod, "_ensure_server", lambda cfg: True)
    monkeypatch.setattr(demo_mod, "_get_model_id", lambda url: "stub-model")
    monkeypatch.setattr(demo_mod, "_vllm_url", lambda cfg: "http://vllm")
    monkeypatch.setattr(demo_mod, "_proxy_url", lambda cfg: "http://proxy")


class _Resp:
    def json(self) -> dict[str, Any]:
        return {"type": "message", "content": [{"type": "tool_use"}]}


class _StreamResp:
    def iter_lines(self):  # type: ignore[no-untyped-def]
        yield 'event: message_start data: {"type": "message_start"}'


class _StreamCM:
    def __enter__(self) -> _StreamResp:
        return _StreamResp()

    def __exit__(self, *exc: object) -> bool:
        return False


class _Client:
    def __init__(self, timeout: float | None = None) -> None:
        pass

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> bool:
        return False

    def stream(self, method: str, url: str, json: object = None) -> _StreamCM:
        return _StreamCM()


def _patch_httpx(monkeypatch: pytest.MonkeyPatch, *, broken: bool) -> None:
    def boom(*args: object, **kwargs: object) -> object:
        raise RuntimeError("backend down")

    fake = types.SimpleNamespace(
        post=boom if broken else (lambda *a, **k: _Resp()),
        Client=_Client,
    )
    monkeypatch.setattr(sd_mod, "httpx", fake)


@pytest.mark.usefixtures("_stub_demo")
class TestSmokeExitCode:
    def test_exits_nonzero_when_checks_fail(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _patch_httpx(monkeypatch, broken=True)
        result = CliRunner().invoke(swarm_demo, ["smoke"])
        assert result.exit_code != 0
        assert "FAIL" in result.output
        assert "Done!" not in result.output

    def test_exits_zero_when_all_pass(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _patch_httpx(monkeypatch, broken=False)
        result = CliRunner().invoke(swarm_demo, ["smoke"])
        assert result.exit_code == 0
        assert "Done!" in result.output


class TestScenarioPromptsDropTeamCreate:
    """SCENARIOS must not hand the local model a call to the removed
    TeamCreate API, and must still describe spawning named agents and
    coordinating via messages (SendMessage, or "messages arrive
    automatically" for the scenarios that only narrate it)."""

    def test_no_teamcreate_or_team_name(self) -> None:
        for scenario_id, scenario in demo_mod.SCENARIOS.items():
            prompt = scenario["prompt"]
            assert "TeamCreate" not in prompt, f"scenario {scenario_id} still calls TeamCreate"
            assert "team_name" not in prompt, f"scenario {scenario_id} still sets team_name"
            assert "Agent" in prompt, f"scenario {scenario_id} lost its Agent tool reference"
            assert "message" in prompt.lower(), f"scenario {scenario_id} lost messaging guidance"
