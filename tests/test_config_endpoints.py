"""Tests for the statically pinned backend URL getters in autosre.config.

The contract: in k3s mode each getter returns its pinned K3S_* constant
(ClusterIPs are pinned in the helm charts, nothing is resolved or cached);
in host mode each getter returns the localhost default. Stale URL keys in
an existing k3s.yaml are ignored.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from autosre import config

if TYPE_CHECKING:
    from collections.abc import Callable

# (getter, pinned k3s constant, host-mode localhost default)
_CASES: list[tuple[Callable[[], str | None], str, str]] = [
    (config.get_vllm_url, config.K3S_VLLM_URL, "http://localhost:8010"),
    (config.get_proxy_url, config.K3S_PROXY_URL, "http://localhost:8011"),
    (config.get_codex_url, config.K3S_CODEX_URL, "http://localhost:8012"),
    (config.get_asr_url, config.K3S_ASR_URL, "http://localhost:8003"),
    (config.get_tts_url, config.K3S_TTS_URL, "http://localhost:8002"),
    (config.get_diarize_url, config.K3S_DIARIZE_URL, "http://localhost:8001"),
]

_IDS = ["vllm", "proxy", "codex", "asr", "tts", "diarize"]


@pytest.mark.parametrize(("getter", "pinned", "_localhost"), _CASES, ids=_IDS)
def test_k3s_mode_returns_pinned_constant(
    monkeypatch: pytest.MonkeyPatch,
    getter: Callable[[], str | None],
    pinned: str,
    _localhost: str,
) -> None:
    monkeypatch.setattr(config, "is_k3s_mode", lambda: True)
    assert getter() == pinned


@pytest.mark.parametrize(("_getter", "pinned", "_localhost"), _CASES, ids=_IDS)
def test_pinned_constants_are_not_localhost(
    _getter: Callable[[], str | None], pinned: str, _localhost: str
) -> None:
    assert "localhost" not in pinned
    assert pinned.startswith("http://10.96.0.")


def test_stale_url_keys_in_k3s_yaml_are_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    # Older releases cached resolved URLs in k3s.yaml; those keys must no
    # longer influence the getters - only managed_by matters.
    stale = {
        "managed_by": "k3s",
        "vllm_url": "http://10.103.144.110:8010",
        "proxy_url": "http://10.110.184.186:8011",
        "diarize_url": "http://10.111.204.16:8001",
    }
    monkeypatch.setattr(config, "load_k3s_config", lambda: stale)
    assert config.get_vllm_url() == config.K3S_VLLM_URL
    assert config.get_proxy_url() == config.K3S_PROXY_URL
    assert config.get_diarize_url() == config.K3S_DIARIZE_URL


def test_diarize_pinned_even_when_undeployed_contract() -> None:
    # get_diarize_url returns the pin unconditionally in k3s mode: with
    # pyannote undeployed a connect to 10.96.0.21 times out (no DNAT rule)
    # rather than refuses, and callers already use short timeouts.
    assert config.K3S_DIARIZE_URL == "http://10.96.0.21:8001"
