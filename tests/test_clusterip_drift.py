"""Drift gate between the helm chart's pinned ClusterIPs and autosre.config.

The static ClusterIP registry is an appliance-wide contract: the autosre
chart pins its own Services, the meeting-scribe chart pins the cross-
namespace backends, and autosre.config carries the K3S_* constants the CLI
dials. This test fails when any of the three drift apart.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import yaml

from autosre import config

_VALUES = Path(__file__).resolve().parent.parent / "helm" / "autosre" / "values.yaml"


def _service_values() -> dict[str, Any]:
    data = yaml.safe_load(_VALUES.read_text())
    svc = data["service"]
    assert isinstance(svc, dict)
    return svc


def _host(url: str) -> str:
    host = urlparse(url).hostname
    assert host, f"unparseable URL: {url!r}"
    return host


def test_chart_pins_match_config_constants() -> None:
    svc = _service_values()
    assert svc["vllm"]["clusterIP"] == _host(config.K3S_VLLM_URL)
    assert svc["proxy"]["clusterIP"] == _host(config.K3S_PROXY_URL)
    assert svc["codexProxy"]["clusterIP"] == _host(config.K3S_CODEX_URL)


def test_chart_pins_match_registry_literals() -> None:
    # browser/dropbox have no config constant; the registry literal is the
    # contract (dropbox stays NodePort, pinned for registry tidiness).
    svc = _service_values()
    assert svc["vllm"]["clusterIP"] == "10.96.0.30"
    assert svc["proxy"]["clusterIP"] == "10.96.0.31"
    assert svc["codexProxy"]["clusterIP"] == "10.96.0.32"
    assert svc["browser"]["clusterIP"] == "10.96.0.33"
    assert svc["dropbox"]["clusterIP"] == "10.96.0.34"


def test_chart_ports_match_config_constants() -> None:
    svc = _service_values()
    assert f":{svc['vllm']['port']}" in config.K3S_VLLM_URL
    assert f":{svc['proxy']['port']}" in config.K3S_PROXY_URL
    assert f":{svc['codexProxy']['port']}" in config.K3S_CODEX_URL


def test_meeting_scribe_cross_repo_contract() -> None:
    # The meeting-scribe chart (other repo) pins these; the literals here ARE
    # the inter-repo contract. Update both sides together or not at all.
    assert config.K3S_ASR_URL == "http://10.96.0.23:8003"
    assert config.K3S_TTS_URL == "http://10.96.0.22:8002"
    assert config.K3S_DIARIZE_URL == "http://10.96.0.21:8001"
