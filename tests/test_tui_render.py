"""Tests for autosre.tui_render - compact status panel metric keys.

Regression: render_status_compact read vm["running"]/vm["waiting"],
nv["gpu_temp_c"], analytics["req_per_min"], but the producers emit
requests_running/requests_waiting, gpu_temp, requests_per_min - the
compact pane rendered all zeros regardless of load.
"""

from __future__ import annotations

import pytest
from rich.console import Console

from autosre import tui_render


def _render_text() -> str:
    panel = tui_render.render_status_compact()
    console = Console(width=120, force_terminal=False)
    with console.capture() as cap:
        console.print(panel)
    return cap.get()


def test_compact_panel_renders_producer_metric_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tui_render, "_health", lambda _url: True)
    monkeypatch.setattr(
        tui_render,
        "_nv_metrics",
        lambda: {
            "gpu_pct": 77.0,
            "mem_used_gb": 90.0,
            "mem_total_gb": 128.0,
            "cpu_pct": 42.0,
            "gpu_temp": 61.0,  # producer key (tui._nv_metrics), not gpu_temp_c
        },
    )
    # render_status_compact imports these lazily from autosre.metrics
    monkeypatch.setattr(
        "autosre.metrics.vllm_metrics",
        lambda: {"requests_running": 3, "requests_waiting": 2, "gen_tps": 55.0},
    )
    monkeypatch.setattr(
        "autosre.metrics.request_analytics",
        lambda: {"requests_per_min": 12.0},
    )

    text = _render_text()
    assert "Running  3" in text
    assert "Waiting  2" in text
    assert "61.0°C" in text
    assert " 12/min" in text


# ── full + vertical panels: k3s-aware vLLM endpoint ──────────────────
#
# Regression: render_status / render_status_vertical probed
# http://localhost:{api_port} while the deployment is a k3s ClusterIP
# (render_status_compact was already fixed), so the full and vertical
# layouts showed vLLM red/offline next to live inference metrics.


def _quiet_panel_sources(monkeypatch: pytest.MonkeyPatch) -> None:
    """Silence every data source the big panels touch except _health."""
    monkeypatch.setattr(tui_render, "_nv_metrics", dict)
    monkeypatch.setattr(tui_render, "_gpu_processes", list)
    monkeypatch.setattr(tui_render, "_gpu_pid_utilization", dict)
    monkeypatch.setattr(tui_render, "_container_info", list)
    monkeypatch.setattr(tui_render, "_disk_usage", dict)
    monkeypatch.setattr(tui_render, "_get_loading_progress", lambda: None)
    monkeypatch.setattr(tui_render, "_get_scribe_loading", lambda _c: None)
    # Scribe backends undeployed: the config getters return None in that
    # case and the panel must NOT fall back to probing localhost.
    monkeypatch.setattr(tui_render, "_get_asr_url", lambda: None)
    monkeypatch.setattr(tui_render, "_get_tts_url", lambda: None)
    monkeypatch.setattr(tui_render, "_get_diarize_url", lambda: None)
    monkeypatch.setattr("autosre.metrics.vllm_metrics", dict)
    monkeypatch.setattr("autosre.metrics.read_recent_requests", lambda _n: [])
    monkeypatch.setattr("autosre.metrics.request_analytics", dict)


def _probe_recorder(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    probed: list[str] = []

    def _record(url: str) -> bool:
        probed.append(url)
        return False

    monkeypatch.setattr(tui_render, "_health", _record)
    return probed


@pytest.mark.parametrize("render", ["render_status", "render_status_vertical"])
def test_panels_probe_resolved_vllm_endpoint(monkeypatch: pytest.MonkeyPatch, render: str) -> None:
    monkeypatch.setattr(tui_render, "resolve_vllm_url", lambda _port: "http://10.96.0.30:8010")
    _quiet_panel_sources(monkeypatch)
    probed = _probe_recorder(monkeypatch)

    getattr(tui_render, render)()

    assert "http://10.96.0.30:8010/v1/models" in probed
    assert not [u for u in probed if "localhost:8010" in u]
