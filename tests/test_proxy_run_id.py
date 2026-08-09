"""Tests for the proxy's eval run-id resolution.

The eval launcher carries the run id ON THE REQUEST (an
``x-autosre-run-id`` header injected via ANTHROPIC_CUSTOM_HEADERS)
because the proxy runs in a k3s pod: env vars set on the claude
subprocess never reach the proxy process. The proxy must prefer the
header over its own environment when tagging log rows.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from autosre.backends.anthropic_proxy import _resolve_run_id

if TYPE_CHECKING:
    import pytest


class TestResolveRunId:
    def test_header_wins_over_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("AUTOSRE_RUN_ID", "env-id")
        assert _resolve_run_id("header-id") == "header-id"

    def test_env_fallback_for_host_mode_proxies(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("AUTOSRE_RUN_ID", "env-id")
        assert _resolve_run_id("") == "env-id"

    def test_empty_when_neither_present(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("AUTOSRE_RUN_ID", raising=False)
        assert _resolve_run_id("") == ""
