"""Tests for the `autosre codex` command + its TOML config builder.

Verifies:

1. ``_build_codex_config_toml()`` produces the expected shape - ``wire_api
   = "responses"``, the configured proxy port, all four MCP servers,
   ``[history] persistence = "none"`` - and explicitly does NOT include
   the ``[projects.*]`` trust block or ``[sandbox_workspace_write]``
   network override that the iteration-1 plan review flagged.

2. Launching ``autosre codex`` writes its config to ``$TMPDIR/autosre-
   codex-<run_id>/config.toml`` and never touches ``~/.codex/``.

3. The launcher removes the temp ``CODEX_HOME`` on subprocess exit (no
   leftover state in ``/tmp``).

4. Missing ``codex`` binary exits 1 with a helpful message.

Pattern mirrors ``test_claude_command_hooks.py``: ``subprocess.run`` and
the vLLM backend are mocked so no real infrastructure is needed.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from click.testing import CliRunner

from autosre import cli as autosre_cli
from autosre.backends.base import BackendType
from autosre.backends.vllm import VllmBackend

# ─────────────────────────────────────────────────────────────────────
# 1. _build_codex_config_toml - pure function
# ─────────────────────────────────────────────────────────────────────


class TestConfigBuilder:
    """Direct unit test of the TOML builder. No mocking required."""

    def _parse(self, toml_text: str) -> dict[str, Any]:
        import tomllib

        return tomllib.loads(toml_text)

    def test_top_level_keys(self):
        cfg = autosre_cli._build_codex_config_toml(
            model_id="Qwen/Qwen3.6-35B-A3B-FP8",
            base_url="http://localhost:8012/v1",
        )
        data = self._parse(cfg)
        assert data["model"] == "Qwen/Qwen3.6-35B-A3B-FP8"
        assert data["model_provider"] == "autosre_local"
        assert data["approval_policy"] == "on-request"
        assert data["sandbox_mode"] == "workspace-write"

    def test_history_persistence_documented_key(self):
        """P2 from review iteration 2 - must use [history] persistence,
        NOT the undocumented disable_response_storage key."""
        cfg = autosre_cli._build_codex_config_toml(
            model_id="m", base_url="http://localhost:8012/v1"
        )
        data = self._parse(cfg)
        assert data["history"]["persistence"] == "none"
        assert "disable_response_storage" not in cfg

    def test_provider_block_uses_responses_wire_api(self):
        """P1 from review iteration 1 - wire_api must be 'responses', not 'chat'."""
        cfg = autosre_cli._build_codex_config_toml(
            model_id="m", base_url="http://localhost:8012/v1"
        )
        data = self._parse(cfg)
        prov = data["model_providers"]["autosre_local"]
        assert prov["wire_api"] == "responses"
        assert prov["base_url"] == "http://localhost:8012/v1"
        assert prov["env_key"] == "OPENAI_API_KEY"

    def test_default_mcp_servers_when_no_list_passed(self):
        """When ``mcp_servers`` is omitted, all four candidates are emitted
        (back-compat shape - used by tests / non-launcher callers)."""
        cfg = autosre_cli._build_codex_config_toml(
            model_id="m", base_url="http://localhost:8012/v1"
        )
        data = self._parse(cfg)
        assert set(data["mcp_servers"].keys()) == {
            "autosre-fetch",
            "autosre-search",
            "autosre-capabilities",
            "autosre-browser",
        }

    def test_only_passed_mcp_servers_emitted(self):
        """Empirical fix: if ``autosre-mcp-browser`` is missing from PATH,
        the launcher must omit it - listing a non-existent MCP command
        causes Codex to print ``MCP client for X failed to start`` and
        report ``MCP startup incomplete`` on every launch."""
        cfg = autosre_cli._build_codex_config_toml(
            model_id="m",
            base_url="http://localhost:8012/v1",
            mcp_servers=[
                ("autosre-fetch", "autosre-mcp-fetch"),
                ("autosre-search", "autosre-mcp-search"),
            ],
        )
        data = self._parse(cfg)
        assert set(data["mcp_servers"].keys()) == {"autosre-fetch", "autosre-search"}

    def test_empty_mcp_list_emits_no_blocks(self):
        cfg = autosre_cli._build_codex_config_toml(
            model_id="m", base_url="http://localhost:8012/v1", mcp_servers=[]
        )
        data = self._parse(cfg)
        assert "mcp_servers" not in data

    def test_features_hooks_disabled(self):
        """Empirical fix: the repo's project-level ``.codex/hooks.json``
        loads even under an isolated ``CODEX_HOME``. ``[features] hooks =
        false`` is what stops the ``"1 hook needs review"`` prompt and
        keeps the offline session clean - matches ``autosre claude``."""
        cfg = autosre_cli._build_codex_config_toml(
            model_id="m", base_url="http://localhost:8012/v1"
        )
        data = self._parse(cfg)
        assert data["features"]["hooks"] is False

    def test_no_trust_pre_seed(self):
        """P0 from review iteration 1 - must NOT pre-trust the workspace
        (would auto-load repo-local .codex/hooks / .codex/config)."""
        cfg = autosre_cli._build_codex_config_toml(
            model_id="m", base_url="http://localhost:8012/v1"
        )
        data = self._parse(cfg)
        assert "projects" not in data

    def test_no_sandbox_network_override(self):
        """P0 from review iteration 1 - must NOT enable outbound network
        for sandboxed shell commands."""
        cfg = autosre_cli._build_codex_config_toml(
            model_id="m", base_url="http://localhost:8012/v1"
        )
        data = self._parse(cfg)
        # Either entirely absent, or present without network_access=true
        sb = data.get("sandbox_workspace_write")
        if sb is not None:
            assert sb.get("network_access") is not True


# ─────────────────────────────────────────────────────────────────────
# 2-4. Launcher behavior (mocked subprocess + backend)
# ─────────────────────────────────────────────────────────────────────


@pytest.fixture
def _patched_codex(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, Any]:
    """Patch everything the codex launcher touches besides our asserts."""
    captured: dict[str, Any] = {}

    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg-data"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg-config"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg-state"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg-cache"))
    monkeypatch.delenv("AUTOSRE_RUN_ID", raising=False)
    # Strip OpenAI cloud vars from the test env so we observe what the
    # launcher itself preserves vs. removes.
    for k in ("OPENAI_BASE_URL", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID"):
        monkeypatch.delenv(k, raising=False)

    # tempfile.gettempdir() honors TMPDIR - redirect so the codex_home
    # lands under tmp_path where we can inspect it.
    fake_tmp = tmp_path / "tmp"
    fake_tmp.mkdir()
    monkeypatch.setenv("TMPDIR", str(fake_tmp))
    monkeypatch.setenv("TEMP", str(fake_tmp))
    monkeypatch.setenv("TMP", str(fake_tmp))

    # Isolate HOME - we'll assert the launcher never writes under ~/.codex
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    user_codex = fake_home / ".codex"
    user_codex.mkdir()
    real_user_config = user_codex / "config.toml"
    real_user_config.write_text('model = "gpt-5.6-sol"\n')
    captured["user_config_path"] = real_user_config
    captured["user_config_mtime_before"] = real_user_config.stat().st_mtime
    captured["user_config_content_before"] = real_user_config.read_text()

    # Mock backend - use spec=VllmBackend so isinstance() check passes
    mock_backend = MagicMock(spec=VllmBackend)
    mock_backend.is_healthy.return_value = True
    mock_backend.get_codex_proxy_port.return_value = 8012
    mock_backend.get_model_id.return_value = "Qwen/Qwen3.6-35B-A3B-FP8"
    mock_backend.default_model = "qwen3.6-fp8"

    monkeypatch.setattr(
        "autosre.cli.get_backend",
        lambda _bt=None, active_state=None: mock_backend,  # type: ignore[misc]
    )
    monkeypatch.setattr("autosre.cli.detect_platform", lambda: BackendType.VLLM)

    # codex binary must be findable
    import shutil as _shutil

    monkeypatch.setattr(_shutil, "which", lambda _cmd: "/usr/bin/codex")

    # Capture subprocess.run invocations + the live CODEX_HOME contents
    # at the moment codex would have run.
    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[Any]:
        captured["cmd"] = cmd
        captured["env"] = kwargs.get("env", {})
        codex_home = Path(kwargs["env"]["CODEX_HOME"])
        captured["codex_home"] = codex_home
        captured["config_toml_path"] = codex_home / "config.toml"
        # Snapshot the config text BEFORE the finally-block deletes it
        captured["config_toml_text"] = (codex_home / "config.toml").read_text()
        # Snapshot user-home config state from inside the run
        captured["user_config_mtime_during"] = real_user_config.stat().st_mtime
        return subprocess.CompletedProcess(args=cmd, returncode=0)

    monkeypatch.setattr(subprocess, "run", _fake_run)

    captured["user_config_mtime_after_getter"] = lambda: (
        real_user_config.stat().st_mtime if real_user_config.exists() else None
    )
    captured["user_config_content_after_getter"] = lambda: (
        real_user_config.read_text() if real_user_config.exists() else None
    )
    captured["mock_backend"] = mock_backend
    captured["fake_tmp"] = fake_tmp

    return captured


class TestCodexLauncher:
    def test_happy_path_writes_config_and_runs_codex(self, _patched_codex):
        runner = CliRunner()
        result = runner.invoke(autosre_cli.cli, ["codex"])
        assert result.exit_code == 0, result.output

        # codex binary invoked
        assert _patched_codex["cmd"][0] == "codex"

        # env: CODEX_HOME points at our temp dir, OPENAI_API_KEY is set
        env = _patched_codex["env"]
        assert env["OPENAI_API_KEY"] == "local-vllm"
        assert env["CODEX_HOME"] == str(_patched_codex["codex_home"])
        assert "AUTOSRE_RUN_ID" in env
        run_id = env["AUTOSRE_RUN_ID"]
        assert len(run_id) > 10

        # codex_home path includes run_id (concurrent-safety)
        assert run_id in str(_patched_codex["codex_home"])

        # config.toml content is the expected TOML
        toml_text = _patched_codex["config_toml_text"]
        assert 'wire_api = "responses"' in toml_text
        assert "http://10.96.0.32:8012/v1" in toml_text
        assert "autosre-fetch" in toml_text
        assert 'persistence = "none"' in toml_text

        # k3s-only: the codex proxy is a pod; the command just health-checks.
        _patched_codex["mock_backend"].is_healthy.assert_called()

    def test_cleanup_removes_codex_home_after_exit(self, _patched_codex):
        runner = CliRunner()
        result = runner.invoke(autosre_cli.cli, ["codex"])
        assert result.exit_code == 0

        # The temp CODEX_HOME existed during the run (we read config.toml from
        # it in the fake_run) but must be gone now.
        codex_home = _patched_codex["codex_home"]
        assert not codex_home.exists(), f"CODEX_HOME leaked after exit: {codex_home}"

    def test_never_touches_user_codex_config(self, _patched_codex):
        runner = CliRunner()
        result = runner.invoke(autosre_cli.cli, ["codex"])
        assert result.exit_code == 0

        # Neither during nor after the run did we modify ~/.codex/config.toml
        assert (
            _patched_codex["user_config_mtime_during"] == _patched_codex["user_config_mtime_before"]
        )
        assert (
            _patched_codex["user_config_mtime_after_getter"]()
            == _patched_codex["user_config_mtime_before"]
        )
        assert (
            _patched_codex["user_config_content_after_getter"]()
            == _patched_codex["user_config_content_before"]
        )

    def test_cloud_openai_vars_stripped_from_env(self, _patched_codex, monkeypatch):
        # Set cloud vars in the parent env - the launcher must strip them.
        monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        monkeypatch.setenv("OPENAI_ORG_ID", "org-xxx")
        monkeypatch.setenv("OPENAI_PROJECT_ID", "proj-xxx")

        runner = CliRunner()
        result = runner.invoke(autosre_cli.cli, ["codex"])
        assert result.exit_code == 0, result.output

        env = _patched_codex["env"]
        assert "OPENAI_BASE_URL" not in env
        assert "OPENAI_ORG_ID" not in env
        assert "OPENAI_PROJECT_ID" not in env

    def test_args_after_command_forwarded_to_codex(self, _patched_codex):
        runner = CliRunner()
        result = runner.invoke(autosre_cli.cli, ["codex", "--", "fix the bug"])
        assert result.exit_code == 0

        cmd = _patched_codex["cmd"]
        assert cmd[0] == "codex"
        assert "fix the bug" in cmd

    def test_missing_codex_binary_exits_1(self, _patched_codex, monkeypatch):
        import shutil as _shutil

        # Override the which() patch - now codex is not found
        monkeypatch.setattr(_shutil, "which", lambda _cmd: None)

        runner = CliRunner()
        result = runner.invoke(autosre_cli.cli, ["codex"])
        assert result.exit_code == 1
        assert "codex" in result.output.lower()
        assert "not found" in result.output.lower()

    def test_no_active_server_without_auto_start_exits_1(self, _patched_codex, monkeypatch):
        from unittest.mock import MagicMock

        from autosre.backends.vllm import VllmBackend

        unhealthy = MagicMock(spec=VllmBackend)
        unhealthy.is_healthy.return_value = False
        monkeypatch.setattr("autosre.cli.get_backend", lambda *a, **k: unhealthy)

        runner = CliRunner()
        result = runner.invoke(autosre_cli.cli, ["codex"])
        assert result.exit_code == 1
        assert "vLLM not running" in result.output

    def test_missing_mcp_browser_is_skipped(self, _patched_codex, monkeypatch):
        """Empirical regression test: when ``autosre-mcp-browser`` isn't
        installed (the common case - Playwright extras), the launcher
        must skip it instead of writing it to ``config.toml``, where
        Codex would print ``MCP client for X failed to start``."""
        import shutil as _shutil

        def _which(cmd: str) -> str | None:
            if cmd == "autosre-mcp-browser":
                return None
            return "/usr/bin/" + cmd

        monkeypatch.setattr(_shutil, "which", _which)
        # The launcher resolves helpers next to the running interpreter before
        # consulting PATH; point sys.executable at a dir with no mcp scripts so
        # resolution falls through to the mocked which (i.e. browser is absent).
        monkeypatch.setattr("autosre.commands.codex_cmd.sys.executable", "/nonexistent/bin/python")

        runner = CliRunner()
        result = runner.invoke(autosre_cli.cli, ["codex"])
        assert result.exit_code == 0, result.output

        toml_text = _patched_codex["config_toml_text"]
        assert "autosre-fetch" in toml_text
        assert "autosre-search" in toml_text
        assert "autosre-capabilities" in toml_text
        # The missing one must NOT appear, even as a config block name
        assert "autosre-browser" not in toml_text
        assert "autosre-mcp-browser" not in toml_text
        # User-visible notice about the skip
        assert "autosre-mcp-browser" in result.output or "skipping" in result.output.lower()
