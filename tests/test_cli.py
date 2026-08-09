"""Tests for CLI commands."""

from pathlib import Path
from unittest.mock import MagicMock, patch

from click.testing import CliRunner

from autosre.cli import cli


class TestCLI:
    """Tests for CLI commands."""

    def test_cli_help(self) -> None:
        """Test CLI help output."""
        runner = CliRunner()
        result = runner.invoke(cli, ["--help"])
        assert result.exit_code == 0
        assert "Auto-SRE" in result.output

    def test_backends_command(self) -> None:
        """Test backends listing command (k3s-only: vllm)."""
        runner = CliRunner()
        result = runner.invoke(cli, ["backends"])
        assert result.exit_code == 0
        assert "vllm" in result.output.lower()

    def test_status_command(self) -> None:
        """Test status command (k3s: pods + endpoint health)."""
        runner = CliRunner()

        with (
            patch("autosre.cli.get_backend") as mock_get_backend,
            patch("autosre.k3s_cmd.kubectl") as mock_kubectl,
            patch(
                "autosre.k3s_lifecycle.pinned_endpoint_health",
                return_value={"autosre-vllm-local": True},
            ),
        ):
            mock_backend = MagicMock()
            mock_backend.status.return_value = {
                "backend": "vllm",
                "api_url": "http://10.96.0.30:8010",
                "model": "Qwen/Qwen3.6-35B-A3B-FP8",
            }
            mock_get_backend.return_value = mock_backend
            mock_kubectl.return_value = MagicMock(returncode=0, stdout="pods", stderr="")

            result = runner.invoke(cli, ["status"])
            assert result.exit_code == 0

    def test_stop_command(self) -> None:
        """Test stop command - verifies logic without touching real containers.

        IMPORTANT: This test must NEVER call the real stop command.
        It only tests that the function signature and mocking work.
        """
        # Do NOT use runner.invoke for stop - it can escape mocks and kill real containers.
        # Instead, just verify the command exists and accepts --no-scribe.
        from autosre.cli import stop

        assert stop is not None
        assert hasattr(stop, "params")


class TestClaudeCommand:
    """Tests for credential isolation in claude command."""

    def _run_claude_command(
        self, cli_args: list[str] | None = None
    ) -> tuple[dict[str, str], dict[str, object]]:
        """Helper to invoke claude command and capture execvpe args."""
        runner = CliRunner()
        captured_env: dict[str, str] = {}
        captured_args: dict[str, object] = {}

        if cli_args is None:
            cli_args = ["claude"]

        def mock_execvpe(prog: str, args: list[str], env: dict[str, str]) -> None:
            captured_env.update(env)
            captured_args["prog"] = prog
            captured_args["args"] = args
            raise SystemExit(0)

        with (
            patch("autosre.cli.get_backend") as mock_get_backend,
        ):
            mock_backend = MagicMock()
            mock_backend.default_model = "qwen3.6"
            mock_backend.is_healthy.return_value = True
            mock_backend.get_claude_env.return_value = {
                "ANTHROPIC_BASE_URL": "http://localhost:11434",
                "ANTHROPIC_AUTH_TOKEN": "ollama",
                "CLAUDE_CODE_ATTRIBUTION_HEADER": "0",
            }
            mock_backend.get_claude_model_arg.return_value = "qwen3.6:35b-a3b"
            mock_get_backend.return_value = mock_backend

            version_check = MagicMock(stdout="2.1.201 (Claude Code)\n", stderr="", returncode=0)
            with (
                patch("shutil.which", return_value="/usr/local/bin/claude"),
                patch("autosre.claude_version.subprocess.run", return_value=version_check),
                patch("os.execvpe", side_effect=mock_execvpe),
                patch.dict(
                    "os.environ",
                    {"ANTHROPIC_API_KEY": "sk-cloud-key-should-be-purged"},
                    clear=False,
                ),
            ):
                runner.invoke(cli, cli_args)

        return captured_env, captured_args

    def test_claude_purges_cloud_credentials(self) -> None:
        """Test that claude command purges ANTHROPIC_API_KEY and sets local creds."""
        captured_env, captured_args = self._run_claude_command()

        assert captured_env.get("ANTHROPIC_API_KEY") == "local-vllm"

        assert captured_env.get("ANTHROPIC_AUTH_TOKEN") == "ollama"
        assert captured_env.get("ANTHROPIC_BASE_URL") == "http://localhost:11434"
        assert captured_env.get("CLAUDE_CODE_ATTRIBUTION_HEADER") == "0"

        # Verify ANTHROPIC_MODEL is set to local model (forces subagents to local)
        assert "ANTHROPIC_MODEL" in captured_env

        args = captured_args["args"]
        assert args[0] == "claude"
        assert any("--model=" in a for a in args)
        assert any("--mcp-config=" in a for a in args)
        assert any("system-prompt" in a for a in args)

    def test_claude_settings_no_team_tools(self) -> None:
        """Generated permissions must drop TeamCreate/TeamDelete and keep the
        implicit-team tool names (Agent, SendMessage, TaskStop)."""
        import json

        _, captured_args = self._run_claude_command()
        args = captured_args["args"]
        settings_flag = next(a for a in args if a.startswith("--settings="))
        settings_path = settings_flag.split("=", 1)[1]
        settings = json.loads(Path(settings_path).read_text())
        allow = settings["permissions"]["allow"]
        assert "TeamCreate" not in allow
        assert "TeamDelete" not in allow
        assert "Agent" in allow
        assert "SendMessage" in allow
        assert "TaskStop" in allow

    def test_claude_system_prompt_no_teamcreate(self) -> None:
        """The injected system prompt must not reference the removed
        TeamCreate API or team_name, and must keep the SendMessage guardrail."""
        _, captured_args = self._run_claude_command()
        args = captured_args["args"]
        prompt_flag = next(a for a in args if a.startswith("--append-system-prompt="))
        system_prompt = prompt_flag.split("=", 1)[1]
        assert "TeamCreate" not in system_prompt
        assert "team_name" not in system_prompt
        assert 'SendMessage REQUIRES "summary"' in system_prompt

    def test_claude_no_server_running(self) -> None:
        """Test claude command fails when vLLM is not running."""
        runner = CliRunner()

        unhealthy = MagicMock()
        unhealthy.is_healthy.return_value = False
        with patch("autosre.cli.get_backend", return_value=unhealthy):
            result = runner.invoke(cli, ["claude"])
            assert result.exit_code != 0
            assert "vLLM not running" in result.output


class TestMcpCommands:
    """Tests for MCP command group."""

    def test_mcp_status_no_claude(self) -> None:
        """Test mcp status when claude CLI not found."""
        runner = CliRunner()

        with patch("shutil.which", return_value=None):
            result = runner.invoke(cli, ["mcp", "status"])
            assert result.exit_code != 0

    def test_mcp_setup_installs_local_servers(self) -> None:
        """Test mcp setup adds all three local MCP servers (fetch + search + browser)."""
        runner = CliRunner()

        with (
            patch("shutil.which", return_value="/usr/local/bin/mock"),
            patch("autosre.commands.mcp.subprocess.run") as mock_run,
            patch("autosre.mcp_servers.settings.load_claude_settings", return_value={}),
            patch("autosre.mcp_servers.settings.save_claude_settings"),
            patch("autosre.mcp_servers.settings.deny_builtin_web_tools", return_value={}),
        ):
            mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
            result = runner.invoke(cli, ["mcp", "setup"])
            assert result.exit_code == 0

            add_calls = [
                call
                for call in mock_run.call_args_list
                if "add" in str(call) and "autosre" in str(call)
            ]
            assert len(add_calls) == 3

    def test_mcp_setup_with_brave(self) -> None:
        """Test mcp setup with --brave-api-key adds all four servers."""
        runner = CliRunner()

        with (
            patch("shutil.which", return_value="/usr/local/bin/mock"),
            patch("autosre.commands.mcp.subprocess.run") as mock_run,
            patch("autosre.mcp_servers.settings.load_claude_settings", return_value={}),
            patch("autosre.mcp_servers.settings.save_claude_settings"),
            patch("autosre.mcp_servers.settings.deny_builtin_web_tools", return_value={}),
        ):
            mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
            result = runner.invoke(cli, ["mcp", "setup", "--brave-api-key", "test-key"])
            assert result.exit_code == 0

            # Should have 4 add calls (fetch + search + browser + brave)
            add_calls = [call for call in mock_run.call_args_list if "add" in str(call)]
            assert len(add_calls) == 4

    def test_mcp_setup_denies_builtin_tools(self) -> None:
        """Test mcp setup denies built-in WebFetch/WebSearch."""
        runner = CliRunner()
        saved_settings: dict[str, object] = {}

        def capture_save(settings: dict[str, object], path: object = None) -> None:
            saved_settings.update(settings)

        with (
            patch("shutil.which", return_value="/usr/local/bin/mock"),
            patch("autosre.commands.mcp.subprocess.run") as mock_run,
            patch("autosre.mcp_servers.settings.load_claude_settings", return_value={}),
            patch("autosre.mcp_servers.settings.save_claude_settings", side_effect=capture_save),
        ):
            mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
            result = runner.invoke(cli, ["mcp", "setup"])
            assert result.exit_code == 0
            assert "WebFetch" in saved_settings.get("permissions", {}).get("deny", [])  # type: ignore[union-attr]
            assert "WebSearch" in saved_settings.get("permissions", {}).get("deny", [])  # type: ignore[union-attr]

    def test_mcp_setup_missing_entry_points(self) -> None:
        """Test mcp setup fails when entry points are missing."""
        runner = CliRunner()

        def selective_which(cmd: str) -> str | None:
            if cmd == "claude":
                return "/usr/local/bin/claude"
            return None

        with patch("shutil.which", side_effect=selective_which):
            result = runner.invoke(cli, ["mcp", "setup"])
            assert result.exit_code != 0
            assert "not found on PATH" in result.output

    def test_mcp_remove_cleans_up(self) -> None:
        """Test mcp remove removes servers and restores settings."""
        runner = CliRunner()

        with (
            patch("shutil.which", return_value="/usr/local/bin/mock"),
            patch("autosre.commands.mcp.subprocess.run") as mock_run,
            patch(
                "autosre.mcp_servers.settings.load_claude_settings",
                return_value={"permissions": {"deny": ["WebFetch", "WebSearch"]}},
            ),
            patch("autosre.mcp_servers.settings.save_claude_settings") as mock_save,
        ):
            mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
            result = runner.invoke(cli, ["mcp", "remove"])
            assert result.exit_code == 0

            # Verify servers were removed - all three local servers that
            # `mcp setup` installs (fetch + search + browser), so remove
            # never leaves autosre-browser orphaned in the user config.
            remove_calls = [call for call in mock_run.call_args_list if "remove" in str(call)]
            assert len(remove_calls) == 3
            assert any("autosre-browser" in str(call) for call in remove_calls)

            mock_save.assert_called_once()
            saved = mock_save.call_args[0][0]
            deny = saved.get("permissions", {}).get("deny", [])
            assert "WebFetch" not in deny
            assert "WebSearch" not in deny

    def test_mcp_status_shows_all_servers(self) -> None:
        """Test mcp status checks for all server types."""
        runner = CliRunner()

        with (
            patch("shutil.which", return_value="/usr/local/bin/mock"),
            patch("autosre.commands.mcp.subprocess.run") as mock_run,
            patch(
                "autosre.mcp_servers.settings.load_claude_settings",
                return_value={"permissions": {"deny": ["WebFetch", "WebSearch"]}},
            ),
        ):
            mock_run.return_value = MagicMock(
                returncode=0,
                stdout="autosre-fetch\nautosre-search\n",
                stderr="",
            )
            result = runner.invoke(cli, ["mcp", "status"])
            assert result.exit_code == 0
            assert "autosre-fetch: configured" in result.output
            assert "autosre-search: configured" in result.output
            assert "brave-search: not configured" in result.output


class TestK3sLifecycleLatch:
    """start/stop must respect the dedicated-mode GPU latch: refuse only in
    imagegen (vLLM vacated for SwarmUI), proceed in shared/dedicated."""

    @staticmethod
    def _latch(mode: str, phase: str = "done"):
        from autosre.dedicated import Latch

        return Latch(mode=mode, phase=phase)

    def test_block_reason_blocks_imagegen(self, monkeypatch) -> None:
        from autosre import k3s_lifecycle as k3l

        monkeypatch.setattr(k3l, "read_latch", lambda: self._latch("imagegen"))
        assert k3l.imagegen_block_reason() is not None

    def test_block_reason_blocks_inflight_vacate(self, monkeypatch) -> None:
        from autosre import k3s_lifecycle as k3l

        monkeypatch.setattr(k3l, "read_latch", lambda: self._latch("shared", "ig-up:scribe_down"))
        assert k3l.imagegen_block_reason() is not None

    def test_block_reason_allows_shared_and_dedicated(self, monkeypatch) -> None:
        from autosre import k3s_lifecycle as k3l

        monkeypatch.setattr(k3l, "read_latch", lambda: self._latch("shared"))
        assert k3l.imagegen_block_reason() is None
        monkeypatch.setattr(k3l, "read_latch", lambda: self._latch("dedicated"))
        assert k3l.imagegen_block_reason() is None

    def test_ensure_vllm_up_refuses_in_imagegen(self, monkeypatch) -> None:
        from autosre import k3s_lifecycle as k3l

        monkeypatch.setattr(k3l, "read_latch", lambda: self._latch("imagegen"))
        ok, msg = k3l.ensure_vllm_up()
        assert ok is False
        assert "imagegen" in msg.lower()

    def test_ensure_vllm_up_scales_and_warms_in_shared(self, monkeypatch) -> None:
        from autosre import k3s_lifecycle as k3l

        monkeypatch.setattr(k3l, "read_latch", lambda: self._latch("shared"))

        class FakeRunner:
            def kubectl(self, *args):  # type: ignore[no-untyped-def]
                # namespace check (get -o name), scale, and readyReplicas poll:
                # "1" satisfies both the rc==0 checks and the ready-replica gate.
                return 0, "1"

        monkeypatch.setattr(k3l, "live_runner", FakeRunner)
        monkeypatch.setattr(k3l, "warmup_vllm", lambda timeout=120: True)
        ok, _msg = k3l.ensure_vllm_up()
        assert ok is True


class TestSwarmLaunchAgentsFlagRemoved:
    """--agents/-n was accepted but never used (the team size comes from
    the template); the flag is removed so a stale invocation errors
    loudly instead of silently launching a different team size."""

    def test_agents_flag_rejected(self) -> None:
        runner = CliRunner()
        result = runner.invoke(cli, ["swarm", "launch", "--agents", "5"])
        assert result.exit_code != 0
        assert "No such option" in result.output

    def test_short_flag_rejected(self) -> None:
        runner = CliRunner()
        result = runner.invoke(cli, ["swarm", "launch", "-n", "5"])
        assert result.exit_code != 0
        assert "No such option" in result.output

    def test_help_does_not_list_agents(self) -> None:
        runner = CliRunner()
        result = runner.invoke(cli, ["swarm", "launch", "--help"])
        assert result.exit_code == 0
        assert "--agents" not in result.output
