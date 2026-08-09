"""Tests for the `autosre claude` command's per-launch settings + env.

Verifies that launching ``autosre claude``:

1. Writes a temp settings file with **no** marketplace plugins enabled and
   **no** hooks block - offline mode is a clean Claude Code session.
2. Sets ``AUTOSRE_RUN_ID`` env var.
3. Uses unique temp filenames keyed on ``AUTOSRE_RUN_ID`` so concurrent
   launches don't collide.
4. Does **not** touch ``~/.claude/settings.json`` - the core isolation
   invariant.

We monkey-patch ``os.execvpe`` so the command returns instead of replacing
the process, and monkey-patch the vLLM backend so we don't need a live
server.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from click.testing import CliRunner

from autosre import cli as autosre_cli
from autosre.backends.base import BackendType
from autosre.config import K3S_VLLM_URL


@pytest.fixture
def _patched_claude(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, Any]:
    """Patch out everything ``autosre claude`` touches besides our asserts.

    Returns a dict the test can inspect after invocation, populated by the
    patched ``os.execvpe`` stub.
    """
    captured: dict[str, Any] = {}

    # Redirect XDG roots into tmp_path so any paths autosre writes land here.
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg-data"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg-config"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg-state"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg-cache"))
    monkeypatch.delenv("AUTOSRE_RUN_ID", raising=False)
    # Strip review-chain vars so the test sees only what `autosre claude`
    # itself adds (the running parent shell may have these exported).
    monkeypatch.delenv("AUTOSRE_REVIEW_CHAIN", raising=False)
    monkeypatch.delenv("AUTOSRE_REVIEW_MODEL", raising=False)

    # Redirect the tempdir so the temp settings/mcp files don't leak into /tmp.
    fake_tmp = tmp_path / "tmp"
    fake_tmp.mkdir()
    monkeypatch.setenv("TMPDIR", str(fake_tmp))
    monkeypatch.setenv("TEMP", str(fake_tmp))
    monkeypatch.setenv("TMP", str(fake_tmp))

    # Redirect HOME so ~/.claude/settings.json lands in our fake HOME.
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))

    # Create a stale "user" settings.json so we can verify mtime is unchanged.
    user_settings = fake_home / ".claude" / "settings.json"
    user_settings.parent.mkdir(parents=True)
    user_settings.write_text('{"permissions": {"allow": ["Read"]}, "user_key": "keep"}')
    captured["user_settings_path"] = user_settings
    captured["user_settings_mtime_before"] = user_settings.stat().st_mtime
    captured["user_settings_content_before"] = user_settings.read_text()

    # Build a mock backend that reports healthy and returns a stable model id.
    mock_backend = MagicMock()
    mock_backend.is_healthy.return_value = True
    mock_backend.get_claude_env.return_value = {
        "ANTHROPIC_BASE_URL": "http://localhost:8011",
    }
    mock_backend.get_claude_model_arg.return_value = "Qwen/Qwen3.6-35B-A3B-FP8"

    # k3s-only: the claude command builds the vLLM client directly and checks
    # health; patch get_backend to return our healthy mock.
    monkeypatch.setattr(
        "autosre.cli.get_backend",
        lambda _bt=None, active_state=None: mock_backend,  # type: ignore[misc]
    )
    monkeypatch.setattr("autosre.cli.detect_platform", lambda: BackendType.VLLM)

    # shutil.which("claude") must return truthy so the command continues past
    # the binary check.
    import shutil as _shutil

    monkeypatch.setattr(_shutil, "which", lambda _cmd: "/usr/bin/claude")

    # The command also preflights `claude --version` (require_claude_version runs the
    # real binary), which is absent on a CI runner. It is unit-tested separately in
    # test_claude_version.py, so stub it here to keep these plugin-injection tests
    # hermetic (they exercise settings/MCP file generation, not the version gate).
    monkeypatch.setattr("autosre.commands.claude.require_claude_version", lambda *_a, **_k: None)

    # Skip VllmBackend proxy autostart path - the isinstance check fails for
    # the MagicMock, so start_proxy won't be called.
    # We do need to avoid the "Check health" step succeeding, which it does.

    # Capture execvpe instead of actually exec'ing.
    def _fake_execvpe(
        file: str,
        args: list[str],
        env_dict: dict[str, str],
    ) -> None:
        captured["file"] = file
        captured["args"] = args
        captured["env"] = env_dict
        # Return instead of exec'ing.

    monkeypatch.setattr(os, "execvpe", _fake_execvpe)

    # Also record user_settings mtime after to detect mutation.
    captured["user_settings_mtime_after_getter"] = lambda: (
        user_settings.stat().st_mtime if user_settings.exists() else None
    )
    captured["user_settings_content_after_getter"] = lambda: (
        user_settings.read_text() if user_settings.exists() else None
    )

    return captured


class TestClaudeCommandPluginInjection:
    def test_happy_path_runs_clean_session_with_no_plugins_or_hooks(
        self,
        _patched_claude: dict[str, Any],
    ) -> None:
        """Offline mode launches a minimal Claude Code session: all marketplace
        plugins disabled and an empty hooks block, EXCEPT plan-review-loop,
        which is enabled and defaulted to the local qwen so autosre plans are
        still reviewed (against the local model, not the cloud chain).
        """
        runner = CliRunner()
        result = runner.invoke(autosre_cli.cli, ["claude"])

        assert result.exit_code == 0, result.output

        # --- env vars ---
        env = _patched_claude["env"]
        assert "AUTOSRE_REVIEW_CHAIN" not in env
        assert "AUTOSRE_REVIEW_MODEL" not in env
        assert "AUTOSRE_RUN_ID" in env
        run_id = env["AUTOSRE_RUN_ID"]
        assert len(run_id) > 10  # uuid4 string

        # --- temp settings file ---
        args = _patched_claude["args"]
        settings_arg = next((a for a in args if a.startswith("--settings=")), None)
        assert settings_arg is not None, f"--settings= flag missing: {args}"
        settings_path = settings_arg.split("=", 1)[1]
        assert run_id in settings_path, (
            f"settings path must include run_id for concurrent-safety: {settings_path}"
        )

        with Path(settings_path).open() as f:
            settings = json.load(f)

        # The hooks block is NOT empty: offline mode keeps the self-contained
        # data_guard so this isolated session still cannot hand-edit the LIVE
        # /data/repos deployment (the monorepo project path_guard and the
        # bash-guard plugin do not load here). All OTHER hooks stay off.
        pre = settings.get("hooks", {}).get("PreToolUse", [])
        assert pre, (
            f"offline mode must keep the data_guard PreToolUse hook: {settings.get('hooks')}"
        )
        guard_cmds = [h["command"] for entry in pre for h in entry.get("hooks", [])]
        assert any("data_guard.py" in c for c in guard_cmds), (
            f"data_guard must be wired into the isolated hooks: {guard_cmds}"
        )
        assert any(
            "Edit" in entry.get("matcher", "") and "Bash" in entry.get("matcher", "")
            for entry in pre
        ), f"data_guard must cover both Edit and Bash tools: {[e.get('matcher') for e in pre]}"

        # All claude-code-recipes plugins must be explicitly False - empty
        # dict isn't enough, since settings layers merge by key and a
        # lower-precedence `true` in ~/.claude/settings.json would fall
        # through and the plugin would still run.
        enabled = settings["enabledPlugins"]
        for plugin in (
            "bash-guard@claude-code-recipes",
            "posttooluse-bash-audit@claude-code-recipes",
            "branch-warn@claude-code-recipes",
            "stop-session-check@claude-code-recipes",
            "precompact-context-keeper@claude-code-recipes",
            "subagent-context-injector@claude-code-recipes",
        ):
            assert enabled.get(plugin) is False, (
                f"{plugin} must be explicitly False to override user-level settings"
            )
        # plan-review-loop is the exception: enabled, defaulted to local qwen.
        assert enabled.get("plan-review-loop@claude-code-recipes") is True

        # No marketplace registered either (nothing to reference without plugins).
        assert "extraKnownMarketplaces" not in settings, (
            "offline mode must not register marketplaces"
        )

        # Plan review is 100% local: LOCAL_URL points at the qwen vLLM and
        # CHAIN=local forces a qwen-only review with no interactive picker.
        assert env["CLAUDE_PLAN_REVIEW_LOCAL_URL"] == K3S_VLLM_URL
        assert env["CLAUDE_PLAN_REVIEW_CHAIN"] == "local"
        settings_env = settings.get("env", {})
        assert settings_env.get("CLAUDE_PLAN_REVIEW_LOCAL_URL") == K3S_VLLM_URL
        assert settings_env.get("CLAUDE_PLAN_REVIEW_CHAIN") == "local"
        assert "CLAUDE_PLAN_REVIEW_LOCAL_MODEL" not in settings_env

    def test_headless_also_forces_local_chain(
        self,
        _patched_claude: dict[str, Any],
    ) -> None:
        """Offline mode forces the local chain in every mode; --headless is no
        different (and especially must not block an autonomous turn on a
        picker)."""
        runner = CliRunner()
        result = runner.invoke(autosre_cli.cli, ["claude", "--headless"])
        assert result.exit_code == 0, result.output
        env = _patched_claude["env"]
        assert env["CLAUDE_PLAN_REVIEW_CHAIN"] == "local"
        assert env["CLAUDE_PLAN_REVIEW_LOCAL_URL"] == K3S_VLLM_URL

    def test_mcp_config_uses_uniquified_path(
        self,
        _patched_claude: dict[str, Any],
    ) -> None:
        runner = CliRunner()
        result = runner.invoke(autosre_cli.cli, ["claude"])
        assert result.exit_code == 0, result.output

        args = _patched_claude["args"]
        mcp_arg = next((a for a in args if a.startswith("--mcp-config=")), None)
        assert mcp_arg is not None
        mcp_path = mcp_arg.split("=", 1)[1]
        run_id = _patched_claude["env"]["AUTOSRE_RUN_ID"]
        assert run_id in mcp_path

    def test_mcp_config_includes_capabilities_server(
        self,
        _patched_claude: dict[str, Any],
    ) -> None:
        runner = CliRunner()
        result = runner.invoke(autosre_cli.cli, ["claude"])
        assert result.exit_code == 0, result.output

        args = _patched_claude["args"]
        mcp_arg = next(a for a in args if a.startswith("--mcp-config="))
        mcp_path = mcp_arg.split("=", 1)[1]
        with Path(mcp_path).open() as f:
            mcp_config = json.load(f)

        servers = mcp_config["mcpServers"]
        assert "autosre-fetch" in servers
        assert "autosre-search" in servers
        assert "autosre-capabilities" in servers
        # Resolved to an absolute path (or bare name when not on disk) so the
        # MCP server launches regardless of the launching user's PATH.
        assert servers["autosre-capabilities"]["command"].endswith("autosre-mcp-capabilities")

        # And the permissions.allow list should include the new tool IDs
        settings_arg = next(a for a in args if a.startswith("--settings="))
        settings_path = settings_arg.split("=", 1)[1]
        with Path(settings_path).open() as f:
            settings = json.load(f)
        allow = settings["permissions"]["allow"]
        assert "mcp__autosre-capabilities__search_commands" in allow
        assert "mcp__autosre-capabilities__list_modules" in allow
        assert "mcp__autosre-capabilities__get_command" in allow

    def test_user_claude_settings_untouched(
        self,
        _patched_claude: dict[str, Any],
    ) -> None:
        runner = CliRunner()
        result = runner.invoke(autosre_cli.cli, ["claude"])
        assert result.exit_code == 0, result.output

        content_before = _patched_claude["user_settings_content_before"]
        content_after = _patched_claude["user_settings_content_after_getter"]()
        assert content_after == content_before, (
            "autosre claude must never mutate ~/.claude/settings.json"
        )

        mtime_before = _patched_claude["user_settings_mtime_before"]
        mtime_after = _patched_claude["user_settings_mtime_after_getter"]()
        assert mtime_after == mtime_before

    def test_concurrent_run_ids_produce_distinct_files(
        self,
        _patched_claude: dict[str, Any],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Two invocations with the same process state must produce
        different temp filenames (they use fresh UUID per launch)."""
        seen_settings_paths: set[str] = set()

        def _record(
            _file: str,
            args: list[str],
            _env_dict: dict[str, str],
        ) -> None:
            settings_arg = next(a for a in args if a.startswith("--settings="))
            seen_settings_paths.add(settings_arg.split("=", 1)[1])

        monkeypatch.setattr(os, "execvpe", _record)

        runner = CliRunner()
        r1 = runner.invoke(autosre_cli.cli, ["claude"])
        r2 = runner.invoke(autosre_cli.cli, ["claude"])
        assert r1.exit_code == 0, r1.output
        assert r2.exit_code == 0, r2.output

        assert len(seen_settings_paths) == 2, (
            f"concurrent runs must use distinct temp files: {seen_settings_paths}"
        )

    def test_stale_launch_temp_files_are_gc_d(
        self,
        _patched_claude: dict[str, Any],
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """execvpe cannot clean up the per-launch temp files, so a launch
        sweeps prior launches' stale ones (older than the TTL) on the way in."""
        import tempfile
        import time as _time

        from autosre.commands import claude as claude_mod

        monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
        old = tmp_path / "autosre-mcp-deadbeef.json"
        old.write_text("{}")
        fresh = tmp_path / "autosre-settings-livedata.json"
        fresh.write_text("{}")
        # Age the old file past the TTL; leave the fresh one recent.
        stale_mtime = _time.time() - claude_mod._LAUNCH_FILE_TTL_S - 60
        os.utime(old, (stale_mtime, stale_mtime))

        monkeypatch.setattr(os, "execvpe", lambda *_a, **_k: None)
        assert CliRunner().invoke(autosre_cli.cli, ["claude"]).exit_code == 0

        assert not old.exists(), "stale per-launch temp file was not GC'd"
        assert fresh.exists(), "a recent temp file must not be swept"


class TestSeedClaudeOnboarding:
    """`autosre claude` must seed ~/.claude.json so a fresh user (delladmin on
    an appliance) drops straight into the session, not the trust/theme prompts."""

    def test_creates_config_when_absent(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from autosre.commands import claude as claude_mod

        home = tmp_path / "home"
        home.mkdir()
        monkeypatch.setattr(Path, "home", classmethod(lambda _cls: home))
        cwd = tmp_path / "work"

        claude_mod._seed_claude_onboarding(cwd)

        cfg = json.loads((home / ".claude.json").read_text())
        assert cfg["hasCompletedOnboarding"] is True
        assert cfg["theme"]  # some non-empty theme
        assert "local-vllm" in cfg["customApiKeyResponses"]["approved"]
        entry = cfg["projects"][str(cwd)]
        assert entry["hasTrustDialogAccepted"] is True
        assert entry["hasCompletedProjectOnboarding"] is True

    def test_accepts_trust_for_untrusted_existing_project(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The delladmin case: a project entry exists but trust was never
        accepted (so the dialog fires). Seeding must flip it to trusted."""
        from autosre.commands import claude as claude_mod

        home = tmp_path / "home"
        home.mkdir()
        monkeypatch.setattr(Path, "home", classmethod(lambda _cls: home))
        cwd = tmp_path / "work"
        (home / ".claude.json").write_text(
            json.dumps(
                {
                    "hasCompletedOnboarding": True,
                    "theme": "dark",
                    "projects": {str(cwd): {"hasTrustDialogAccepted": False, "allowedTools": []}},
                }
            )
        )

        claude_mod._seed_claude_onboarding(cwd)

        entry = json.loads((home / ".claude.json").read_text())["projects"][str(cwd)]
        assert entry["hasTrustDialogAccepted"] is True
        assert entry["hasCompletedProjectOnboarding"] is True
        assert entry["allowedTools"] == []  # preexisting keys preserved

    def test_idempotent_and_nondestructive(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from autosre.commands import claude as claude_mod

        home = tmp_path / "home"
        home.mkdir()
        monkeypatch.setattr(Path, "home", classmethod(lambda _cls: home))
        cwd = tmp_path / "work"
        (home / ".claude.json").write_text(json.dumps({"unrelated": "keep-me"}))

        claude_mod._seed_claude_onboarding(cwd)
        claude_mod._seed_claude_onboarding(cwd)  # second run must not raise

        cfg = json.loads((home / ".claude.json").read_text())
        assert cfg["unrelated"] == "keep-me"
        assert cfg["projects"][str(cwd)]["hasTrustDialogAccepted"] is True
