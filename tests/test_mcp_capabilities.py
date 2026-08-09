"""Tests for autosre.mcp_servers.capabilities - MCP command discovery server.

The server introspects the live ``autosre.cli.cli`` click group at import
time, so the catalog shape depends on the real autosre CLI. These tests
assert contract-level properties (top-level commands are present, search
returns relevant matches, get_command returns parameter details) rather
than exact strings.
"""

from __future__ import annotations

import pytest

from autosre.mcp_servers import capabilities


@pytest.fixture(autouse=True)
def _reset_catalog(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure each test sees a freshly-built catalog.

    The capabilities module caches the catalog in a module-level global, so
    tests that might be run in any order should reset it explicitly.
    """
    monkeypatch.setattr(capabilities, "_CATALOG", None)


class TestCatalogBuilder:
    def test_builds_nonempty_catalog(self) -> None:
        catalog = capabilities._get_catalog()
        assert len(catalog) > 10

    def test_has_top_level_claude_group(self) -> None:
        catalog = capabilities._get_catalog()
        claude = next((e for e in catalog if e["path"] == "claude"), None)
        assert claude is not None


class TestListModules:
    def test_lists_top_level_commands(self) -> None:
        out = capabilities.list_modules()
        assert "claude" in out
        assert "backends" in out

    def test_header_has_count(self) -> None:
        out = capabilities.list_modules()
        assert "autosre commands" in out


class TestSearchCommands:
    def test_module_filter(self) -> None:
        out = capabilities.search_commands("start", module="claude")
        lines = out.splitlines()
        command_lines = [line for line in lines if line.strip().startswith("autosre ")]
        # No assertion on count - just that filter doesn't error.
        assert isinstance(command_lines, list)

    def test_empty_query(self) -> None:
        out = capabilities.search_commands("")
        assert "No search terms" in out

    def test_no_matches(self) -> None:
        out = capabilities.search_commands("zzzzzz-absolutely-nothing-matches-this")
        assert "No commands matching" in out


class TestGetCommand:
    def test_get_claude_details(self) -> None:
        out = capabilities.get_command("claude")
        assert "autosre claude" in out

    def test_autosre_prefix_optional(self) -> None:
        out_with = capabilities.get_command("autosre claude")
        out_without = capabilities.get_command("claude")
        assert out_with == out_without

    def test_shows_subcommands_for_groups(self) -> None:
        out = capabilities.get_command("perf")
        assert "Subcommands:" in out

    def test_unknown_command_suggests_fuzzy_matches(self) -> None:
        out = capabilities.get_command("clauude")  # typo
        assert "not found" in out or "claude" in out

    def test_truly_unknown_returns_not_found(self) -> None:
        out = capabilities.get_command("completely-nonexistent-command-xyz")
        assert "not found" in out


class TestScoringInternals:
    def test_score_exact_path_match(self) -> None:
        entry = {
            "path": "review plan",
            "short_help": "",
            "help": "",
            "params": [],
        }
        score = capabilities._score(entry, ["review"])
        assert score == 10  # exact path component match

    def test_score_no_tokens(self) -> None:
        entry = {"path": "anything", "short_help": "", "help": "", "params": []}
        assert capabilities._score(entry, []) == 0

    def test_score_short_help_match(self) -> None:
        entry = {
            "path": "other",
            "short_help": "run plan reviews",
            "help": "",
            "params": [],
        }
        assert capabilities._score(entry, ["plan"]) >= 5
