"""Tests for the Claude Code CLI version preflight (autosre.claude_version)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from autosre.claude_version import require_claude_version


def _mock_version_run(stdout: str) -> MagicMock:
    return MagicMock(stdout=stdout, stderr="", returncode=0)


class TestRequireClaudeVersion:
    def test_accepts_minimum_version(self) -> None:
        with patch(
            "autosre.claude_version.subprocess.run",
            return_value=_mock_version_run("2.1.178\n"),
        ):
            require_claude_version()

    def test_accepts_newer_version(self) -> None:
        with patch(
            "autosre.claude_version.subprocess.run",
            return_value=_mock_version_run("2.1.200\n"),
        ):
            require_claude_version()

    def test_tolerates_suffixed_output(self) -> None:
        with patch(
            "autosre.claude_version.subprocess.run",
            return_value=_mock_version_run("2.1.200 (Claude Code)\n"),
        ):
            require_claude_version()

    def test_rejects_older_patch(self) -> None:
        with (
            patch(
                "autosre.claude_version.subprocess.run",
                return_value=_mock_version_run("2.1.177\n"),
            ),
            pytest.raises(RuntimeError) as exc_info,
        ):
            require_claude_version()
        msg = str(exc_info.value)
        assert "2.1.178" in msg
        assert "2.1.177" in msg
        assert "implicit agent teams" in msg

    def test_rejects_older_minor(self) -> None:
        with (
            patch(
                "autosre.claude_version.subprocess.run",
                return_value=_mock_version_run("2.0.9\n"),
            ),
            pytest.raises(RuntimeError) as exc_info,
        ):
            require_claude_version()
        assert "2.0.9" in str(exc_info.value)

    def test_unparseable_output_raises(self) -> None:
        with (
            patch(
                "autosre.claude_version.subprocess.run",
                return_value=_mock_version_run("garbage\n"),
            ),
            pytest.raises(RuntimeError, match="Could not parse"),
        ):
            require_claude_version()

    def test_missing_binary_raises(self) -> None:
        with (
            patch(
                "autosre.claude_version.subprocess.run",
                side_effect=FileNotFoundError("no claude"),
            ),
            pytest.raises(RuntimeError, match="Could not run"),
        ):
            require_claude_version()
