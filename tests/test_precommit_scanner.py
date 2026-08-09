"""Tests for the pre-commit sensitive-data scanner's porcelain parsing.

With the default ``core.quotepath=true``, git C-quotes paths containing
non-ASCII bytes, double quotes, backslashes, or control chars. The
scanner must decode those tokens, or such files silently escape the
scan (fail-open for a security gate).
"""

from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING

from autosre.precommit_scanner import (
    _files_under_review,
    _rules,
    _scan_file,
    _unquote_porcelain,
)

if TYPE_CHECKING:
    from pathlib import Path


class TestUnquotePorcelain:
    def test_plain_token_passthrough(self) -> None:
        assert _unquote_porcelain("a b.txt") == "a b.txt"
        assert _unquote_porcelain("src/x.py") == "src/x.py"

    def test_octal_utf8_bytes_decoded(self) -> None:
        # git emits UTF-8 bytes as 3-digit octal escapes.
        assert _unquote_porcelain('"\\346\\227\\245.txt"') == "日.txt"

    def test_mixed_ascii_and_octal(self) -> None:
        token = '"\\346\\227\\245\\346\\234\\254\\350\\252\\236 file.txt"'
        assert _unquote_porcelain(token) == "日本語 file.txt"

    def test_escaped_quote_and_backslash(self) -> None:
        assert _unquote_porcelain('"a\\"b\\\\c.txt"') == 'a"b\\c.txt'

    def test_control_char_escape(self) -> None:
        assert _unquote_porcelain('"a\\tb.txt"') == "a\tb.txt"

    def test_lone_quote_not_treated_as_quoted(self) -> None:
        assert _unquote_porcelain('"') == '"'


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True)


class TestQuotedPathsAreScanned:
    def test_unicode_untracked_file_resolves(self, tmp_path: Path) -> None:
        repo = tmp_path / "repo"
        repo.mkdir()
        _git(repo, "init", "-q", "-b", "main")
        _git(repo, "config", "user.email", "t@t.t")
        _git(repo, "config", "user.name", "t")
        # Explicit, though it is also the git default.
        _git(repo, "config", "core.quotepath", "true")

        name = "日本語 ファイル.txt"
        (repo / name).write_text("password = hunter2\n", encoding="utf-8")
        (repo / "plain.txt").write_text("hello\n")

        entries = _files_under_review(repo, include_staged=False)
        paths = [p for p, _status in entries]
        assert any(p.name == name for p in paths), (
            f"quoted-path file missing from review list: {paths}"
        )
        # Every returned path must actually resolve, or _scan_file
        # silently skips it.
        assert all(p.is_file() for p in paths)


class TestSuppressionMarker:
    def test_marker_on_short_line_suppresses(self, tmp_path: Path) -> None:
        f = tmp_path / "short.txt"
        f.write_text("token = ghp_" + "a" * 36 + "  # sddc-precommit: ignore\n")
        hits = _scan_file(f, _rules())
        assert hits, "the github-PAT pattern should match"
        assert all(h.suppressed for h in hits)

    def test_marker_past_snippet_cap_still_suppresses(self, tmp_path: Path) -> None:
        """The display snippet is capped at 160 chars; a suppression marker
        beyond that cap must still suppress (it is checked against the full
        line, not the truncated snippet)."""
        secret = "ghp_" + "a" * 36
        # Pad so the trailing marker lands well past char 160.
        padding = "x" * 200
        line = f"token = {secret}  {padding}  # sddc-precommit: ignore\n"
        f = tmp_path / "long.txt"
        f.write_text(line)

        hits = _scan_file(f, _rules())
        assert hits, "the github-PAT pattern should match the long line"
        # The display snippet must NOT contain the marker (proves it is truncated).
        assert all("sddc-precommit: ignore" not in h.snippet for h in hits)
        # But suppression, computed against the full line, must still hold.
        assert all(h.suppressed for h in hits)

    def test_no_marker_is_not_suppressed(self, tmp_path: Path) -> None:
        f = tmp_path / "leak.txt"
        f.write_text("token = ghp_" + "a" * 36 + "\n")
        hits = _scan_file(f, _rules())
        assert hits
        assert not any(h.suppressed for h in hits)
