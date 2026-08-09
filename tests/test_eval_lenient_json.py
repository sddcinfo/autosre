"""Tests for autosre.eval.lenient_json."""

from __future__ import annotations

import json

import pytest

from autosre.eval.lenient_json import clean, loads, try_loads


class TestClean:
    def test_strips_markdown_fences(self) -> None:
        src = '```json\n{"a": 1}\n```'
        assert clean(src) == '{"a": 1}'

    def test_strips_jsonc_fence(self) -> None:
        src = '```jsonc\n{"a": 1}\n```'
        assert clean(src) == '{"a": 1}'

    def test_strips_line_comments(self) -> None:
        src = '{"a": 1, // a comment\n "b": 2}'
        out = clean(src)
        assert "//" not in out
        assert json.loads(out) == {"a": 1, "b": 2}

    def test_strips_block_comments(self) -> None:
        src = '{"a": 1 /* inline */, "b": 2}'
        out = clean(src)
        assert "/*" not in out
        assert json.loads(out) == {"a": 1, "b": 2}

    def test_strips_trailing_commas(self) -> None:
        src = '{"a": [1, 2, 3,], "b": 2,}'
        out = clean(src)
        assert json.loads(out) == {"a": [1, 2, 3], "b": 2}

    def test_preserves_urls_with_double_slash(self) -> None:
        """Line comment regex must not eat ``https://`` in values."""
        src = '{"url": "https://example.com/path"}'
        out = clean(src)
        assert json.loads(out) == {"url": "https://example.com/path"}


class TestValidJsonNeverCleaned:
    """A document that already parses must survive untouched: the repair
    passes never get to mutate content inside valid string values."""

    def test_string_values_with_repair_markers_survive(self) -> None:
        doc = json.dumps(
            {
                "rationale": "use a // b for floor division",
                "evidence": 'contains ,} and ,] and /* not a comment */ and "quotes"',
                "url": "https://example.com//double",
            }
        )
        assert loads(doc) == json.loads(doc)
        assert try_loads(doc) == json.loads(doc)

    def test_claude_print_envelope_with_floor_division_rationale(self) -> None:
        """The judge feeds valid claude -p --output-format json stdout
        through try_loads; an in-string // must not truncate it."""
        envelope = json.dumps(
            {
                "type": "result",
                "result": '{"same": "yes", "rationale": "a // b is floor division"}',
            }
        )
        parsed = try_loads(envelope)
        assert parsed == json.loads(envelope)
        assert json.loads(parsed["result"])["same"] == "yes"


class TestStringAwareRepair:
    """Broken documents still repair, without corrupting string literals."""

    def test_trailing_comma_repaired_in_string_slashes_kept(self) -> None:
        broken = '{"a": "keep // this", "b": 1,}'
        assert loads(broken) == {"a": "keep // this", "b": 1}

    def test_block_comment_marker_inside_string_kept(self) -> None:
        broken = '{"a": "/* not a comment */",}'
        assert loads(broken) == {"a": "/* not a comment */"}

    def test_comma_brace_inside_string_kept(self) -> None:
        broken = '{"a": "x ,} y", // note\n"b": 2,}'
        assert loads(broken) == {"a": "x ,} y", "b": 2}

    def test_escaped_quote_does_not_end_string(self) -> None:
        broken = '{"a": "she said \\"hi\\" // ok",}'
        assert loads(broken) == {"a": 'she said "hi" // ok'}


class TestLoads:
    def test_loads_roundtrip(self) -> None:
        assert loads('{"x": 1}') == {"x": 1}

    def test_loads_raises_on_still_bad(self) -> None:
        with pytest.raises(json.JSONDecodeError):
            loads("not json at all {")

    def test_try_loads_returns_none(self) -> None:
        assert try_loads("not json") is None

    def test_try_loads_returns_value(self) -> None:
        assert try_loads('{"a": [1, 2,]}') == {"a": [1, 2]}
