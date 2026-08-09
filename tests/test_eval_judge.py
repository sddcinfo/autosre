"""Tests for autosre.eval.judge - verdict parsing incl. the CLI result envelope."""

from __future__ import annotations

import json

from autosre.eval.judge import _parse_verdict

# Shape captured from a real `claude -p --output-format json` run
# (2026-06-10), sanitized: the model's verdict is a JSON STRING nested in
# the envelope's "result" field, never at the top level.
_REAL_ENVELOPE = {
    "type": "result",
    "subtype": "success",
    "is_error": False,
    "duration_ms": 1617,
    "num_turns": 1,
    "result": '{"same":"yes","confidence":0.9,"rationale":"test"}',
    "stop_reason": "end_turn",
    "session_id": "s",
    "total_cost_usd": 0.034,
    "usage": {"input_tokens": 2136, "output_tokens": 27},
}


class TestParseVerdict:
    def test_unwraps_real_result_envelope(self) -> None:
        result = _parse_verdict(json.dumps(_REAL_ENVELOPE))
        assert result.same == "yes"
        assert result.confidence == 0.9
        assert result.rationale == "test"

    def test_unwraps_envelope_with_dict_result(self) -> None:
        env = {**_REAL_ENVELOPE, "result": {"same": "partial", "confidence": 0.5, "rationale": "r"}}
        result = _parse_verdict(json.dumps(env))
        assert result.same == "partial"
        assert result.confidence == 0.5

    def test_bare_verdict_still_parses(self) -> None:
        result = _parse_verdict('{"same": "no", "confidence": 0.8, "rationale": "different"}')
        assert result.same == "no"
        assert result.confidence == 0.8

    def test_non_json_degrades_to_no(self) -> None:
        result = _parse_verdict("the model rambled instead of emitting JSON")
        assert result.same == "no"
        assert result.confidence == 0.0
        assert "did not parse" in result.rationale

    def test_envelope_with_unparseable_nested_result_degrades(self) -> None:
        env = {**_REAL_ENVELOPE, "result": "not json at all"}
        result = _parse_verdict(json.dumps(env))
        assert result.same == "no"
        assert result.confidence == 0.0
