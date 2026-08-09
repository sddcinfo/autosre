"""Tests for the OpenAI-to-Anthropic SSE translation in ``anthropic_stream``.

Regression nets for two stream-shape bugs:

1. ``<think>`` appearing in the FIRST content delta used to drop the text
   before the tag (no text block was open yet, so the "before" delta was
   silently skipped) - visible answer text was lost whenever a reasoning
   model led with text and then thought.
2. Text resuming AFTER a tool_use block used to reuse the still-open block
   index: a second content_block_start at the same index with no
   content_block_stop for the tool block, violating the one start/stop pair
   per index contract that index-keyed SSE accumulators rely on.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from autosre.backends.anthropic_stream import _handle_streaming


class _FakeStream:
    """Minimal stand-in for an httpx streaming response: yields raw SSE lines."""

    def __init__(self, lines: list[str]) -> None:
        self._lines = lines

    async def aiter_lines(self):
        for line in self._lines:
            yield line


def _openai_chunk(**kw: Any) -> str:
    return "data: " + json.dumps(kw)


async def _collect(handler: Any) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    async for raw in handler:
        for piece in raw.strip().split("\n"):
            if piece.startswith("data: "):
                events.append(json.loads(piece[len("data: ") :]))
    return events


def _text_of(events: list[dict[str, Any]]) -> str:
    return "".join(
        e["delta"]["text"]
        for e in events
        if e["type"] == "content_block_delta" and e["delta"].get("type") == "text_delta"
    )


@pytest.mark.asyncio
async def test_think_in_first_chunk_preserves_leading_text() -> None:
    """'Hello <think>x</think> world' as the FIRST delta must keep 'Hello '."""
    upstream = _FakeStream(
        [
            _openai_chunk(
                choices=[
                    {
                        "delta": {"content": "Hello <think>x</think> world"},
                        "finish_reason": None,
                    }
                ]
            ),
            _openai_chunk(choices=[{"delta": {}, "finish_reason": "stop"}]),
            "data: [DONE]",
        ]
    )

    events = await _collect(_handle_streaming(upstream, "m", "msg_test"))

    text = _text_of(events)
    assert "Hello " in text
    assert "world" in text
    # The think content must never leak into the visible text.
    assert "x" not in text
    assert "<think>" not in text

    # The text block was actually opened before the first delta.
    types = [e["type"] for e in events]
    assert types.index("content_block_start") < types.index("content_block_delta")


@pytest.mark.asyncio
async def test_think_split_across_chunks_preserves_surrounding_text() -> None:
    """Pre-think text in chunk 1, think body spanning chunks, tail in chunk 3."""
    upstream = _FakeStream(
        [
            _openai_chunk(choices=[{"delta": {"content": "Answer: <think>hm"}}]),
            _openai_chunk(choices=[{"delta": {"content": "m...</think>42"}}]),
            _openai_chunk(choices=[{"delta": {}, "finish_reason": "stop"}]),
            "data: [DONE]",
        ]
    )

    events = await _collect(_handle_streaming(upstream, "m", "msg_test"))
    assert _text_of(events) == "Answer: 42"


@pytest.mark.asyncio
async def test_think_open_tag_split_across_chunks_does_not_leak() -> None:
    """The OPENING '<think>' split across deltas ('<th' + 'ink>') must still
    open the think block, not emit the fragment + leak the reasoning body."""
    upstream = _FakeStream(
        [
            _openai_chunk(choices=[{"delta": {"content": "Hi <th"}}]),
            _openai_chunk(choices=[{"delta": {"content": "ink>secret reasoning"}}]),
            _openai_chunk(choices=[{"delta": {"content": "</think> answer"}}]),
            _openai_chunk(choices=[{"delta": {}, "finish_reason": "stop"}]),
            "data: [DONE]",
        ]
    )

    events = await _collect(_handle_streaming(upstream, "m", "msg_test"))
    text = _text_of(events)
    assert "Hi " in text
    assert "answer" in text
    # Neither the reasoning body nor any tag fragment may leak.
    assert "secret reasoning" not in text
    assert "<th" not in text
    assert "<think>" not in text


@pytest.mark.asyncio
async def test_think_open_tag_split_three_ways_does_not_leak() -> None:
    """A pathological single-character split of the open tag still buffers."""
    upstream = _FakeStream(
        [
            _openai_chunk(choices=[{"delta": {"content": "<"}}]),
            _openai_chunk(choices=[{"delta": {"content": "thi"}}]),
            _openai_chunk(choices=[{"delta": {"content": "nk>leak"}}]),
            _openai_chunk(choices=[{"delta": {"content": "</think>ok"}}]),
            _openai_chunk(choices=[{"delta": {}, "finish_reason": "stop"}]),
            "data: [DONE]",
        ]
    )

    events = await _collect(_handle_streaming(upstream, "m", "msg_test"))
    text = _text_of(events)
    assert text == "ok"
    assert "leak" not in text


@pytest.mark.asyncio
async def test_lt_that_is_not_a_think_tag_is_emitted() -> None:
    """A '<' that turns out NOT to start '<think>' must still be emitted, not
    swallowed forever by the partial-tag buffer."""
    upstream = _FakeStream(
        [
            _openai_chunk(choices=[{"delta": {"content": "a <"}}]),
            _openai_chunk(choices=[{"delta": {"content": "b > c"}}]),
            _openai_chunk(choices=[{"delta": {}, "finish_reason": "stop"}]),
            "data: [DONE]",
        ]
    )

    events = await _collect(_handle_streaming(upstream, "m", "msg_test"))
    assert _text_of(events) == "a <b > c"


@pytest.mark.asyncio
async def test_text_after_tool_block_gets_fresh_index() -> None:
    """Text after a tool_use block must close it and start a NEW block index."""
    upstream = _FakeStream(
        [
            _openai_chunk(
                choices=[
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "function": {"name": "get_weather", "arguments": '{"q":1}'},
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ]
            ),
            _openai_chunk(choices=[{"delta": {"content": "done"}, "finish_reason": None}]),
            _openai_chunk(choices=[{"delta": {}, "finish_reason": "stop"}]),
            "data: [DONE]",
        ]
    )

    events = await _collect(_handle_streaming(upstream, "m", "msg_test"))

    starts = [e for e in events if e["type"] == "content_block_start"]
    stops = [e for e in events if e["type"] == "content_block_stop"]

    # tool_use at index 0, text at index 1 - never two starts on one index.
    assert [(s["content_block"]["type"], s["index"]) for s in starts] == [
        ("tool_use", 0),
        ("text", 1),
    ]
    # One stop per opened block, indexes paired with the starts.
    assert sorted(s["index"] for s in stops) == [0, 1]

    # The tool block is stopped BEFORE the text block starts.
    seq = [(e["type"], e.get("index")) for e in events if "block" in e["type"]]
    assert seq.index(("content_block_stop", 0)) < seq.index(("content_block_start", 1))

    assert _text_of(events) == "done"
