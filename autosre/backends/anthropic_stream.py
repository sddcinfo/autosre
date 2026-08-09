"""SSE streaming translation: OpenAI chat-completion stream -> Anthropic Messages SSE.

Split out of ``anthropic_proxy.py`` to keep each module under the 1000-line ceiling.
``_handle_streaming`` is the streaming counterpart of the non-streaming converter in
``anthropic_proxy`` and is the most intricate part of the bridge (think-block
filtering, tool-call deltas, and the deferred-usage accounting that makes token
counts show up in Claude Code).
"""

from __future__ import annotations

import json
import uuid
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import httpx


def _build_sse_event(event_type: str, data: dict[str, Any]) -> str:
    """Build a Server-Sent Event string."""
    return f"event: {event_type}\ndata: {json.dumps(data)}\n\n"


_THINK_OPEN = "<think>"


def _partial_open_tag_len(text: str) -> int:
    """Length of the trailing run of ``text`` that is a proper prefix of
    ``<think>`` (and could complete into the open tag on the next chunk).

    Returns 0 when no such suffix exists. Used to hold back a partial opening
    tag (e.g. ``"<thi"``) instead of flushing it as visible text, which would
    leak the reasoning body that follows once the tag completes across chunks.
    """
    max_len = min(len(text), len(_THINK_OPEN) - 1)
    for size in range(max_len, 0, -1):
        if _THINK_OPEN.startswith(text[-size:]):
            return size
    return 0


async def _handle_streaming(
    openai_resp: httpx.Response,
    model: str,
    anthropic_msg_id: str,
    input_tokens: int = 0,
) -> Any:
    """Convert OpenAI streaming response to Anthropic SSE streaming format.

    ``input_tokens`` is the prompt token count the caller already computed via
    vLLM ``/tokenize`` BEFORE the stream opened. The real Anthropic API reports
    input_tokens in ``message_start`` (it's known at prompt time); vLLM only
    surfaces ``prompt_tokens`` in a trailing usage chunk, so seed message_start
    from the pre-computed count instead of emitting a misleading 0. Claude Code
    reads input usage from message_start - a 0 here is what shows "0 tok".
    """
    # Emit message_start with the pre-computed input token count (not 0).
    yield _build_sse_event(
        "message_start",
        {
            "type": "message_start",
            "message": {
                "id": anthropic_msg_id,
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": model,
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": input_tokens, "output_tokens": 0},
            },
        },
    )

    content_block_idx = 0
    current_tool_call_id: str | None = None
    current_tool_name: str | None = None
    in_text_block = False
    in_tool_block = False
    in_think_block = False
    accumulated_text = ""
    stream_output_tokens = 0
    stream_input_tokens = input_tokens  # /tokenize estimate; refined by vLLM's usage chunk
    final_stop_reason: str | None = None

    async for line in openai_resp.aiter_lines():
        if not line.startswith("data: "):
            continue
        data_str = line[6:].strip()
        if data_str == "[DONE]":
            break

        try:
            chunk = json.loads(data_str)
        except json.JSONDecodeError:
            continue

        # vLLM emits a final usage-only chunk (`choices: []`) when
        # stream_options.include_usage=True - handle its usage payload
        # but skip delta/finish_reason processing.
        choices = chunk.get("choices") or []
        if not choices:
            # vLLM's trailing include_usage chunk (empty choices) carries the
            # authoritative final counts - capture BOTH so the post-loop
            # message_delta reports real input AND output tokens.
            chunk_usage = chunk.get("usage")
            if chunk_usage:
                if chunk_usage.get("completion_tokens"):
                    stream_output_tokens = chunk_usage["completion_tokens"]
                if chunk_usage.get("prompt_tokens"):
                    stream_input_tokens = chunk_usage["prompt_tokens"]
            continue
        choice = choices[0]
        delta = choice.get("delta", {})
        finish_reason = choice.get("finish_reason")

        text_content = delta.get("content", "")
        if text_content:
            # Filter <think>...</think> spans (possibly several, possibly
            # split across chunks), collecting any text OUTSIDE them. Text
            # before the FIRST <think> must survive too, even when no text
            # block has been opened yet (e.g. "Hello <think>...") - dropping
            # it loses visible answer text.
            accumulated_text += text_content
            emit_parts: list[str] = []
            while True:
                if in_think_block:
                    if "</think>" not in accumulated_text:
                        break
                    in_think_block = False
                    accumulated_text = accumulated_text.split("</think>", 1)[1]
                    continue
                if "<think>" in accumulated_text:
                    before, rest = accumulated_text.split("<think>", 1)
                    if before:
                        emit_parts.append(before)
                    accumulated_text = rest
                    in_think_block = True
                    continue
                if accumulated_text:
                    # Hold back any trailing partial "<think>" prefix so a tag
                    # split across chunks ("Hello <thi" + "nk>...") still opens
                    # the think block; emitting the fragment would leak the
                    # reasoning that follows once the tag completes.
                    keep = _partial_open_tag_len(accumulated_text)
                    if keep:
                        emit_parts.append(accumulated_text[:-keep])
                        accumulated_text = accumulated_text[-keep:]
                    else:
                        emit_parts.append(accumulated_text)
                        accumulated_text = ""
                break
            emit_text = "".join(emit_parts)

            if emit_text:
                if in_tool_block:
                    # Text resumed after a tool_use block: close the tool
                    # block and advance the index so the new text block gets
                    # its own start/stop pair (one pair per index in the
                    # Anthropic SSE contract). The inverse transitions
                    # (text-to-tool, tool-to-tool) are handled below.
                    yield _build_sse_event(
                        "content_block_stop",
                        {
                            "type": "content_block_stop",
                            "index": content_block_idx,
                        },
                    )
                    content_block_idx += 1
                    in_tool_block = False

                if not in_text_block:
                    in_text_block = True
                    yield _build_sse_event(
                        "content_block_start",
                        {
                            "type": "content_block_start",
                            "index": content_block_idx,
                            "content_block": {"type": "text", "text": ""},
                        },
                    )

                yield _build_sse_event(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": content_block_idx,
                        "delta": {"type": "text_delta", "text": emit_text},
                    },
                )

        if delta.get("tool_calls"):
            for tc_delta in delta["tool_calls"]:
                func = tc_delta.get("function", {})

                if func.get("name"):
                    # New tool call starting
                    if in_text_block:
                        yield _build_sse_event(
                            "content_block_stop",
                            {
                                "type": "content_block_stop",
                                "index": content_block_idx,
                            },
                        )
                        content_block_idx += 1
                        in_text_block = False
                    elif in_tool_block:
                        yield _build_sse_event(
                            "content_block_stop",
                            {
                                "type": "content_block_stop",
                                "index": content_block_idx,
                            },
                        )
                        content_block_idx += 1

                    current_tool_call_id = tc_delta.get("id", f"toolu_{uuid.uuid4().hex[:12]}")
                    current_tool_name = func["name"]
                    in_tool_block = True

                    yield _build_sse_event(
                        "content_block_start",
                        {
                            "type": "content_block_start",
                            "index": content_block_idx,
                            "content_block": {
                                "type": "tool_use",
                                "id": current_tool_call_id,
                                "name": current_tool_name,
                                "input": {},
                            },
                        },
                    )

                if func.get("arguments"):
                    yield _build_sse_event(
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": content_block_idx,
                            "delta": {
                                "type": "input_json_delta",
                                "partial_json": func["arguments"],
                            },
                        },
                    )

        # Capture usage from stream_options.include_usage (final chunk).
        # Both prompt_tokens and completion_tokens must be propagated to the
        # SSE message_delta event so the request-logger downstream can record
        # the full input/output token counts (the JSONL log otherwise reports
        # input_tokens=0, masking expensive prompts in budget tracking).
        chunk_usage = chunk.get("usage")
        if chunk_usage:
            stream_input_tokens = chunk_usage.get("prompt_tokens", 0)
            stream_output_tokens = chunk_usage.get("completion_tokens", 0)

        # Handle finish. Close the open content block and record the stop
        # reason, but DEFER message_delta until after the loop: vLLM streams
        # its authoritative usage in a LATER empty-choices chunk, so emitting
        # usage here would always report the stale (often zero) running counts.
        if finish_reason:
            if in_text_block or in_tool_block:
                yield _build_sse_event(
                    "content_block_stop",
                    {
                        "type": "content_block_stop",
                        "index": content_block_idx,
                    },
                )
                in_text_block = False
                in_tool_block = False

            stop_reason_map = {
                "stop": "end_turn",
                "length": "max_tokens",
                "tool_calls": "tool_use",
            }
            final_stop_reason = stop_reason_map.get(finish_reason, "end_turn")

    # Emit the terminal message_delta AFTER the stream drains so input/output
    # token counts reflect vLLM's final usage chunk (consumed above), not the
    # zero-valued running counts present when finish_reason first arrived.
    yield _build_sse_event(
        "message_delta",
        {
            "type": "message_delta",
            "delta": {
                "stop_reason": final_stop_reason or "end_turn",
                "stop_sequence": None,
            },
            "usage": {
                "input_tokens": stream_input_tokens,
                "output_tokens": stream_output_tokens,
            },
        },
    )

    yield _build_sse_event("message_stop", {"type": "message_stop"})
