"""Codex Responses-API proxy for vLLM.

Translates OpenAI Responses API (POST /v1/responses) to OpenAI Chat
Completions (POST /v1/chat/completions) so Codex CLI can talk to vLLM,
which does not yet expose /v1/responses (vllm#14721). The shape contract
is the load-bearing piece: assistant text is wrapped in a `message`
output item carrying its own `id` + `status`, and `function_call` items
carry both `id` and `call_id`, matching what Codex replays on turn 2 of
multi-turn sessions (cf. openai/codex#12669).

Sibling of `anthropic_proxy.py`; the Anthropic proxy runs on :8011 for
Claude Code and this one runs on :8012 for Codex.
"""

from __future__ import annotations

import contextlib
import json
import sys
import time
import uuid
from typing import TYPE_CHECKING, Any

import click
import httpx
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request  # noqa: TC002 - used at runtime
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

from autosre.config import get_vllm_url as _get_vllm_url

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

DEFAULT_PROXY_PORT = 8012


# ─────────────────────────────────────────────────────────────────────
# Request translation: Responses → Chat
# ─────────────────────────────────────────────────────────────────────


def _coerce_text(content: Any) -> str:
    """Flatten Responses content-parts into a plain string.

    `content` may be a bare string or a list of `input_text` / `output_text`
    parts. Anything we don't understand is dropped silently so we never
    inject random JSON into the model prompt.
    """
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype in ("input_text", "output_text", "text", "summary_text"):
            parts.append(str(block.get("text", "")))
    return "".join(parts)


def _translate_input_to_chat(
    inputs: list[dict[str, Any]] | str,
    instructions: str | None,
) -> list[dict[str, Any]]:
    """Walk Responses `input[]` and produce OpenAI Chat `messages[]`.

    Implements the grouping rule from the plan: adjacent assistant text +
    function_call items collapse into a single Chat `assistant` message
    that carries both `content` and `tool_calls`. Splitting them produces
    a malformed history that vLLM rejects.
    """
    messages: list[dict[str, Any]] = []

    # Plain string input (turn-1 quickstart shape) - wrap as a single user message.
    if isinstance(inputs, str):
        if instructions:
            messages.append({"role": "system", "content": instructions})
        messages.append({"role": "user", "content": inputs})
        return messages

    # The grouping accumulator. Flushed before any non-assistant item.
    acc: dict[str, Any] | None = None

    def flush() -> None:
        nonlocal acc
        if acc is None:
            return
        content = acc.get("content")
        tcs = acc.get("tool_calls") or []
        # Drop empty assistant placeholders
        if not tcs and not content:
            acc = None
            return
        msg: dict[str, Any] = {"role": "assistant"}
        msg["content"] = content or None
        if tcs:
            msg["tool_calls"] = tcs
        messages.append(msg)
        acc = None

    # `instructions` becomes a leading system message, MERGED with any
    # leading system input rather than emitted twice in a row.
    pending_system: str | None = instructions or None

    def flush_system_if_pending() -> None:
        nonlocal pending_system
        if pending_system is not None:
            messages.append({"role": "system", "content": pending_system})
            pending_system = None

    for item in inputs:
        if not isinstance(item, dict):
            continue
        itype = item.get("type")
        role = item.get("role")

        # Plain message item (turn-1 shape `{role, content}`) or wrapped
        # `{type:"message", role, content}` (turn-2 replay from Codex).
        if itype in (None, "message") and role in ("user", "system", "developer", "assistant"):
            text = _coerce_text(item.get("content"))
            if role in ("system", "developer"):
                flush()
                if pending_system is not None:
                    merged = f"{pending_system}\n\n{text}" if text else pending_system
                    pending_system = None
                    messages.append({"role": "system", "content": merged})
                else:
                    messages.append({"role": "system", "content": text})
                continue

            if role == "user":
                flush()
                flush_system_if_pending()
                messages.append({"role": "user", "content": text})
                continue

            # assistant text - start (or extend) the accumulator
            flush_system_if_pending()
            if acc is None:
                acc = {"content": text, "tool_calls": []}
            else:
                # Two assistant text items in a row - merge their text rather
                # than emitting two adjacent assistant turns
                prev_text = acc.get("content") or ""
                acc["content"] = f"{prev_text}{text}" if prev_text else text
            continue

        if itype == "function_call":
            flush_system_if_pending()
            if acc is None:
                acc = {"content": None, "tool_calls": []}
            call_id = str(item.get("call_id") or item.get("id") or f"call_{uuid.uuid4().hex[:12]}")
            acc["tool_calls"].append(
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": str(item.get("name", "")),
                        "arguments": item.get("arguments") or "",
                    },
                }
            )
            continue

        if itype == "function_call_output":
            flush()
            flush_system_if_pending()
            output = item.get("output", "")
            if not isinstance(output, str):
                output = json.dumps(output)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": str(item.get("call_id", "")),
                    "content": output,
                }
            )
            continue

        if itype == "reasoning":
            # Drop on the request path - vLLM's chat template owns <think> framing
            continue

        # Unknown item type - drop silently rather than poison the prompt
        continue

    flush()
    flush_system_if_pending()
    return messages


def _translate_tools_to_chat(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Pass through Responses `tools[]` to Chat `tools[]`.

    Codex sends tools either as `{type:"function", name, parameters}` (flat)
    or `{type:"function", function:{name, parameters}}` (nested, OpenAI
    canonical). Normalize to the nested form vLLM expects.
    """
    if not tools:
        return []
    out: list[dict[str, Any]] = []
    for t in tools:
        if not isinstance(t, dict):
            continue
        if "function" in t and isinstance(t["function"], dict):
            out.append({"type": "function", "function": t["function"]})
            continue
        name = t.get("name")
        if not name:
            continue
        out.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": t.get("description", ""),
                    "parameters": t.get("parameters", {"type": "object", "properties": {}}),
                },
            }
        )
    return out


# ─────────────────────────────────────────────────────────────────────
# Response translation: Chat → Responses (non-streaming)
# ─────────────────────────────────────────────────────────────────────


def _msg_id() -> str:
    return f"msg_{uuid.uuid4().hex[:24]}"


def _fc_id() -> str:
    return f"fc_{uuid.uuid4().hex[:24]}"


def _rs_id() -> str:
    return f"rs_{uuid.uuid4().hex[:24]}"


def _resp_id() -> str:
    return f"resp_{uuid.uuid4().hex[:24]}"


def _convert_chat_response_to_responses(
    chat_resp: dict[str, Any],
    model: str,
) -> dict[str, Any]:
    """Build the full Responses payload from a Chat Completions response.

    Output shape: reasoning items (if any) come first, then the assistant
    `message` item wrapping its `output_text` content-part, then any
    `function_call` items. Every assistant item carries an `id` and a
    `status` so Codex can replay it on the next turn (codex#12669).
    """
    choice = (chat_resp.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    output: list[dict[str, Any]] = []

    # 1. Reasoning (vLLM with --reasoning-parser=qwen3 emits this field)
    reasoning_text = message.get("reasoning_content") or message.get("reasoning") or ""
    if isinstance(reasoning_text, str) and reasoning_text.strip():
        output.append(
            {
                "type": "reasoning",
                "id": _rs_id(),
                "summary": [{"type": "summary_text", "text": reasoning_text}],
            }
        )

    # 2. Assistant message - text wrapped in a `message` item
    text = message.get("content")
    if isinstance(text, str) and text:
        output.append(
            {
                "type": "message",
                "id": _msg_id(),
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        )

    # 3. Tool calls - function_call items preserve upstream call id
    for tc in message.get("tool_calls") or []:
        func = tc.get("function") or {}
        output.append(
            {
                "type": "function_call",
                "id": _fc_id(),
                "call_id": str(tc.get("id", f"call_{uuid.uuid4().hex[:12]}")),
                "name": str(func.get("name", "")),
                "arguments": func.get("arguments") or "",
                "status": "completed",
            }
        )

    usage = chat_resp.get("usage") or {}

    # A truncated turn (hit max_tokens) is "incomplete", not "completed" -
    # parity with the streaming path's finish_reason mapping. Without this a
    # client (Codex) replays a half-finished assistant turn as if it were done.
    status = "incomplete" if choice.get("finish_reason") == "length" else "completed"

    return {
        "id": _resp_id(),
        "object": "response",
        "created_at": int(time.time()),
        "status": status,
        "model": model or chat_resp.get("model", ""),
        "output": output,
        "usage": {
            "input_tokens": usage.get("prompt_tokens", 0),
            "output_tokens": usage.get("completion_tokens", 0),
            "total_tokens": usage.get("total_tokens", 0),
        },
    }


# ─────────────────────────────────────────────────────────────────────
# Streaming: Chat SSE → Responses SSE
# ─────────────────────────────────────────────────────────────────────


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


async def _stream_chat_to_responses(
    upstream: httpx.Response,
    model: str,
) -> AsyncIterator[str]:
    """Translate a streaming Chat response into the full Responses SSE flow.

    Emits, in order: response.created → (per-item) output_item.added +
    deltas + output_item.done → response.completed. Tool-call streaming
    fires `response.function_call_arguments.delta` events; reasoning
    streaming fires `response.reasoning_summary_text.delta`.
    """
    resp_id = _resp_id()
    output_index = 0

    # Per-item state - at most one of each may be open at a time
    reasoning_open = False
    reasoning_id: str | None = None
    reasoning_text = ""

    message_open = False
    message_id: str | None = None
    message_text = ""

    # tool calls keyed by upstream index
    tool_calls: dict[int, dict[str, Any]] = {}
    # remember the output_index assigned to each tool call when it opened
    tool_output_index: dict[int, int] = {}

    finish_reason: str | None = None
    output_tokens = 0
    input_tokens = 0
    total_tokens = 0
    # Snapshot of completed items for the final response.completed payload.
    # Codex's parser rejects ResponseCompleted that lacks usage.input_tokens
    # and may also choke on an empty output array - populate both.
    final_output: list[dict[str, Any]] = []

    # 1. response.created
    yield _sse(
        "response.created",
        {
            "type": "response.created",
            "response": {
                "id": resp_id,
                "object": "response",
                "created_at": int(time.time()),
                "status": "in_progress",
                "model": model,
                "output": [],
            },
        },
    )

    def _open_reasoning() -> tuple[str, int]:
        nonlocal reasoning_open, reasoning_id, reasoning_text, output_index
        reasoning_id = _rs_id()
        reasoning_open = True
        # Fresh item, fresh buffer - a reasoning item reopened after a tool
        # call must not replay the previous item's accumulated text.
        reasoning_text = ""
        idx = output_index
        output_index += 1
        chunks = _sse(
            "response.output_item.added",
            {
                "type": "response.output_item.added",
                "output_index": idx,
                "item": {
                    "type": "reasoning",
                    "id": reasoning_id,
                    "summary": [],
                },
            },
        ) + _sse(
            "response.content_part.added",
            {
                "type": "response.content_part.added",
                "item_id": reasoning_id,
                "output_index": idx,
                "summary_index": 0,
                "part": {"type": "summary_text", "text": ""},
            },
        )
        return chunks, idx

    def _close_reasoning(idx: int) -> str:
        item = {
            "type": "reasoning",
            "id": reasoning_id,
            "summary": [{"type": "summary_text", "text": reasoning_text}],
        }
        final_output.append(item)
        return _sse(
            "response.output_item.done",
            {
                "type": "response.output_item.done",
                "output_index": idx,
                "item": item,
            },
        )

    def _open_message() -> tuple[str, int]:
        nonlocal message_open, message_id, message_text, output_index
        message_id = _msg_id()
        message_open = True
        # Fresh item, fresh buffer - text -> tool_call -> text turns reopen a
        # NEW message item; without the reset its done/completed payloads
        # would duplicate the first item's text.
        message_text = ""
        idx = output_index
        output_index += 1
        chunks = _sse(
            "response.output_item.added",
            {
                "type": "response.output_item.added",
                "output_index": idx,
                "item": {
                    "type": "message",
                    "id": message_id,
                    "status": "in_progress",
                    "role": "assistant",
                    "content": [],
                },
            },
        ) + _sse(
            "response.content_part.added",
            {
                "type": "response.content_part.added",
                "item_id": message_id,
                "output_index": idx,
                "content_index": 0,
                "part": {"type": "output_text", "text": "", "annotations": []},
            },
        )
        return chunks, idx

    def _close_message(idx: int) -> str:
        item = {
            "type": "message",
            "id": message_id,
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": message_text, "annotations": []}],
        }
        final_output.append(item)
        return (
            _sse(
                "response.output_text.done",
                {
                    "type": "response.output_text.done",
                    "item_id": message_id,
                    "output_index": idx,
                    "content_index": 0,
                    "text": message_text,
                },
            )
            + _sse(
                "response.content_part.done",
                {
                    "type": "response.content_part.done",
                    "item_id": message_id,
                    "output_index": idx,
                    "content_index": 0,
                    "part": {
                        "type": "output_text",
                        "text": message_text,
                        "annotations": [],
                    },
                },
            )
            + _sse(
                "response.output_item.done",
                {
                    "type": "response.output_item.done",
                    "output_index": idx,
                    "item": item,
                },
            )
        )

    message_index: int | None = None
    reasoning_index: int | None = None

    async for line in upstream.aiter_lines():
        if not line.startswith("data: "):
            continue
        data_str = line[6:].strip()
        if data_str == "[DONE]":
            break
        try:
            chunk = json.loads(data_str)
        except json.JSONDecodeError:
            continue

        # vLLM with stream_options.include_usage emits a final chunk that
        # carries `usage` (possibly with empty choices). Pick up all three
        # token counts so response.completed.usage is fully populated -
        # Codex rejects ResponseCompleted that's missing `input_tokens`.
        u = chunk.get("usage") or {}
        if u:
            input_tokens = u.get("prompt_tokens", input_tokens) or input_tokens
            output_tokens = u.get("completion_tokens", output_tokens) or output_tokens
            total_tokens = u.get("total_tokens", total_tokens) or total_tokens

        choices = chunk.get("choices") or []
        if not choices:
            continue

        choice = choices[0]
        delta = choice.get("delta") or {}
        if choice.get("finish_reason"):
            finish_reason = choice["finish_reason"]

        # Reasoning delta
        rc = delta.get("reasoning_content") or delta.get("reasoning")
        if isinstance(rc, str) and rc:
            if not reasoning_open:
                open_chunks, reasoning_index = _open_reasoning()
                yield open_chunks
            reasoning_text += rc
            yield _sse(
                "response.reasoning_summary_text.delta",
                {
                    "type": "response.reasoning_summary_text.delta",
                    "item_id": reasoning_id,
                    "output_index": reasoning_index,
                    "summary_index": 0,
                    "delta": rc,
                },
            )

        # Text delta - close reasoning first if open
        text = delta.get("content")
        if isinstance(text, str) and text:
            if reasoning_open and reasoning_index is not None:
                yield _close_reasoning(reasoning_index)
                reasoning_open = False
            if not message_open:
                open_chunks, message_index = _open_message()
                yield open_chunks
            message_text += text
            yield _sse(
                "response.output_text.delta",
                {
                    "type": "response.output_text.delta",
                    "item_id": message_id,
                    "output_index": message_index,
                    "content_index": 0,
                    "delta": text,
                },
            )

        # Tool call deltas
        for tc_delta in delta.get("tool_calls") or []:
            idx = int(tc_delta.get("index", 0))
            func = tc_delta.get("function") or {}
            existing = tool_calls.get(idx)
            if existing is None:
                # Message + reasoning must close before a new tool item is emitted
                if message_open and message_index is not None:
                    yield _close_message(message_index)
                    message_open = False
                if reasoning_open and reasoning_index is not None:
                    yield _close_reasoning(reasoning_index)
                    reasoning_open = False

                upstream_call_id = tc_delta.get("id") or f"call_{uuid.uuid4().hex[:12]}"
                fc_item_id = _fc_id()
                tool_calls[idx] = {
                    "fc_id": fc_item_id,
                    "call_id": upstream_call_id,
                    "name": func.get("name") or "",
                    "arguments": "",
                }
                out_idx = output_index
                output_index += 1
                tool_output_index[idx] = out_idx
                yield _sse(
                    "response.output_item.added",
                    {
                        "type": "response.output_item.added",
                        "output_index": out_idx,
                        "item": {
                            "type": "function_call",
                            "id": fc_item_id,
                            "call_id": upstream_call_id,
                            "name": tool_calls[idx]["name"],
                            "arguments": "",
                            "status": "in_progress",
                        },
                    },
                )
                existing = tool_calls[idx]

            # Some Chat streams send the name only on the first delta and
            # leave it absent thereafter; fill any name that comes later
            if func.get("name") and not existing["name"]:
                existing["name"] = func["name"]
            args = func.get("arguments")
            if isinstance(args, str) and args:
                existing["arguments"] += args
                yield _sse(
                    "response.function_call_arguments.delta",
                    {
                        "type": "response.function_call_arguments.delta",
                        "item_id": existing["fc_id"],
                        "output_index": tool_output_index[idx],
                        "delta": args,
                    },
                )

    if reasoning_open and reasoning_index is not None:
        yield _close_reasoning(reasoning_index)
    if message_open and message_index is not None:
        yield _close_message(message_index)
    for idx, tc in tool_calls.items():
        out_idx = tool_output_index[idx]
        yield _sse(
            "response.function_call_arguments.done",
            {
                "type": "response.function_call_arguments.done",
                "item_id": tc["fc_id"],
                "output_index": out_idx,
                "arguments": tc["arguments"],
            },
        )
        fc_item = {
            "type": "function_call",
            "id": tc["fc_id"],
            "call_id": tc["call_id"],
            "name": tc["name"],
            "arguments": tc["arguments"],
            "status": "completed",
        }
        final_output.append(fc_item)
        yield _sse(
            "response.output_item.done",
            {
                "type": "response.output_item.done",
                "output_index": out_idx,
                "item": fc_item,
            },
        )

    # Final response.completed (status maps from finish_reason)
    status = "completed"
    if finish_reason == "length":
        status = "incomplete"
    # If vLLM never sent total_tokens (some images don't), synthesize it.
    if not total_tokens and (input_tokens or output_tokens):
        total_tokens = input_tokens + output_tokens
    yield _sse(
        "response.completed",
        {
            "type": "response.completed",
            "response": {
                "id": resp_id,
                "object": "response",
                "status": status,
                "model": model,
                "output": final_output,
                "usage": {
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens": total_tokens,
                },
            },
        },
    )


# ─────────────────────────────────────────────────────────────────────
# Starlette app
# ─────────────────────────────────────────────────────────────────────


def create_proxy_app(vllm_url: str) -> Starlette:
    """Create the Codex proxy Starlette application."""

    async def handle_responses(request: Request) -> JSONResponse | StreamingResponse:
        """POST /v1/responses - the translator."""
        body = await request.json()

        model = str(body.get("model", ""))
        inputs = body.get("input", [])
        instructions = body.get("instructions")
        tools = body.get("tools") or []
        tool_choice = body.get("tool_choice")
        stream = bool(body.get("stream", False))
        temperature = body.get("temperature")
        top_p = body.get("top_p")
        reasoning = body.get("reasoning") or {}
        max_output_tokens = body.get("max_output_tokens")

        chat_messages = _translate_input_to_chat(inputs, instructions)
        chat_tools = _translate_tools_to_chat(tools)

        chat_req: dict[str, Any] = {
            "model": model,
            "messages": chat_messages,
            "stream": stream,
            # Coding-agent priority (same value the Anthropic proxy uses for
            # Claude Code coding traffic - see anthropic_proxy.py:640).
            "priority": 10,
        }
        if temperature is not None:
            chat_req["temperature"] = temperature
        if top_p is not None:
            chat_req["top_p"] = top_p
        if max_output_tokens is not None:
            chat_req["max_tokens"] = max_output_tokens
        if chat_tools:
            chat_req["tools"] = chat_tools
        if tool_choice is not None:
            chat_req["tool_choice"] = tool_choice
        if stream:
            chat_req["stream_options"] = {"include_usage": True}
        # Map Responses `reasoning.effort` (low/medium/high) → enable_thinking
        # on the chat template. Qwen3.6 collapses effort to on/off. Its template
        # defaults thinking ON, but a coding agent wants answers, so default OFF
        # and let `reasoning.effort` opt in (mirrors the anthropic_proxy default).
        # With thinking ON the model can spend the whole budget reasoning and
        # return finish_reason=length with EMPTY content (~1200 tokens seen for
        # a one-line reply), so floor the cap so the answer can land.
        effort = reasoning.get("effort") if isinstance(reasoning, dict) else None
        thinking_on = effort in ("low", "medium", "high")
        chat_req["chat_template_kwargs"] = {"enable_thinking": thinking_on}
        if thinking_on:
            floor = 2048
            if chat_req.get("max_tokens") is None or chat_req["max_tokens"] < floor:
                chat_req["max_tokens"] = floor

        if stream:
            client = httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=10.0))
            try:
                upstream = await client.send(
                    client.build_request(
                        "POST",
                        f"{vllm_url}/v1/chat/completions",
                        json=chat_req,
                    ),
                    stream=True,
                )
            except httpx.TransportError:
                # TransportError covers ConnectError AND ConnectTimeout (a
                # TimeoutException, NOT a ConnectError subclass) - a hung
                # backend must still close the manually-created client and
                # return the 502 envelope instead of leaking + raw 500.
                await client.aclose()
                return JSONResponse(
                    {"error": {"type": "server_error", "message": "vLLM backend unreachable"}},
                    status_code=502,
                )

            if upstream.status_code != 200:
                err_text = (await upstream.aread()).decode("utf-8", errors="replace")
                await upstream.aclose()
                await client.aclose()
                return JSONResponse(
                    {"error": {"type": "api_error", "message": err_text}},
                    status_code=upstream.status_code,
                )

            async def stream_and_close() -> AsyncIterator[str]:
                try:
                    async for evt in _stream_chat_to_responses(upstream, model):
                        yield evt
                except (
                    httpx.RemoteProtocolError,
                    httpx.ReadError,
                    httpx.ReadTimeout,
                    httpx.StreamError,
                ) as exc:
                    yield _sse(
                        "response.failed",
                        {
                            "type": "response.failed",
                            "response": {
                                "status": "failed",
                                "error": {
                                    "code": "upstream_error",
                                    "message": f"{type(exc).__name__}: {exc}",
                                },
                            },
                        },
                    )
                finally:
                    with contextlib.suppress(Exception):
                        await upstream.aclose()
                    with contextlib.suppress(Exception):
                        await client.aclose()

            return StreamingResponse(
                stream_and_close(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                },
            )

        # Non-streaming
        async with httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=10.0)) as client:
            try:
                upstream = await client.post(
                    f"{vllm_url}/v1/chat/completions",
                    json=chat_req,
                )
            except httpx.TransportError:
                # TransportError, not just ConnectError: a connect TIMEOUT is a
                # TimeoutException/TransportError and is NOT a ConnectError
                # subclass, so a hung vLLM connect would otherwise leak a raw
                # 500 (the streaming branch widened to TransportError too).
                return JSONResponse(
                    {"error": {"type": "server_error", "message": "vLLM backend unreachable"}},
                    status_code=502,
                )

        if upstream.status_code != 200:
            return JSONResponse(
                {"error": {"type": "api_error", "message": upstream.text}},
                status_code=upstream.status_code,
            )

        chat_data = upstream.json()
        return JSONResponse(_convert_chat_response_to_responses(chat_data, model))

    async def handle_models(request: Request) -> JSONResponse:  # noqa: ARG001
        """GET /v1/models - passthrough so Codex provider init succeeds."""
        async with httpx.AsyncClient(timeout=5) as client:
            try:
                upstream = await client.get(f"{vllm_url}/v1/models")
            except httpx.TransportError:
                # TransportError, not just ConnectError: a connect TIMEOUT is a
                # TimeoutException/TransportError and is NOT a ConnectError
                # subclass, so a hung vLLM connect would otherwise leak a raw
                # 500 (the streaming branch widened to TransportError too).
                return JSONResponse(
                    {"error": {"type": "server_error", "message": "vLLM backend unreachable"}},
                    status_code=502,
                )
        return JSONResponse(upstream.json(), status_code=upstream.status_code)

    async def handle_health(request: Request) -> JSONResponse:  # noqa: ARG001
        """Health check - proxy alive + backend reachability summary."""
        backend_ok = False
        async with httpx.AsyncClient(timeout=3) as client:
            try:
                resp = await client.get(f"{vllm_url}/health")
                backend_ok = resp.status_code == 200
            except Exception:
                pass
        return JSONResponse(
            {
                "status": "ok",
                "backend": "ok" if backend_ok else "loading",
                "vllm_url": vllm_url,
            }
        )

    return Starlette(
        routes=[
            Route("/v1/responses", handle_responses, methods=["POST"]),
            Route("/v1/models", handle_models, methods=["GET"]),
            Route("/health", handle_health, methods=["GET"]),
        ],
    )


def run_proxy(
    vllm_url: str | None = None,
    proxy_port: int = DEFAULT_PROXY_PORT,
) -> None:
    """Run the Codex Responses-API proxy."""
    if vllm_url is None:
        vllm_url = _get_vllm_url()
    click.echo(f"Codex proxy: :{proxy_port} -> {vllm_url}")
    click.echo(f"Codex base_url: http://localhost:{proxy_port}/v1")
    app = create_proxy_app(vllm_url)
    # PROXY_HOST: set to 0.0.0.0 in k8s so ClusterIP routing reaches the pod.
    # Defaults to 127.0.0.1 (loopback-only) when running on the host.
    import os as _os

    host = _os.environ.get("PROXY_HOST", "127.0.0.1")
    uvicorn.run(
        app,
        host=host,
        port=proxy_port,
        log_level="warning",
        timeout_keep_alive=600,
    )


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PROXY_PORT
    vllm = sys.argv[2] if len(sys.argv) > 2 else _get_vllm_url()
    run_proxy(vllm, port)
