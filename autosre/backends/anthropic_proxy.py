"""Anthropic-to-OpenAI API proxy for vLLM.

Translates Anthropic Messages API (/v1/messages) to OpenAI Chat Completions
API (/v1/chat/completions) so Claude Code can talk to vLLM backends.

Handles: messages, system prompts, tool definitions, tool_use/tool_result
blocks, and streaming.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
import time
import uuid
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from pathlib import Path

import click
import httpx
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request  # noqa: TC002 - used at runtime
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

from autosre.backends.anthropic_stream import _build_sse_event, _handle_streaming
from autosre.config import get_vllm_url as _get_vllm_url


def _resolve_run_id(header_run_id: str) -> str:
    """Eval run id recorded on a proxy log row.

    The eval launcher carries the id ON THE REQUEST (an
    ``x-autosre-run-id`` header injected via ANTHROPIC_CUSTOM_HEADERS)
    because this proxy normally runs in a k3s pod: env vars set on the
    claude subprocess never reach this process. The env fallback keeps
    host-mode (same-environment) proxies working.
    """
    return header_run_id or os.environ.get("AUTOSRE_RUN_ID", "")


def _repair_tool_json(raw: str) -> str:
    """Attempt to repair common JSON issues from local models.

    Local models sometimes produce:
    - Trailing commas before } or ]
    - Single-quoted strings
    - Unquoted keys
    - Truncated JSON (missing closing braces)
    """
    import re

    s = raw.strip()
    s = re.sub(r",\s*([}\]])", r"\1", s)
    # Balance braces - append missing closing braces/brackets
    opens = s.count("{") - s.count("}")
    s += "}" * max(0, opens)
    opens = s.count("[") - s.count("]")
    s += "]" * max(0, opens)
    return s


def _convert_tools_to_openai(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert Anthropic tool definitions to OpenAI function format."""
    openai_tools = []
    for tool in tools:
        openai_tools.append(
            {
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool.get("description", ""),
                    "parameters": tool.get("input_schema", {}),
                },
            }
        )
    return openai_tools


def _convert_content_to_openai(content: str | list[dict[str, Any]]) -> str | list[dict[str, Any]]:
    """Convert Anthropic content blocks to OpenAI format."""
    if isinstance(content, str):
        return content

    # For simple text-only content, return as string
    if len(content) == 1 and content[0].get("type") == "text":
        return str(content[0]["text"])

    # Multi-part content (text + images)
    parts: list[dict[str, Any]] = []
    for block in content:
        if block.get("type") == "text":
            parts.append({"type": "text", "text": block["text"]})
        elif block.get("type") == "image":
            source = block.get("source", {})
            if source.get("type") == "base64":
                parts.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{source.get('media_type', 'image/png')};base64,{source['data']}",
                        },
                    }
                )
    return parts


def _convert_messages_to_openai(
    messages: list[dict[str, Any]],
    system: str | list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Convert Anthropic messages to OpenAI chat format."""
    openai_messages: list[dict[str, Any]] = []

    # System message
    if system:
        if isinstance(system, str):
            openai_messages.append({"role": "system", "content": system})
        elif isinstance(system, list):
            text_parts = [b["text"] for b in system if b.get("type") == "text"]
            openai_messages.append({"role": "system", "content": "\n\n".join(text_parts)})

    for msg in messages:
        role = msg["role"]
        content = msg.get("content")

        if role == "user":
            if isinstance(content, str):
                openai_messages.append({"role": "user", "content": content})
            elif isinstance(content, list):
                # Check for tool_result blocks (these become separate messages in OpenAI)
                tool_results = [b for b in content if b.get("type") == "tool_result"]
                other_blocks = [b for b in content if b.get("type") != "tool_result"]

                # role=tool messages MUST directly follow the assistant
                # tool_calls message - OpenAI rejects an interposed user
                # message, and Claude Code routinely appends system-reminder
                # text after tool_result in the same turn. Emit tool results
                # first, then the residual user content.
                for tr in tool_results:
                    tr_content = tr.get("content", "")
                    if isinstance(tr_content, list):
                        tr_content = "\n".join(
                            b.get("text", "") for b in tr_content if b.get("type") == "text"
                        )
                    openai_messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tr.get("tool_use_id", ""),
                            "content": str(tr_content),
                        }
                    )

                if other_blocks:
                    converted = _convert_content_to_openai(other_blocks)
                    openai_messages.append({"role": "user", "content": converted})

        elif role == "assistant":
            if isinstance(content, str):
                openai_messages.append({"role": "assistant", "content": content})
            elif isinstance(content, list):
                # Separate text and tool_use blocks
                text_parts = []
                tool_calls = []
                for block in content:
                    if block.get("type") == "text":
                        text_parts.append(block["text"])
                    elif block.get("type") == "tool_use":
                        tool_calls.append(
                            {
                                "id": block.get("id", f"call_{uuid.uuid4().hex[:8]}"),
                                "type": "function",
                                "function": {
                                    "name": block["name"],
                                    "arguments": json.dumps(block.get("input", {})),
                                },
                            }
                        )

                assistant_msg: dict[str, Any] = {"role": "assistant"}
                if text_parts:
                    assistant_msg["content"] = "\n".join(text_parts)
                else:
                    assistant_msg["content"] = None
                if tool_calls:
                    assistant_msg["tool_calls"] = tool_calls
                openai_messages.append(assistant_msg)

    return openai_messages


def _convert_openai_response_to_anthropic(
    openai_resp: dict[str, Any],
    model: str,
) -> dict[str, Any]:
    """Convert OpenAI chat completion response to Anthropic Messages format."""
    choice = openai_resp["choices"][0]
    message = choice["message"]

    content: list[dict[str, Any]] = []

    if message.get("content"):
        # Strip <think>...</think> blocks from reasoning models
        text = message["content"]
        import re

        text = re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL)
        if text.strip():
            content.append({"type": "text", "text": text})
    elif os.environ.get("AUTOSRE_SURFACE_REASONING") == "1" and message.get("reasoning"):
        # Fix 3 (2026-05-23): When the model put everything in `reasoning` and
        # never emitted final content, surface the reasoning so the caller at
        # least sees what the model was thinking. Lossy (the inner monologue
        # is verbose and never reaches a real answer) but better than empty.
        reasoning_text = str(message["reasoning"]).strip()
        if reasoning_text:
            content.append({"type": "text", "text": reasoning_text})

    if message.get("tool_calls"):
        for tc in message["tool_calls"]:
            func = tc["function"]
            try:
                input_data = json.loads(func["arguments"])
            except json.JSONDecodeError, TypeError:
                # Local models emit broken JSON at times; repair the common issues.
                try:
                    input_data = json.loads(_repair_tool_json(func.get("arguments", "{}")))
                except json.JSONDecodeError, TypeError:
                    input_data = {"raw": func.get("arguments", "")}

            content.append(
                {
                    "type": "tool_use",
                    "id": tc.get("id", f"toolu_{uuid.uuid4().hex[:12]}"),
                    "name": func["name"],
                    "input": input_data,
                }
            )

    finish = choice.get("finish_reason", "stop")
    stop_reason_map = {
        "stop": "end_turn",
        "length": "max_tokens",
        "tool_calls": "tool_use",
    }
    stop_reason = stop_reason_map.get(finish, "end_turn")

    usage = openai_resp.get("usage", {})

    return {
        "id": f"msg_{uuid.uuid4().hex[:24]}",
        "type": "message",
        "role": "assistant",
        "content": content or [{"type": "text", "text": ""}],
        "model": model,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": usage.get("prompt_tokens", 0),
            "output_tokens": usage.get("completion_tokens", 0),
        },
    }


def _rotated_log_path(log_path: Path, file_date: str) -> Path:
    """Unique rotation target for the request log.

    The base name is ``proxy-requests.<date>.jsonl``; when that already
    exists (the 100MB size trigger can fire more than once per day, and a
    same-day size rotation can collide with the midnight date rotation) a
    numeric suffix is added. POSIX ``rename`` silently replaces the target,
    so renaming onto an existing rotated file would discard it.
    """
    rotated = log_path.with_suffix(f".{file_date}.jsonl")
    counter = 1
    while rotated.exists():
        rotated = log_path.with_suffix(f".{file_date}.{counter}.jsonl")
        counter += 1
    return rotated


def create_proxy_app(vllm_url: str) -> Starlette:
    """Create the proxy Starlette application."""

    # ── Request logger (async, non-blocking) ──────────────────
    import asyncio

    from autosre.metrics import PROXY_LOG_PATH as _log_path

    _log_path.parent.mkdir(parents=True, exist_ok=True)
    _log_queue: asyncio.Queue[str] = asyncio.Queue(maxsize=2000)

    async def _log_writer() -> None:
        """Background task: drain queue to JSONL file."""
        _cleanup_counter = 0
        while True:
            line = await _log_queue.get()
            try:
                # Rotate if >100MB or date changed
                if _log_path.exists():
                    stat = _log_path.stat()
                    import time as _t

                    file_date = _t.strftime("%Y-%m-%d", _t.localtime(stat.st_mtime))
                    today = _t.strftime("%Y-%m-%d")
                    if stat.st_size > 100_000_000 or file_date != today:
                        _log_path.rename(_rotated_log_path(_log_path, file_date))
                with _log_path.open("a") as f:
                    f.write(line + "\n")

                # Cleanup rotated files older than 7 days (check every ~100 writes)
                _cleanup_counter += 1
                if _cleanup_counter >= 100:
                    _cleanup_counter = 0
                    import time as _t

                    cutoff = _t.time() - 7 * 86400
                    for old in _log_path.parent.glob("proxy-requests.*.jsonl"):
                        try:
                            if old.stat().st_mtime < cutoff:
                                old.unlink()
                        except Exception:
                            pass
            except Exception:
                pass

    def _classify_source(messages: list[Any], max_tokens: int) -> str:  # noqa: ARG001
        """Classify request source.

        All requests through this proxy are from Claude Code (coding agent).
        Meeting-scribe talks directly to vLLM, so its requests never pass here.
        """
        return "coding"

    def _prompt_prefix(messages: list[Any], limit: int = 100) -> str:
        """Extract first N chars of the user prompt."""
        for m in reversed(messages):
            if m.get("role") == "user":
                content = m.get("content", "")
                if isinstance(content, list):
                    texts = [
                        b.get("text", "")
                        for b in content
                        if isinstance(b, dict) and b.get("type") == "text"
                    ]
                    content = " ".join(texts)
                return str(content)[:limit]
        return ""

    def _enqueue_log(
        model: str,
        messages: list[Any],
        max_tokens: int,
        input_tokens: int,
        output_tokens: int,
        elapsed_ms: float,
        response_text: str = "",
        stream: bool = False,
        tools_count: int = 0,
        has_thinking: bool = False,
        header_run_id: str = "",
    ) -> None:
        """Non-blocking enqueue of a log entry."""
        import time as _t

        tps = output_tokens / (elapsed_ms / 1000) if elapsed_ms > 0 and output_tokens > 0 else 0
        source = _classify_source(messages, max_tokens)
        msg_count = len(messages)

        # The eval runner tags every proxy row produced during a given
        # (run, suite) so it can be sliced out later; see _resolve_run_id.
        # When absent (normal interactive use) the field is empty string,
        # which keeps downstream jq/grep queries trivial.
        run_id = _resolve_run_id(header_run_id)

        entry = json.dumps(
            {
                "ts": _t.time(),
                "model": model,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "elapsed_ms": round(elapsed_ms, 1),
                "tps": round(tps, 1),
                "max_tokens": max_tokens,
                "source": source,
                "stream": stream,
                "tools": tools_count,
                "thinking": has_thinking,
                "messages": msg_count,
                "prompt_prefix": _prompt_prefix(messages),
                "response_prefix": response_text[:200],
                # Eval chat-recovery needs the whole final text (a findings
                # JSON blob never fits in the 200-char display prefix). Only
                # written when an eval run is active so the interactive log
                # stays small.
                "response_full": response_text[:16000] if run_id else "",
                "run_id": run_id,
            }
        )
        with contextlib.suppress(asyncio.QueueFull):
            _log_queue.put_nowait(entry)  # Drop rather than block

    _log_writer_task: asyncio.Task[None] | None = None

    async def _ensure_log_writer() -> None:
        nonlocal _log_writer_task
        if _log_writer_task is None or _log_writer_task.done():
            _log_writer_task = asyncio.create_task(_log_writer())

    async def handle_messages(request: Request) -> JSONResponse | StreamingResponse:
        """Handle POST /v1/messages - the Anthropic Messages API endpoint."""
        body = await request.json()
        # Eval run id carried on the request itself (see _resolve_run_id).
        header_run_id = request.headers.get("x-autosre-run-id", "")

        model = body.get("model", "")
        messages = body.get("messages", [])
        system = body.get("system")
        max_tokens = body.get("max_tokens", 4096)
        temperature = body.get("temperature", 0.0)
        tools = body.get("tools", [])
        stream = body.get("stream", False)
        top_p = body.get("top_p")
        stop_sequences = body.get("stop_sequences")

        # Cap max_tokens to fit within model context.
        # Query model's actual max context, cache it. We stash the value on
        # the function object itself as a simple singleton; mypy doesn't
        # model arbitrary attribute attachment to Callables, so cast around
        # it explicitly.
        async def _probe_vllm_model() -> tuple[int, str]:
            """Fetch ``(max_model_len, model id)`` from vLLM /v1/models."""
            try:
                async with httpx.AsyncClient(timeout=5) as ctx_client:
                    r = await ctx_client.get(f"{vllm_url}/v1/models")
                    data = r.json()["data"][0]
                    return data.get("max_model_len", 131072), data.get("id", "")
            except Exception:
                return 131072, ""

        model_max_ctx = cast("int", getattr(handle_messages, "_max_ctx", 0))
        vllm_model_id = cast("str", getattr(handle_messages, "_vllm_model_id", ""))
        if not model_max_ctx or not vllm_model_id:
            model_max_ctx, vllm_model_id = await _probe_vllm_model()
            setattr(handle_messages, "_max_ctx", model_max_ctx)  # noqa: B010
            setattr(handle_messages, "_vllm_model_id", vllm_model_id)  # noqa: B010

        # Whatever Claude Code thinks the model is, the proxy ALWAYS forwards
        # to the single model vLLM has loaded. Without this rewrite, Claude
        # Code's internal `[1m]` suffix decoration (or any unknown-to-vLLM id)
        # causes vLLM to 404 the request, the orchestrator bails before any
        # inference, and the systemd unit respawns in a tight loop.

        # Estimate input tokens from full message payload size.
        # JSON-serialized messages include keys, brackets, tool schemas etc.
        # Using ~3 chars/token on the full JSON is more accurate than content-only.
        # Get the EXACT input token count from vLLM /tokenize. The chars/N
        # heuristic underestimated JSON-tool-schema prompts by ~40% on autoswe
        # (60k chars but 39k tokens - ratio 1.5, not 2.5). A wrong cap there
        # wedged the orchestrator with HTTP 400 from vLLM. The /tokenize call
        # adds a sub-ms loopback roundtrip; cheap compared to a wedged loop.
        input_estimate = 0
        try:
            openai_messages_for_count = _convert_messages_to_openai(messages, system)
            tok_body: dict[str, Any] = {
                "model": vllm_model_id,
                "messages": openai_messages_for_count,
            }
            # Tools serialize INTO the prompt at chat-template time; without
            # them /tokenize undercounts by the entire serialized schema -
            # for autoswe (10+ tools, ~6-8k template tokens) that
            # undercount alone overshot the context cap. Always pass tools.
            if tools:
                tok_body["tools"] = _convert_tools_to_openai(tools)
            async with httpx.AsyncClient(timeout=5) as tok_client:
                tok_resp = await tok_client.post(
                    f"{vllm_url}/tokenize",
                    json=tok_body,
                )
                if tok_resp.status_code == 200:
                    input_estimate = int(tok_resp.json().get("count", 0))
        except Exception:
            input_estimate = 0
        if input_estimate <= 0:
            # Fallback: chars/2.5 estimate. Same fragile heuristic as before,
            # but only used if /tokenize is unavailable.
            payload_chars = len(json.dumps(messages)) + len(json.dumps(system or ""))
            input_estimate = int(payload_chars / 2.5)
        # Reserve a generous safety margin (5% of context or 256 tokens, whichever
        # is larger) for tokenizer-variance, EOS tokens, and any forwarding overhead.
        safety_margin = max(256, model_max_ctx // 20)
        available = max(1024, model_max_ctx - input_estimate - safety_margin)
        # Hard ceiling: never request more output than half the context.
        # Belt + suspenders against any /tokenize drift.
        max_tokens = min(max_tokens, available, model_max_ctx // 2)

        # Build OpenAI request.
        #
        # Priority ordering on the shared vLLM coder (lower value = higher
        # priority in vLLM `--scheduling-policy=priority`):
        #
        # -10 meeting-scribe live translation (translate_vllm.py:155)
        # 10 Claude Code coding agent (this file)
        #
        # Plan-review work is owned by the plan-review-loop@claude-code-recipes
        # marketplace plugin, not by autosre. The plugin's local provider does
        # not pin a vLLM priority on its requests, so review traffic falls in
        # at the default and is naturally preempted by translation. Keep
        # coding strictly above -10 so every live-translation request
        # preempts Claude Code when the GPU is busy. Do NOT use 0 - it is
        # the vLLM default for requests that omit the field, which makes it
        # ambiguous with third-party clients that never set priority.
        openai_req: dict[str, Any] = {
            "model": vllm_model_id or model,
            "messages": _convert_messages_to_openai(messages, system),
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": stream,
            "priority": 10,
        }

        # Qwen3 reasoning models with --reasoning-parser=qwen3 emit everything
        # as `reasoning` and leave message.content empty unless the request
        # explicitly disables thinking mode. A/B/C/D variant test on 2026-05-23
        # proved this is the only fix that yields user-visible answers: 4 tokens
        # for "17*23" -> "391" in content (thinking off) vs 200+ tokens of
        # unfinished reasoning with empty content (thinking on default).
        # Production default is OFF; set AUTOSRE_ENABLE_THINKING=1 to opt back in.
        if os.environ.get("AUTOSRE_ENABLE_THINKING") != "1":
            ctk = openai_req.setdefault("chat_template_kwargs", {})
            ctk["enable_thinking"] = False

        if stream:
            openai_req["stream_options"] = {"include_usage": True}

        if tools:
            openai_req["tools"] = _convert_tools_to_openai(tools)

        if top_p is not None:
            openai_req["top_p"] = top_p

        if stop_sequences:
            openai_req["stop"] = stop_sequences

        async def _refresh_model_after_404() -> str:
            """Re-resolve the vLLM model id after an upstream 404.

            ``autosre model swap`` replaces the loaded model without
            restarting the proxy, so the cached id goes stale and vLLM 404s
            every request until the proxy is bounced. Returns the fresh id
            (and updates the cache + the in-flight request) when /v1/models
            reports a different model, or "" when a retry would be pointless.
            The happy path never reaches here, so it stays zero extra
            round-trips.
            """
            fresh_ctx, fresh_id = await _probe_vllm_model()
            if not fresh_id or fresh_id == openai_req["model"]:
                return ""
            setattr(handle_messages, "_max_ctx", fresh_ctx)  # noqa: B010
            setattr(handle_messages, "_vllm_model_id", fresh_id)  # noqa: B010
            openai_req["model"] = fresh_id
            openai_req["max_tokens"] = min(openai_req["max_tokens"], fresh_ctx // 2)
            return fresh_id

        anthropic_msg_id = f"msg_{uuid.uuid4().hex[:24]}"
        _request_t0 = time.monotonic()

        await _ensure_log_writer()

        if stream:
            client = httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=10.0))
            try:
                openai_resp = await client.send(
                    client.build_request(
                        "POST",
                        f"{vllm_url}/v1/chat/completions",
                        json=openai_req,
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

            if openai_resp.status_code == 404:
                # Likely a stale cached model id after `autosre model swap`:
                # re-resolve from /v1/models and retry once with the fresh id.
                await openai_resp.aread()
                await openai_resp.aclose()
                if await _refresh_model_after_404():
                    try:
                        openai_resp = await client.send(
                            client.build_request(
                                "POST",
                                f"{vllm_url}/v1/chat/completions",
                                json=openai_req,
                            ),
                            stream=True,
                        )
                    except httpx.TransportError:
                        # Same widening as above: close the client on
                        # connect timeouts too, not just refused connects.
                        await client.aclose()
                        return JSONResponse(
                            {
                                "error": {
                                    "type": "server_error",
                                    "message": "vLLM backend unreachable",
                                }
                            },
                            status_code=502,
                        )

            if openai_resp.status_code != 200:
                # Surface upstream errors (context overflow, model-load
                # failures) instead of streaming an apparently successful
                # EMPTY completion. Mirrors the non-streaming branch below
                # and the same guard in codex_proxy.
                err_text = (await openai_resp.aread()).decode("utf-8", errors="replace")
                await openai_resp.aclose()
                await client.aclose()
                return JSONResponse(
                    {"error": {"type": "api_error", "message": err_text}},
                    status_code=openai_resp.status_code,
                )

            async def stream_and_close() -> Any:
                _stream_tokens = 0
                _stream_input = 0
                _has_thinking = False
                _upstream_failed = False
                try:
                    try:
                        async for chunk in _handle_streaming(
                            openai_resp, model, anthropic_msg_id, input_estimate
                        ):
                            if '"text_delta"' in chunk or '"input_json_delta"' in chunk:
                                _stream_tokens += 1
                            if '"thinking"' in chunk:
                                _has_thinking = True
                            # Usage lives in message_delta, populated by stream_options
                            if '"output_tokens"' in chunk:
                                try:
                                    evt_data = json.loads(chunk.split("data: ", 1)[1])
                                    u = evt_data.get("usage", {})
                                    if u.get("output_tokens"):
                                        _stream_tokens = u["output_tokens"]
                                    if u.get("input_tokens"):
                                        _stream_input = u["input_tokens"]
                                except Exception:
                                    pass
                            yield chunk
                    except (
                        httpx.RemoteProtocolError,
                        httpx.ReadError,
                        httpx.ReadTimeout,
                        httpx.StreamError,
                    ) as exc:
                        # vLLM dropped the connection mid-stream - common when
                        # priority preemption evicts a running request, or when
                        # concurrent load stalls streaming (vllm#36826).
                        # Terminate the SSE stream cleanly so Claude Code sees a
                        # legitimate end-of-stream instead of a raw socket close,
                        # which undici surfaces as "socket connection was closed
                        # unexpectedly".
                        _upstream_failed = True
                        yield _build_sse_event(
                            "message_delta",
                            {
                                "type": "message_delta",
                                "delta": {
                                    "stop_reason": "end_turn",
                                    "stop_sequence": None,
                                },
                                "usage": {"output_tokens": _stream_tokens},
                            },
                        )
                        yield _build_sse_event(
                            "message_stop",
                            {
                                "type": "message_stop",
                                "upstream_error": f"{type(exc).__name__}: {exc}",
                            },
                        )
                finally:
                    _enqueue_log(
                        model=model,
                        messages=messages,
                        max_tokens=max_tokens,
                        input_tokens=_stream_input,
                        output_tokens=_stream_tokens,
                        elapsed_ms=(time.monotonic() - _request_t0) * 1000,
                        stream=True,
                        tools_count=len(tools),
                        has_thinking=_has_thinking,
                        header_run_id=header_run_id,
                    )
                    with contextlib.suppress(Exception):
                        await openai_resp.aclose()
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
                openai_resp = await client.post(
                    f"{vllm_url}/v1/chat/completions",
                    json=openai_req,
                )
                if openai_resp.status_code == 404 and await _refresh_model_after_404():
                    # Stale cached model id after a model swap - retry once.
                    openai_resp = await client.post(
                        f"{vllm_url}/v1/chat/completions",
                        json=openai_req,
                    )
            except httpx.TransportError:
                # Widened from ConnectError so connect timeouts also get the
                # 502 envelope (client is context-managed here, no leak).
                return JSONResponse(
                    {"error": {"type": "server_error", "message": "vLLM backend unreachable"}},
                    status_code=502,
                )

        if openai_resp.status_code != 200:
            return JSONResponse(
                {"error": {"type": "api_error", "message": openai_resp.text}},
                status_code=openai_resp.status_code,
            )

        openai_data = openai_resp.json()
        elapsed_ms = (time.monotonic() - _request_t0) * 1000
        usage = openai_data.get("usage", {})
        response_text = ""
        has_thinking = False
        choices = openai_data.get("choices", [])
        if choices:
            msg = choices[0].get("message", {})
            response_text = msg.get("content", "") or ""
            has_thinking = bool(msg.get("reasoning"))
        _enqueue_log(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
            elapsed_ms=elapsed_ms,
            response_text=response_text,
            stream=False,
            tools_count=len(tools),
            has_thinking=has_thinking,
            header_run_id=header_run_id,
        )

        return JSONResponse(
            _convert_openai_response_to_anthropic(openai_data, model),
        )

    async def handle_health(request: Request) -> JSONResponse:  # noqa: ARG001
        """Health check - proxy itself is always healthy if it can respond.

        Backend status is reported separately so the TUI can distinguish
        'proxy up, backend loading' from 'proxy down'.
        """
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

    async def handle_models(_request: Request) -> JSONResponse:
        """Advertise a Claude Code-recognized label for the local vLLM.

        Claude Code validates ``--model`` against its own built-in registry.
        Passing the raw vLLM model id (e.g. ``nvidia/Qwen3.6-35B-A3B-NVFP4``)
        or an autosre recipe key (``qwen3.6-nvfp4-coding``) fails that validation.
        All inference is local regardless - this endpoint just gives the
        autosre claude wrapper a label that Claude Code's picker accepts.

        Override the advertised label with ``AUTOSRE_PROXY_CLAUDE_LABEL``.
        Default: the Sonnet-tier label from ``autosre.models.SONNET`` (Sonnet,
        not Opus per operator directive 2026-05-23).
        """
        from autosre.models import SONNET

        label = os.environ.get("AUTOSRE_PROXY_CLAUDE_LABEL", SONNET)
        # Best-effort: include the actual vLLM model in metadata for audit.
        actual = ""
        try:
            async with httpx.AsyncClient(timeout=2) as client:
                r = await client.get(f"{vllm_url}/v1/models")
                if r.status_code == 200:
                    data = r.json().get("data") or []
                    if data:
                        actual = str(data[0].get("id") or "")
        except Exception:
            pass
        return JSONResponse(
            {
                "object": "list",
                "data": [
                    {
                        "id": label,
                        "object": "model",
                        "owned_by": "autosre-proxy",
                        "metadata": {"actual_local_model": actual},
                    }
                ],
            }
        )

    return Starlette(
        routes=[
            Route("/v1/messages", handle_messages, methods=["POST"]),
            Route("/v1/models", handle_models, methods=["GET"]),
            Route("/health", handle_health, methods=["GET"]),
        ],
    )


def run_proxy(
    vllm_url: str | None = None,
    proxy_port: int = 8011,
) -> None:
    """Run the Anthropic proxy server."""
    if vllm_url is None:
        vllm_url = _get_vllm_url()
    click.echo(f"Anthropic proxy: :{proxy_port} -> {vllm_url}")
    click.echo(f"Claude Code URL: http://localhost:{proxy_port}")

    app = create_proxy_app(vllm_url)
    # PROXY_HOST: set to 0.0.0.0 in k8s so ClusterIP routing reaches the pod.
    # Defaults to 127.0.0.1 (loopback-only) when running on the host.
    host = os.environ.get("PROXY_HOST", "127.0.0.1")
    # timeout_keep_alive: undici (Claude Code's HTTP client) holds idle
    # keep-alive sockets in its pool and reuses them for the next request.
    # uvicorn's default 5s idle close races undici's reuse attempt and surfaces
    # as "socket connection was closed unexpectedly" on the client. Bump well
    # above any reasonable inter-request gap so the server never closes first.
    uvicorn.run(
        app,
        host=host,
        port=proxy_port,
        log_level="warning",
        timeout_keep_alive=600,
    )


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8011
    vllm = sys.argv[2] if len(sys.argv) > 2 else _get_vllm_url()
    run_proxy(vllm, port)
