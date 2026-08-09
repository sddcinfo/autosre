"""Tests for the Codex Responses-API → Chat-Completions proxy.

The two-turn integration tests (TestTwoTurnReplay) are the regression
net for openai/codex#12669 and the request-side `function_call` mapping
flagged by the iteration-3 plan review: a naive implementation can pass
first-turn smoke yet drop the replayed assistant tool call on turn 2.
"""

from __future__ import annotations

import json
import re
from typing import Any

import httpx
import pytest
from starlette.testclient import TestClient

from autosre.backends import codex_proxy


def _parse_sse_chunks(yielded: list[str]) -> list[tuple[str, dict[str, Any]]]:
    """Flatten a list of yielded strings (each possibly containing >1 SSE
    event) into a list of (event_name, parsed_data) pairs in order."""
    out: list[tuple[str, dict[str, Any]]] = []
    blob = "".join(yielded)
    for block in blob.split("\n\n"):
        if not block.strip():
            continue
        lines = block.split("\n")
        event = ""
        data = ""
        for ln in lines:
            if ln.startswith("event: "):
                event = ln[len("event: ") :]
            elif ln.startswith("data: "):
                data = ln[len("data: ") :]
        if event:
            out.append((event, json.loads(data) if data else {}))
    return out


# ─────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────


def _chat_resp(
    *,
    content: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    reasoning: str | None = None,
    finish_reason: str = "stop",
) -> dict[str, Any]:
    """Build a synthetic Chat Completions response."""
    msg: dict[str, Any] = {"role": "assistant"}
    if content is not None:
        msg["content"] = content
    if tool_calls is not None:
        msg["tool_calls"] = tool_calls
    if reasoning is not None:
        msg["reasoning_content"] = reasoning
    return {
        "id": "stub",
        "object": "chat.completion",
        "model": "stub-model",
        "choices": [{"message": msg, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
    }


def _install_upstream(
    monkeypatch: pytest.MonkeyPatch,
    chat_responses: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Patch the proxy's upstream POST and capture the Chat payloads it sends.

    Returns a list that will be populated with each captured `json=`
    kwarg in call order. `chat_responses` is consumed FIFO - pass one
    entry per expected upstream POST.
    """
    captured: list[dict[str, Any]] = []
    responses = list(chat_responses)

    async def _fake_post(self, url, **kwargs):  # type: ignore[no-untyped-def]
        captured.append(kwargs.get("json", {}))
        if not responses:
            return httpx.Response(500, json={"error": "no more stubbed responses"})
        return httpx.Response(200, json=responses.pop(0))

    monkeypatch.setattr(httpx.AsyncClient, "post", _fake_post, raising=False)
    return captured


def _post_responses(app: Any, body: dict[str, Any]) -> dict[str, Any]:
    with TestClient(app) as client:
        resp = client.post("/v1/responses", json=body)
        assert resp.status_code == 200, resp.text
        return resp.json()


# ─────────────────────────────────────────────────────────────────────
# 1. Item-shape (non-streaming)
# ─────────────────────────────────────────────────────────────────────


class TestItemShape:
    """The proxy must wrap text in a `message` item with id + status."""

    def test_text_only_wraps_in_message(self, monkeypatch):
        _install_upstream(monkeypatch, [_chat_resp(content="hello world")])
        app = codex_proxy.create_proxy_app("http://stub-vllm:8000")

        out = _post_responses(
            app,
            {"model": "m", "input": [{"role": "user", "content": "hi"}]},
        )

        assert out["object"] == "response"
        assert out["status"] == "completed"
        assert len(out["output"]) == 1
        item = out["output"][0]
        assert item["type"] == "message"
        assert re.match(r"^msg_", item["id"])
        assert item["status"] == "completed"
        assert item["role"] == "assistant"
        assert item["content"] == [
            {"type": "output_text", "text": "hello world", "annotations": []}
        ]

    def test_function_call_carries_id_and_call_id(self, monkeypatch):
        chat_resp = _chat_resp(
            content=None,
            tool_calls=[
                {
                    "id": "call_xyz",
                    "type": "function",
                    "function": {"name": "shell", "arguments": '{"cmd":"ls"}'},
                }
            ],
            finish_reason="tool_calls",
        )
        _install_upstream(monkeypatch, [chat_resp])
        app = codex_proxy.create_proxy_app("http://stub-vllm:8000")

        out = _post_responses(
            app,
            {
                "model": "m",
                "input": [{"role": "user", "content": "list files"}],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "shell",
                            "parameters": {"type": "object"},
                        },
                    }
                ],
            },
        )

        fc_items = [it for it in out["output"] if it["type"] == "function_call"]
        assert len(fc_items) == 1
        fc = fc_items[0]
        assert re.match(r"^fc_", fc["id"])
        assert fc["call_id"] == "call_xyz"  # upstream id passed through verbatim
        assert fc["name"] == "shell"
        assert fc["arguments"] == '{"cmd":"ls"}'
        assert fc["status"] == "completed"

    def test_reasoning_emitted_before_message(self, monkeypatch):
        chat_resp = _chat_resp(content="answer", reasoning="thinking step by step")
        _install_upstream(monkeypatch, [chat_resp])
        app = codex_proxy.create_proxy_app("http://stub-vllm:8000")

        out = _post_responses(app, {"model": "m", "input": [{"role": "user", "content": "q"}]})

        types = [it["type"] for it in out["output"]]
        assert types[0] == "reasoning"
        assert types[1] == "message"
        rs = out["output"][0]
        assert re.match(r"^rs_", rs["id"])
        assert rs["summary"][0]["text"] == "thinking step by step"


# ─────────────────────────────────────────────────────────────────────
# 2. Two-turn replay - the codex#12669 regression net
# ─────────────────────────────────────────────────────────────────────


class TestTwoTurnReplay:
    """Capture the Chat payload sent on turn 2 and assert exact shape."""

    def test_plain_assistant_replay(self, monkeypatch):
        captured = _install_upstream(
            monkeypatch,
            [
                _chat_resp(content="hi back"),  # turn 1
                _chat_resp(content="continuing"),  # turn 2
            ],
        )
        app = codex_proxy.create_proxy_app("http://stub-vllm:8000")

        # Turn 1
        turn1 = _post_responses(
            app, {"model": "m", "input": [{"role": "user", "content": "hello"}]}
        )
        assistant_item = next(it for it in turn1["output"] if it["type"] == "message")

        # Turn 2 - replay the assistant item verbatim
        _post_responses(
            app,
            {
                "model": "m",
                "input": [
                    {"role": "user", "content": "hello"},
                    assistant_item,
                    {"role": "user", "content": "and now?"},
                ],
            },
        )

        # Assert the second upstream Chat call had the right messages[]
        assert len(captured) == 2
        turn2_msgs = captured[1]["messages"]
        assert turn2_msgs == [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi back"},
            {"role": "user", "content": "and now?"},
        ]
        # Specifically: no `tool_calls` key on the assistant turn when none were used
        assert "tool_calls" not in turn2_msgs[1]

    def test_tool_call_replay_preserves_call_binding(self, monkeypatch):
        """The exact gap from review iteration 3.

        Replayed assistant `function_call` input items must map back to a
        Chat `assistant` message carrying `tool_calls[]`, and the
        `call_id` round-trips so the subsequent `tool` message resolves.
        """
        turn1_chat = _chat_resp(
            content=None,
            tool_calls=[
                {
                    "id": "call_xyz",
                    "type": "function",
                    "function": {"name": "shell", "arguments": '{"cmd":"ls"}'},
                }
            ],
            finish_reason="tool_calls",
        )
        turn2_chat = _chat_resp(content="files: a.txt b.txt")
        captured = _install_upstream(monkeypatch, [turn1_chat, turn2_chat])
        app = codex_proxy.create_proxy_app("http://stub-vllm:8000")

        # Turn 1
        turn1 = _post_responses(
            app,
            {
                "model": "m",
                "input": [{"role": "user", "content": "list files in cwd"}],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "shell",
                            "parameters": {"type": "object"},
                        },
                    }
                ],
            },
        )
        fc_item = next(it for it in turn1["output"] if it["type"] == "function_call")
        assert fc_item["call_id"] == "call_xyz"

        # Turn 2 - replay the function_call item + the tool output, then a new user turn.
        _post_responses(
            app,
            {
                "model": "m",
                "input": [
                    {"role": "user", "content": "list files in cwd"},
                    fc_item,
                    {
                        "type": "function_call_output",
                        "call_id": "call_xyz",
                        "output": "a.txt b.txt",
                    },
                    {"role": "user", "content": "now what?"},
                ],
            },
        )

        assert len(captured) == 2
        turn2_msgs = captured[1]["messages"]
        assert turn2_msgs == [
            {"role": "user", "content": "list files in cwd"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_xyz",
                        "type": "function",
                        "function": {
                            "name": "shell",
                            "arguments": '{"cmd":"ls"}',
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_xyz", "content": "a.txt b.txt"},
            {"role": "user", "content": "now what?"},
        ]
        # Specifically check the round-trip binding: call_id appears on
        # BOTH the assistant.tool_calls[0].id AND the tool.tool_call_id.
        assert turn2_msgs[1]["tool_calls"][0]["id"] == "call_xyz"
        assert turn2_msgs[2]["tool_call_id"] == "call_xyz"

    def test_grouping_assistant_text_plus_tool_call(self, monkeypatch):
        """Assistant text + adjacent function_call collapse into one message."""
        captured = _install_upstream(monkeypatch, [_chat_resp(content="ack")])
        app = codex_proxy.create_proxy_app("http://stub-vllm:8000")

        _post_responses(
            app,
            {
                "model": "m",
                "input": [
                    {"role": "user", "content": "go"},
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "thinking..."}],
                    },
                    {
                        "type": "function_call",
                        "id": "fc_abc",
                        "call_id": "call_abc",
                        "name": "shell",
                        "arguments": '{"cmd":"pwd"}',
                    },
                    {
                        "type": "function_call_output",
                        "call_id": "call_abc",
                        "output": "/tmp",
                    },
                    {"role": "user", "content": "ok"},
                ],
            },
        )

        msgs = captured[0]["messages"]
        # One coalesced assistant message carrying both content AND tool_calls
        assistant_msgs = [m for m in msgs if m["role"] == "assistant"]
        assert len(assistant_msgs) == 1
        assert assistant_msgs[0]["content"] == "thinking..."
        assert len(assistant_msgs[0]["tool_calls"]) == 1
        assert assistant_msgs[0]["tool_calls"][0]["id"] == "call_abc"


# ─────────────────────────────────────────────────────────────────────
# 3. Request translation edge cases
# ─────────────────────────────────────────────────────────────────────


class TestRequestTranslation:
    def test_instructions_become_leading_system(self, monkeypatch):
        captured = _install_upstream(monkeypatch, [_chat_resp(content="ok")])
        app = codex_proxy.create_proxy_app("http://stub-vllm:8000")

        _post_responses(
            app,
            {
                "model": "m",
                "instructions": "you are a helpful agent",
                "input": [{"role": "user", "content": "hi"}],
            },
        )
        msgs = captured[0]["messages"]
        assert msgs[0] == {"role": "system", "content": "you are a helpful agent"}
        assert msgs[1] == {"role": "user", "content": "hi"}

    def test_instructions_merge_with_leading_system_input(self, monkeypatch):
        captured = _install_upstream(monkeypatch, [_chat_resp(content="ok")])
        app = codex_proxy.create_proxy_app("http://stub-vllm:8000")

        _post_responses(
            app,
            {
                "model": "m",
                "instructions": "outer rule",
                "input": [
                    {"role": "system", "content": "inner rule"},
                    {"role": "user", "content": "hi"},
                ],
            },
        )
        systems = [m for m in captured[0]["messages"] if m["role"] == "system"]
        assert len(systems) == 1
        assert "outer rule" in systems[0]["content"]
        assert "inner rule" in systems[0]["content"]

    def test_tools_flat_form_normalized(self, monkeypatch):
        captured = _install_upstream(monkeypatch, [_chat_resp(content="ok")])
        app = codex_proxy.create_proxy_app("http://stub-vllm:8000")

        _post_responses(
            app,
            {
                "model": "m",
                "input": [{"role": "user", "content": "hi"}],
                "tools": [
                    {
                        "type": "function",
                        "name": "ping",
                        "parameters": {"type": "object", "properties": {}},
                    }
                ],
            },
        )
        tools = captured[0]["tools"]
        assert tools == [
            {
                "type": "function",
                "function": {
                    "name": "ping",
                    "description": "",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]

    def test_reasoning_input_items_dropped(self, monkeypatch):
        captured = _install_upstream(monkeypatch, [_chat_resp(content="ok")])
        app = codex_proxy.create_proxy_app("http://stub-vllm:8000")

        _post_responses(
            app,
            {
                "model": "m",
                "input": [
                    {"role": "user", "content": "hi"},
                    {
                        "type": "reasoning",
                        "id": "rs_old",
                        "summary": [{"type": "summary_text", "text": "old thought"}],
                    },
                    {"role": "user", "content": "next"},
                ],
            },
        )
        msgs = captured[0]["messages"]
        # Reasoning replay must not leak into prompt
        flat = json.dumps(msgs)
        assert "old thought" not in flat

    def test_reasoning_effort_sets_chat_template_kwargs(self, monkeypatch):
        captured = _install_upstream(monkeypatch, [_chat_resp(content="ok")])
        app = codex_proxy.create_proxy_app("http://stub-vllm:8000")

        _post_responses(
            app,
            {
                "model": "m",
                "input": [{"role": "user", "content": "hi"}],
                "reasoning": {"effort": "high"},
            },
        )
        assert captured[0].get("chat_template_kwargs") == {"enable_thinking": True}


# ─────────────────────────────────────────────────────────────────────
# 4. Streaming lifecycle
# ─────────────────────────────────────────────────────────────────────


class TestStreamingLifecycle:
    """The proxy must emit the full Responses SSE event sequence."""

    @pytest.mark.asyncio
    async def test_text_only_streaming_emits_full_lifecycle(self):
        """End-to-end shape against the generator without a live HTTP stub."""

        chunks = [
            'data: {"choices":[{"delta":{"content":"Hel"}}]}',
            'data: {"choices":[{"delta":{"content":"lo"}}]}',
            'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}',
            "data: [DONE]",
        ]

        class _FakeResp:
            async def aiter_lines(self):
                for ln in chunks:
                    yield ln

            async def aclose(self):
                pass

        yielded: list[str] = []
        async for evt in codex_proxy._stream_chat_to_responses(_FakeResp(), "m"):
            yielded.append(evt)

        events = _parse_sse_chunks(yielded)
        types = [e for e, _ in events]

        assert types[0] == "response.created"
        assert types[-1] == "response.completed"
        for required in (
            "response.output_item.added",
            "response.content_part.added",
            "response.output_text.delta",
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
        ):
            assert required in types, f"missing {required} in {types}"

        # Ordering invariants
        idx = {t: types.index(t) for t in set(types)}
        assert idx["response.output_item.added"] < idx["response.content_part.added"]
        assert idx["response.content_part.added"] < idx["response.output_text.delta"]
        assert idx["response.output_text.delta"] < idx["response.output_text.done"]
        assert idx["response.output_text.done"] < idx["response.content_part.done"]
        assert idx["response.content_part.done"] < idx["response.output_item.done"]
        assert idx["response.output_item.done"] < idx["response.completed"]

    @pytest.mark.asyncio
    async def test_response_completed_has_full_usage_and_output(self):
        """Regression net for the empirical loop bug: when ``usage.input_tokens``
        is missing from ``response.completed``, Codex prints ``stream
        disconnected before completion: failed to parse ResponseCompleted:
        missing field input_tokens`` and the model loops re-emitting the
        same content. Codex also needs the final ``output[]`` snapshot in
        the response object.
        """
        chunks = [
            'data: {"choices":[{"delta":{"content":"Hi"}}]}',
            'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}',
            # vLLM stream_options.include_usage final chunk
            (
                'data: {"choices":[],'
                '"usage":{"prompt_tokens":42,"completion_tokens":7,"total_tokens":49}}'
            ),
            "data: [DONE]",
        ]

        class _FakeResp:
            async def aiter_lines(self):
                for ln in chunks:
                    yield ln

            async def aclose(self):
                pass

        yielded = [evt async for evt in codex_proxy._stream_chat_to_responses(_FakeResp(), "m")]
        events = _parse_sse_chunks(yielded)
        completed = next(data for evt, data in events if evt == "response.completed")
        usage = completed["response"]["usage"]
        assert usage["input_tokens"] == 42
        assert usage["output_tokens"] == 7
        assert usage["total_tokens"] == 49
        out = completed["response"]["output"]
        msg = next(it for it in out if it["type"] == "message")
        assert msg["status"] == "completed"
        assert msg["content"][0]["text"] == "Hi"

    @pytest.mark.asyncio
    async def test_response_completed_synthesizes_total_when_missing(self):
        """Some vLLM images omit total_tokens - proxy must synthesize it
        so Codex never sees a partially-populated usage object."""
        chunks = [
            'data: {"choices":[{"delta":{"content":"ok"}}]}',
            'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}',
            'data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":5}}',
            "data: [DONE]",
        ]

        class _FakeResp:
            async def aiter_lines(self):
                for ln in chunks:
                    yield ln

            async def aclose(self):
                pass

        yielded = [evt async for evt in codex_proxy._stream_chat_to_responses(_FakeResp(), "m")]
        events = _parse_sse_chunks(yielded)
        completed = next(data for evt, data in events if evt == "response.completed")
        usage = completed["response"]["usage"]
        assert usage["input_tokens"] == 3
        assert usage["output_tokens"] == 5
        assert usage["total_tokens"] == 8  # synthesized

    @pytest.mark.asyncio
    async def test_tool_call_streaming_emits_function_call_events(self):
        chunks = [
            (
                'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_a",'
                '"function":{"name":"shell","arguments":"{\\"cmd\\":"}}]}}]}'
            ),
            (
                'data: {"choices":[{"delta":{"tool_calls":[{"index":0,'
                '"function":{"arguments":"\\"ls\\"}"}}]}}]}'
            ),
            'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}',
            "data: [DONE]",
        ]

        class _FakeResp:
            async def aiter_lines(self):
                for ln in chunks:
                    yield ln

            async def aclose(self):
                pass

        yielded: list[str] = []
        async for evt in codex_proxy._stream_chat_to_responses(_FakeResp(), "m"):
            yielded.append(evt)

        events = _parse_sse_chunks(yielded)
        types = [e for e, _ in events]

        assert "response.function_call_arguments.delta" in types
        assert "response.function_call_arguments.done" in types
        # Tool item closed before response.completed
        assert types.index("response.output_item.done") < types.index("response.completed")

        # Final function_call item from the last output_item.done
        last_done = next(
            data for evt, data in reversed(events) if evt == "response.output_item.done"
        )
        item = last_done["item"]
        assert item["type"] == "function_call"
        assert item["call_id"] == "call_a"
        assert item["name"] == "shell"
        assert item["arguments"] == '{"cmd":"ls"}'

    @pytest.mark.asyncio
    async def test_message_reopened_after_tool_call_starts_with_fresh_buffer(self):
        """text -> tool_call -> text must NOT duplicate the first text.

        The tool-call branch closes the open message item; subsequent
        content deltas reopen a NEW message item. A stale accumulated
        buffer would prepend the first item's text to the second item's
        output_text.done and to final_output in response.completed.
        """
        chunks = [
            'data: {"choices":[{"delta":{"content":"first"}}]}',
            (
                'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_a",'
                '"function":{"name":"shell","arguments":"{}"}}]}}]}'
            ),
            'data: {"choices":[{"delta":{"content":"second"}}]}',
            'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}',
            "data: [DONE]",
        ]

        class _FakeResp:
            async def aiter_lines(self):
                for ln in chunks:
                    yield ln

            async def aclose(self):
                pass

        yielded = [evt async for evt in codex_proxy._stream_chat_to_responses(_FakeResp(), "m")]
        events = _parse_sse_chunks(yielded)

        text_dones = [data for evt, data in events if evt == "response.output_text.done"]
        assert [d["text"] for d in text_dones] == ["first", "second"]

        completed = next(data for evt, data in events if evt == "response.completed")
        messages = [it for it in completed["response"]["output"] if it["type"] == "message"]
        assert [m["content"][0]["text"] for m in messages] == ["first", "second"]

    @pytest.mark.asyncio
    async def test_reasoning_reopened_after_tool_call_starts_with_fresh_buffer(self):
        """Same reset contract for the reasoning buffer."""
        chunks = [
            'data: {"choices":[{"delta":{"reasoning_content":"think-a"}}]}',
            (
                'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_a",'
                '"function":{"name":"shell","arguments":"{}"}}]}}]}'
            ),
            'data: {"choices":[{"delta":{"reasoning_content":"think-b"}}]}',
            'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}',
            "data: [DONE]",
        ]

        class _FakeResp:
            async def aiter_lines(self):
                for ln in chunks:
                    yield ln

            async def aclose(self):
                pass

        yielded = [evt async for evt in codex_proxy._stream_chat_to_responses(_FakeResp(), "m")]
        events = _parse_sse_chunks(yielded)

        completed = next(data for evt, data in events if evt == "response.completed")
        reasoning_items = [
            it for it in completed["response"]["output"] if it["type"] == "reasoning"
        ]
        texts = [it["summary"][0]["text"] for it in reasoning_items]
        assert texts == ["think-a", "think-b"]


class TestStreamingRouteErrors:
    """Error paths in the /v1/responses stream=true route (not the generator).

    These exercise create_proxy_app end-to-end, where the streaming branch
    calls client.send(stream=True) directly - a path _install_upstream (which
    patches only AsyncClient.post) never touches.
    """

    @staticmethod
    def _stream_body() -> dict[str, Any]:
        return {
            "model": "m",
            "stream": True,
            "input": [{"role": "user", "content": "hi"}],
        }

    def test_connect_timeout_returns_502_and_closes_client(self, monkeypatch):
        """A hung backend (ConnectTimeout, a TimeoutException not a ConnectError)
        must return the 502 envelope, not leak the client + raw 500."""
        closed: list[bool] = []
        real_aclose = httpx.AsyncClient.aclose

        async def _tracking_aclose(self):  # type: ignore[no-untyped-def]
            closed.append(True)
            await real_aclose(self)

        async def _fake_send(self, request, **kwargs):  # type: ignore[no-untyped-def]
            raise httpx.ConnectTimeout("backend hung", request=request)

        monkeypatch.setattr(httpx.AsyncClient, "send", _fake_send, raising=False)
        monkeypatch.setattr(httpx.AsyncClient, "aclose", _tracking_aclose, raising=False)

        app = codex_proxy.create_proxy_app("http://stub-vllm:8000")
        with TestClient(app) as client:
            resp = client.post("/v1/responses", json=self._stream_body())

        assert resp.status_code == 502
        assert resp.json()["error"]["type"] == "server_error"
        # The manually-created streaming client was closed (no leak).
        assert closed, "AsyncClient.aclose was never called on the connect-timeout path"

    def test_connect_refused_returns_502(self, monkeypatch):
        async def _fake_send(self, request, **kwargs):  # type: ignore[no-untyped-def]
            raise httpx.ConnectError("connection refused", request=request)

        monkeypatch.setattr(httpx.AsyncClient, "send", _fake_send, raising=False)

        app = codex_proxy.create_proxy_app("http://stub-vllm:8000")
        with TestClient(app) as client:
            resp = client.post("/v1/responses", json=self._stream_body())

        assert resp.status_code == 502
        assert resp.json()["error"]["type"] == "server_error"

    def test_nonstream_connect_timeout_returns_502(self, monkeypatch):
        """The NON-streaming chat path caught only ConnectError, so a connect
        TIMEOUT (a TransportError, not a ConnectError) leaked a raw 500."""

        async def _fake_send(self, request, **kwargs):  # type: ignore[no-untyped-def]
            raise httpx.ConnectTimeout("backend hung", request=request)

        monkeypatch.setattr(httpx.AsyncClient, "send", _fake_send, raising=False)

        app = codex_proxy.create_proxy_app("http://stub-vllm:8000")
        body = {"model": "m", "stream": False, "input": [{"role": "user", "content": "hi"}]}
        with TestClient(app) as client:
            resp = client.post("/v1/responses", json=body)

        assert resp.status_code == 502
        assert resp.json()["error"]["type"] == "server_error"

    def test_upstream_non_200_surfaces_as_api_error(self, monkeypatch):
        """A vLLM 400 on the streaming route must NOT become an empty success
        stream - it surfaces as an api_error with the upstream status code."""

        async def _fake_send(self, request, **kwargs):  # type: ignore[no-untyped-def]
            return httpx.Response(
                400,
                content=b"This model's maximum context length is exceeded",
                request=request,
            )

        monkeypatch.setattr(httpx.AsyncClient, "send", _fake_send, raising=False)

        app = codex_proxy.create_proxy_app("http://stub-vllm:8000")
        with TestClient(app) as client:
            resp = client.post("/v1/responses", json=self._stream_body())

        assert resp.status_code == 400
        payload = resp.json()
        assert payload["error"]["type"] == "api_error"
        assert "maximum context length" in payload["error"]["message"]

    def test_mid_stream_failure_emits_response_failed(self, monkeypatch):
        """A drop mid-stream (RemoteProtocolError) yields a response.failed
        SSE event with code upstream_error rather than a truncated success."""

        class _BrokenStream:
            status_code = 200

            async def aiter_lines(self):
                yield 'data: {"choices":[{"delta":{"content":"Hel"}}]}'
                raise httpx.RemoteProtocolError("peer closed connection")

            async def aread(self):
                return b""

            async def aclose(self):
                pass

        async def _fake_send(self, request, **kwargs):  # type: ignore[no-untyped-def]
            return _BrokenStream()

        monkeypatch.setattr(httpx.AsyncClient, "send", _fake_send, raising=False)

        app = codex_proxy.create_proxy_app("http://stub-vllm:8000")
        with (
            TestClient(app) as client,
            client.stream("POST", "/v1/responses", json=self._stream_body()) as resp,
        ):
            assert resp.status_code == 200
            body = "".join(resp.iter_text())

        events = _parse_sse_chunks([body])
        failed = [data for evt, data in events if evt == "response.failed"]
        assert failed, f"no response.failed event in {[e for e, _ in events]}"
        assert failed[0]["response"]["error"]["code"] == "upstream_error"


# ─────────────────────────────────────────────────────────────────────
# 5. Health + /v1/models passthrough
# ─────────────────────────────────────────────────────────────────────


class TestPassthroughEndpoints:
    def test_health_reports_proxy_ok(self, monkeypatch):
        async def _fake_get(self, url, **kwargs):  # type: ignore[no-untyped-def]
            return httpx.Response(200, json={"status": "ok"})

        monkeypatch.setattr(httpx.AsyncClient, "get", _fake_get, raising=False)
        app = codex_proxy.create_proxy_app("http://stub-vllm:8000")

        with TestClient(app) as client:
            resp = client.get("/health")
            assert resp.status_code == 200
            assert resp.json()["status"] == "ok"
            assert resp.json()["backend"] == "ok"

    def test_models_passthrough(self, monkeypatch):
        async def _fake_get(self, url, **kwargs):  # type: ignore[no-untyped-def]
            return httpx.Response(
                200,
                json={
                    "object": "list",
                    "data": [{"id": "Qwen/Qwen3.6-35B-A3B-FP8", "object": "model"}],
                },
            )

        monkeypatch.setattr(httpx.AsyncClient, "get", _fake_get, raising=False)
        app = codex_proxy.create_proxy_app("http://stub-vllm:8000")

        with TestClient(app) as client:
            resp = client.get("/v1/models")
            assert resp.status_code == 200
            assert resp.json()["data"][0]["id"] == "Qwen/Qwen3.6-35B-A3B-FP8"
