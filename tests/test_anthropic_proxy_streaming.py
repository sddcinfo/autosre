"""Regression tests for streaming token-usage accounting in the Anthropic proxy.

The bug these guard against: vLLM (with ``stream_options.include_usage``) reports
the authoritative ``prompt_tokens``/``completion_tokens`` in a TRAILING chunk whose
``choices`` array is empty, emitted after the ``finish_reason`` chunk. The proxy
used to emit ``message_delta`` (which carries usage) inside the ``finish_reason``
branch - before that trailing chunk arrived - so it always shipped ``0/0`` and
Claude Code's ``/workflows`` view showed "0 tok". ``message_start`` also hardcoded
``input_tokens: 0`` despite the proxy already knowing the count via ``/tokenize``.
"""

from __future__ import annotations

import json

import pytest

from autosre.backends.anthropic_proxy import _handle_streaming


class _FakeStream:
    """Minimal stand-in for an httpx streaming response: yields raw SSE lines."""

    def __init__(self, lines: list[str]) -> None:
        self._lines = lines

    async def aiter_lines(self):
        for line in self._lines:
            yield line


def _openai_chunk(**kw) -> str:
    return "data: " + json.dumps(kw)


async def _collect(handler) -> list[dict]:
    events: list[dict] = []
    async for raw in handler:
        for piece in raw.strip().split("\n"):
            if piece.startswith("data: "):
                events.append(json.loads(piece[len("data: ") :]))
    return events


@pytest.mark.asyncio
async def test_streaming_usage_from_trailing_chunk() -> None:
    """input/output tokens must reflect vLLM's trailing usage chunk, not 0."""
    upstream = _FakeStream(
        [
            # content
            _openai_chunk(choices=[{"delta": {"content": "hello world"}, "finish_reason": None}]),
            # finish_reason chunk - usage still null here
            _openai_chunk(choices=[{"delta": {}, "finish_reason": "stop"}], usage=None),
            # vLLM's trailing include_usage chunk: empty choices, real counts
            _openai_chunk(choices=[], usage={"prompt_tokens": 1234, "completion_tokens": 56}),
            "data: [DONE]",
        ]
    )

    events = await _collect(
        _handle_streaming(upstream, "claude-sonnet-5", "msg_test", input_tokens=1234)
    )

    by_type = {e["type"]: e for e in events}

    # message_start carries the pre-computed input count (from /tokenize), not 0.
    assert by_type["message_start"]["message"]["usage"]["input_tokens"] == 1234

    # message_delta (emitted after the stream drains) carries the FINAL usage.
    delta_usage = by_type["message_delta"]["usage"]
    assert delta_usage["input_tokens"] == 1234
    assert delta_usage["output_tokens"] == 56
    assert by_type["message_delta"]["delta"]["stop_reason"] == "end_turn"

    # Exactly one terminal message_delta + message_stop, in order.
    assert events[-1]["type"] == "message_stop"
    assert sum(1 for e in events if e["type"] == "message_delta") == 1


def test_stream_connect_timeout_returns_502_and_closes_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A hung backend at connect time (ConnectTimeout, which is NOT a
    ConnectError subclass) must return the 502 envelope and aclose the
    manually-created AsyncClient instead of leaking it via a raw 500."""
    import httpx
    from starlette.testclient import TestClient

    from autosre.backends import anthropic_proxy

    # Track EVERY AsyncClient created vs closed: the context-managed probe
    # clients always close, so the assertion only goes red when the
    # manually-created streaming client leaks.
    created: list[httpx.AsyncClient] = []  # strong refs: no id reuse via GC
    closed: list[httpx.AsyncClient] = []
    orig_init = httpx.AsyncClient.__init__
    orig_aclose = httpx.AsyncClient.aclose
    orig_aexit = httpx.AsyncClient.__aexit__

    def _spy_init(self: httpx.AsyncClient, *args: object, **kwargs: object) -> None:
        created.append(self)
        orig_init(self, *args, **kwargs)  # type: ignore[arg-type]

    async def _spy_aclose(self: httpx.AsyncClient) -> None:
        closed.append(self)
        await orig_aclose(self)

    async def _spy_aexit(self: httpx.AsyncClient, *exc: object) -> None:
        # httpx __aexit__ closes the transport directly, not via aclose() -
        # context-managed clients count as closed too.
        closed.append(self)
        await orig_aexit(self, *exc)  # type: ignore[arg-type]

    async def _timeout_send(self: httpx.AsyncClient, request, **kwargs):  # type: ignore[no-untyped-def]
        raise httpx.ConnectTimeout("connect timed out")

    async def _refused(self: httpx.AsyncClient, url, **kwargs):  # type: ignore[no-untyped-def]
        # /v1/models probe + /tokenize: both are try/except-guarded fallbacks.
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx.AsyncClient, "__init__", _spy_init)
    monkeypatch.setattr(httpx.AsyncClient, "aclose", _spy_aclose)
    monkeypatch.setattr(httpx.AsyncClient, "__aexit__", _spy_aexit)
    monkeypatch.setattr(httpx.AsyncClient, "send", _timeout_send)
    monkeypatch.setattr(httpx.AsyncClient, "get", _refused, raising=False)
    monkeypatch.setattr(httpx.AsyncClient, "post", _refused, raising=False)

    app = anthropic_proxy.create_proxy_app("http://stub-vllm:8000")
    with TestClient(app) as client:
        resp = client.post(
            "/v1/messages",
            json={
                "model": "stub",
                "max_tokens": 64,
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )

    assert resp.status_code == 502
    assert resp.json()["error"]["type"] == "server_error"
    leaked = [c for c in created if all(c is not d for d in closed)]
    assert not leaked, "AsyncClient leaked on connect timeout"


@pytest.mark.asyncio
async def test_streaming_usage_attached_to_finish_chunk() -> None:
    """Some vLLM builds attach usage to the finish chunk itself - still captured."""
    upstream = _FakeStream(
        [
            _openai_chunk(choices=[{"delta": {"content": "hi"}, "finish_reason": None}]),
            _openai_chunk(
                choices=[{"delta": {}, "finish_reason": "stop"}],
                usage={"prompt_tokens": 99, "completion_tokens": 7},
            ),
            "data: [DONE]",
        ]
    )

    events = await _collect(_handle_streaming(upstream, "m", "msg_test", input_tokens=99))
    delta_usage = next(e for e in events if e["type"] == "message_delta")["usage"]
    assert delta_usage["input_tokens"] == 99
    assert delta_usage["output_tokens"] == 7
