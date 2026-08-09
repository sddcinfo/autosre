"""Tests for autosre.bench - shared-port behavior + reasoning-token counting.

Regression coverage for the two bugs found 2026-05-23:
  1. bench blindly stop/started its own container on :8010, so when the live
     server held the port the health check passed instantly against the live
     server and a bogus "Ready in 1s" run followed.
  2. `_stream_request` counted only `delta.content`, recording 0 tok/s for
     reasoning models that stream on the `reasoning` channel.
"""

from __future__ import annotations

from contextlib import contextmanager
from unittest.mock import MagicMock, patch

from autosre import bench
from autosre.bench import ModelSpec


def _spec(model_id: str = "test/model") -> ModelSpec:
    return ModelSpec(name="Test Model", model_id=model_id, vllm_args=[], weight_size_gb=1.0)


# --------------------------------------------------------------------------
# _stream_request: reasoning-token counting
# --------------------------------------------------------------------------


@contextmanager
def _fake_stream(lines: list[str]):
    """Patch httpx so client.stream(...) yields ``lines`` from iter_lines()."""
    resp = MagicMock()
    resp.iter_lines.return_value = iter(lines)

    stream_cm = MagicMock()
    stream_cm.__enter__.return_value = resp
    stream_cm.__exit__.return_value = False

    client = MagicMock()
    client.stream.return_value = stream_cm
    client_cm = MagicMock()
    client_cm.__enter__.return_value = client
    client_cm.__exit__.return_value = False

    with patch("autosre.bench.httpx.Client", return_value=client_cm):
        yield


def _sse(delta: dict) -> str:
    import json

    return "data: " + json.dumps({"choices": [{"delta": delta}]})


def test_stream_counts_reasoning_tokens():
    """A model that only ever emits `reasoning` deltas must report nonzero tokens."""
    lines = [_sse({"reasoning": f"think{i}"}) for i in range(5)] + ["data: [DONE]"]
    with _fake_stream(lines):
        ttft, tokens, _gen, tps = bench._stream_request(
            "http://x/v1/chat/completions", "m", "hi", max_tokens=10
        )
    assert tokens == 5
    assert ttft > 0
    assert tps >= 0


def test_stream_counts_reasoning_content_field():
    """Some servers name the field `reasoning_content` - also counted."""
    lines = [_sse({"reasoning_content": "x"}), _sse({"reasoning_content": "y"}), "data: [DONE]"]
    with _fake_stream(lines):
        _ttft, tokens, _gen, _tps = bench._stream_request("http://x", "m", "hi")
    assert tokens == 2


def test_stream_counts_plain_content():
    """Non-reasoning models still counted as before."""
    lines = [_sse({"content": "a"}), _sse({"content": "b"}), _sse({"content": "c"}), "data: [DONE]"]
    with _fake_stream(lines):
        _ttft, tokens, _gen, _tps = bench._stream_request("http://x", "m", "hi")
    assert tokens == 3


def test_stream_ignores_empty_deltas():
    """Role-only / empty deltas don't inflate the token count."""
    lines = [
        _sse({"role": "assistant"}),
        _sse({"content": ""}),
        _sse({"content": "a"}),
        "data: [DONE]",
    ]
    with _fake_stream(lines):
        _ttft, tokens, _gen, _tps = bench._stream_request("http://x", "m", "hi")
    assert tokens == 1


# --------------------------------------------------------------------------
# _probe_live_model
# --------------------------------------------------------------------------


def test_probe_returns_loaded_model_id():
    resp = MagicMock(status_code=200)
    resp.json.return_value = {"data": [{"id": "RedHatAI/Qwen3.6-35B-A3B-NVFP4"}]}
    with patch("autosre.bench.httpx.get", return_value=resp):
        assert bench._probe_live_model(8010) == "RedHatAI/Qwen3.6-35B-A3B-NVFP4"


def test_probe_returns_none_when_nothing_listening():
    with patch("autosre.bench.httpx.get", side_effect=Exception("refused")):
        assert bench._probe_live_model(8010) is None


def test_probe_returns_none_on_non_200():
    resp = MagicMock(status_code=503)
    with patch("autosre.bench.httpx.get", return_value=resp):
        assert bench._probe_live_model(8010) is None


def test_probe_returns_none_on_empty_data():
    resp = MagicMock(status_code=200)
    resp.json.return_value = {"data": []}
    with patch("autosre.bench.httpx.get", return_value=resp):
        assert bench._probe_live_model(8010) is None


# --------------------------------------------------------------------------
# run_single_benchmark: container lifecycle decisions
# --------------------------------------------------------------------------


def test_live_match_benchmarks_in_place_without_touching_containers():
    """When the live model matches the spec, never stop/start a container."""
    spec = _spec("test/model")
    with (
        patch("autosre.bench._probe_live_model", return_value="test/model"),
        patch("autosre.bench._stop_container") as stop,
        patch("autosre.bench._start_container") as start,
        patch("autosre.bench._clear_swap"),
        patch("autosre.bench._get_gpu_memory_mb", return_value=78000),
        patch("autosre.bench._get_swap_used", return_value="0"),
        patch("autosre.bench._stream_request", return_value=(80.0, 100, 4.0, 25.0)),
        patch("autosre.bench._test_tool_calling", return_value="pass"),
    ):
        result = bench.run_single_benchmark(spec, concurrent_n=2)

    assert result.mode == "live"
    assert not result.error
    assert result.single_tps == 25.0
    assert result.tool_calling == "pass"
    stop.assert_not_called()
    start.assert_not_called()


def test_live_mismatch_refuses_and_leaves_server_alone():
    """A different live model is a clear refusal, not a silent mis-bench."""
    spec = _spec("test/wanted")
    with (
        patch("autosre.bench._probe_live_model", return_value="other/loaded"),
        patch("autosre.bench._stop_container") as stop,
        patch("autosre.bench._start_container") as start,
    ):
        result = bench.run_single_benchmark(spec, concurrent_n=2)

    assert "different model" in result.error
    assert "other/loaded" in result.error
    assert result.single_tps == 0.0
    stop.assert_not_called()
    start.assert_not_called()


# --------------------------------------------------------------------------
# resolve_vllm_url: k3s endpoint resolution
# --------------------------------------------------------------------------


def test_resolve_uses_pinned_cluster_ip():
    """k3s-only: resolve always returns the pinned vLLM ClusterIP."""
    from autosre import config

    assert bench.resolve_vllm_url(8010) == config.K3S_VLLM_URL
    assert bench.resolve_vllm_url(9001) == config.K3S_VLLM_URL


# --------------------------------------------------------------------------
# run_single_benchmark: k3s fresh-container gate
# --------------------------------------------------------------------------


def test_k3s_idle_port_refuses_fresh_container():
    """In k3s mode a scaled-down vLLM must produce a clear refusal, not a
    host docker run + swap cycle + guaranteed ClusterIP health timeout."""
    spec = _spec("test/model")
    with (
        patch("autosre.bench._probe_live_model", return_value=None),
        patch("autosre.config.is_k3s_mode", return_value=True),
        patch("autosre.bench._stop_container") as stop,
        patch("autosre.bench._start_container") as start,
        patch("autosre.bench._clear_swap") as clear_swap,
    ):
        result = bench.run_single_benchmark(spec, concurrent_n=2)

    assert "k3s" in result.error
    assert "autosre start" in result.error
    stop.assert_not_called()
    start.assert_not_called()
    clear_swap.assert_not_called()


# --------------------------------------------------------------------------
# tui_bench._delta_piece: same reasoning-channel fix as _stream_request
# --------------------------------------------------------------------------


def test_tui_bench_counts_reasoning_deltas():
    """The TUI benchmark must count reasoning/reasoning_content deltas too,
    or reasoning models (Qwen3.6) report 0 tok/s from the Benchmark action."""
    from autosre.tui_bench import _delta_piece

    assert _delta_piece({"reasoning": "think"}) == "think"
    assert _delta_piece({"reasoning_content": "x"}) == "x"
    assert _delta_piece({"content": "a"}) == "a"
    # role-only / empty deltas still don't count
    assert not _delta_piece({"role": "assistant"})
    assert not _delta_piece({"content": ""})


def test_tui_bench_probes_resolved_endpoint_not_localhost():
    """run_benchmark must gate on the RESOLVED vLLM endpoint (k3s ClusterIP /
    active host), probing /v1/models - not a bare http://localhost:<port>."""
    from autosre import tui_bench

    probed: list[str] = []

    def _record(url: str) -> bool:
        probed.append(url)
        return False  # short-circuit before any inference traffic

    with (
        patch(
            "autosre.tui_bench.resolve_vllm_url",
            return_value="http://10.96.0.30:8010",
        ) as resolve,
        patch("autosre.tui_bench._health", side_effect=_record),
    ):
        tui_bench.run_benchmark()

    resolve.assert_called_once_with(8010)
    assert probed == ["http://10.96.0.30:8010/v1/models"]
