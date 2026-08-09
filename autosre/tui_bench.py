"""``autosre`` TUI benchmark runners."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import httpx
from rich.table import Table

from autosre.bench import resolve_vllm_url
from autosre.config import get_proxy_url as _get_proxy_url
from autosre.tui import (
    _health,
    console,
)
from autosre.tui_render import _model_info_at

if TYPE_CHECKING:
    from collections.abc import Callable


def _delta_piece(delta: dict[str, object]) -> object:
    """Token text from a streaming delta, whichever channel it arrived on.

    Reasoning models (Qwen3.6, Nemotron-nano-v3) stream their think-phase
    tokens on `reasoning` (or `reasoning_content`), not `content`; counting
    only `content` recorded 0 tok/s and inflated TTFT (same fix as
    bench._stream_request).
    """
    return delta.get("content") or delta.get("reasoning") or delta.get("reasoning_content")


def run_benchmark() -> None:
    """Quick inline benchmark."""
    api_port = 8010

    # k3s-aware endpoint: in k3s mode the coding vLLM is a ClusterIP
    # service - nothing listens on localhost. Probe /v1/models (the bare
    # root is not a health endpoint).
    vllm_base = resolve_vllm_url(api_port)
    if not _health(f"{vllm_base}/v1/models"):
        console.print("[red]Coding agent not running. Run 'autosre start' first.[/]")
        return

    import concurrent.futures
    import json

    url = f"{vllm_base}/v1/chat/completions"
    model = _model_info_at(vllm_base)["id"]

    def stream_req(prompt: str, max_tokens: int = 150) -> tuple[float, int, float]:
        payload = {
            "model": model,
            "max_tokens": max_tokens,
            "temperature": 0.6,
            "messages": [{"role": "user", "content": prompt}],
            "stream": True,
            # Same priority as Claude Code coding agent so live translation
            # (priority -10 in meeting-scribe) preempts TUI benchmarks.
            "priority": 10,
        }
        t0 = time.perf_counter()
        ft = None
        tc = 0
        with httpx.Client(timeout=120) as c, c.stream("POST", url, json=payload) as r:
            for line in r.iter_lines():
                if not line.startswith("data: "):
                    continue
                d = line[6:]
                if d == "[DONE]":
                    break
                ch = json.loads(d)["choices"][0]["delta"]
                if _delta_piece(ch):
                    if ft is None:
                        ft = time.perf_counter()
                    tc += 1
        t1 = time.perf_counter()
        tps = tc / (t1 - ft) if ft else 0
        return tps, tc, (ft - t0) * 1000 if ft else 0

    prompts = [
        "Write a Python quicksort.",
        "Write a Python binary search.",
        "Write a merge sort.",
        "Write a linked list.",
        "Write a hash map.",
        "Write a BFS.",
        "Write a DFS.",
        "Write a trie.",
    ]

    with console.status("[cyan]Warming up...[/]"):
        stream_req("hi", 5)

    table = Table(title="Benchmark Results", show_header=True, header_style="bold")
    table.add_column("Concurrency", justify="center")
    table.add_column("Per-request", justify="right")
    table.add_column("Aggregate", justify="right")
    table.add_column("Speedup", justify="right")

    with console.status("[cyan]Single request...[/]"):
        tps, _, ttft = stream_req(prompts[0])
        base = tps

    table.add_row("1", f"{tps:.1f} tok/s", f"{tps:.1f} tok/s", "1.0x")

    for n in [2, 4, 8]:
        with console.status(f"[cyan]{n}x concurrent...[/]"):
            t0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=n) as pool:
                futs = [pool.submit(stream_req, p) for p in prompts[:n]]
                results = [f.result() for f in futs]
            t_total = time.perf_counter() - t0
            total_tokens = sum(r[1] for r in results)
            avg = sum(r[0] for r in results) / len(results)
            agg = total_tokens / t_total
            speedup = agg / base if base > 0 else 0

        table.add_row(str(n), f"{avg:.1f} tok/s", f"{agg:.1f} tok/s", f"{speedup:.1f}x")

    console.print()
    console.print(table)
    console.print(f"\n[dim]TTFT: {ttft:.0f}ms  |  Model: {model}[/]")


def run_smoke() -> None:
    """Quick smoke test."""
    proxy_port = 8011
    api_port = 8010
    model = _model_info_at(resolve_vllm_url(api_port))["id"]
    proxy = _get_proxy_url(proxy_port)

    tests: list[tuple[str, Callable[[], object]]] = [
        ("Proxy health", lambda: _health(_get_proxy_url(proxy_port))),
        (
            "Completion",
            lambda: (
                httpx.post(
                    f"{proxy}/v1/messages",
                    json={
                        "model": model,
                        "max_tokens": 100,
                        "messages": [{"role": "user", "content": "Say OK"}],
                    },
                    timeout=30,
                )
                .json()
                .get("type")
                == "message"
            ),
        ),
        (
            "Tool calling",
            lambda: any(
                b["type"] == "tool_use"
                for b in httpx.post(
                    f"{proxy}/v1/messages",
                    json={
                        "model": model,
                        "max_tokens": 200,
                        "tools": [
                            {
                                "name": "Read",
                                "description": "Read a file",
                                "input_schema": {
                                    "type": "object",
                                    "properties": {"path": {"type": "string"}},
                                    "required": ["path"],
                                },
                            }
                        ],
                        "messages": [{"role": "user", "content": "Read /etc/hostname"}],
                    },
                    timeout=30,
                )
                .json()
                .get("content", [])
            ),
        ),
    ]

    for name, test in tests:
        with console.status(f"[cyan]Testing {name}...[/]"):
            try:
                ok = test()
                if ok:
                    console.print(f"  [green]✓[/] {name}")
                else:
                    console.print(f"  [red]✗[/] {name}")
            except Exception as e:
                console.print(f"  [red]✗[/] {name}: {e}")
