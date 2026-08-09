"""``autosre metrics`` command."""

from __future__ import annotations

import time

import click


@click.command()
@click.option("--requests", "-n", default=20, help="Number of recent requests to show")
@click.option("--follow", "-f", is_flag=True, help="Live-updating view (2s refresh)")
def metrics(requests: int, follow: bool) -> None:
    """Show vLLM inference metrics and proxy request analytics."""
    from rich.console import Console
    from rich.table import Table
    from rich.text import Text

    from autosre.metrics import read_recent_requests, request_analytics, vllm_metrics

    console = Console()

    def _fmt_lat(ms: float) -> str:
        if ms < 1000:
            return f"{ms:.0f}ms"
        if ms < 60000:
            return f"{ms / 1000:.1f}s"
        return f"{int(ms // 60000)}m{int((ms % 60000) // 1000):02d}s"

    def _render() -> None:
        console.clear()

        # vLLM metrics
        vm = vllm_metrics()
        if vm:
            inf = Table(title="[bold]Inference Metrics[/]", show_header=False, padding=(0, 2))
            inf.add_column("Metric", style="bold")
            inf.add_column("Value", justify="right")

            inf.add_row("TTFT p50", _fmt_lat(vm.get("ttft_p50", 0) * 1000))
            inf.add_row("TTFT p99", _fmt_lat(vm.get("ttft_p99", 0) * 1000))
            inf.add_row("TPOT p50", _fmt_lat(vm.get("tpot_p50", 0) * 1000))
            inf.add_row("TPOT p99", _fmt_lat(vm.get("tpot_p99", 0) * 1000))
            inf.add_row("", "")

            running = int(vm.get("requests_running", 0))
            waiting = int(vm.get("requests_waiting", 0))
            q_style = "green" if waiting == 0 else "yellow" if waiting <= 2 else "red"
            inf.add_row("Active/Waiting", Text(f"{running}/{waiting}", style=q_style))

            kv_pct = vm.get("kv_cache_pct", 0) * 100
            kv_style = "green" if kv_pct < 70 else "yellow" if kv_pct < 90 else "red"
            inf.add_row("KV Cache", Text(f"{kv_pct:.1f}%", style=kv_style))
            inf.add_row("Prefix Cache", f"{vm.get('prefix_cache_hit_pct', 0):.0f}% hit")
            inf.add_row("Avg Queue", _fmt_lat(vm.get("queue_time_avg", 0) * 1000))
            inf.add_row("", "")
            inf.add_row("Prompt tok/s", f"{vm.get('prompt_tps', 0):.0f}")
            inf.add_row("Gen tok/s", f"{vm.get('gen_tps', 0):.0f}")
            inf.add_row("Total Requests", f"{vm.get('total_requests', 0)}")

            console.print(inf)
        else:
            console.print("[dim]vLLM metrics unavailable[/]")

        console.print()

        # Request analytics
        recent = read_recent_requests(requests)
        if recent:
            analytics = request_analytics(recent)
            console.print(
                f"[bold]Request Analytics[/]  "
                f"[yellow]Translation[/]: {analytics.get('translation_count', 0)} reqs, "
                f"avg {_fmt_lat(analytics.get('translation_avg_ms', 0))}  |  "
                f"[cyan]Coding[/]: {analytics.get('coding_count', 0)} reqs, "
                f"avg {_fmt_lat(analytics.get('coding_avg_ms', 0))}  |  "
                f"{analytics.get('requests_per_min', 0):.1f} req/min"
            )
            console.print()

            req_tbl = Table(title="[bold]Recent Requests[/]", show_header=True, header_style="bold")
            req_tbl.add_column("Time", style="dim")
            req_tbl.add_column("Source")
            req_tbl.add_column("Latency", justify="right")
            req_tbl.add_column("In/Out", justify="right")
            req_tbl.add_column("Prompt", max_width=50)

            for r in recent[-requests:]:
                ts = time.strftime("%H:%M:%S", time.localtime(r.get("ts", 0)))
                src = r.get("source", "?")
                src_style = "yellow" if src == "translation" else "cyan"
                lat = r.get("elapsed_ms", 0)
                lat_style = "green" if lat < 2000 else "yellow" if lat < 5000 else "red"
                in_tok = r.get("input_tokens", 0)
                out_tok = r.get("output_tokens", 0)
                prompt = r.get("prompt_prefix", "")[:50]
                req_tbl.add_row(
                    ts,
                    Text(src, style=src_style),
                    Text(_fmt_lat(lat), style=lat_style),
                    f"{in_tok}/{out_tok}",
                    Text(prompt, style="dim"),
                )
            console.print(req_tbl)
        else:
            console.print("[dim]No proxy requests logged yet[/]")

    if follow:
        console.print("[dim]Live metrics (Ctrl+C to exit)...[/]")
        try:
            while True:
                _render()
                time.sleep(2)
        except KeyboardInterrupt:
            pass
    else:
        _render()
