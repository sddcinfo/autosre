"""``autosre`` TUI status-panel renderers."""

from __future__ import annotations

import shutil
from typing import Any

import httpx
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from autosre.bench import resolve_vllm_url
from autosre.config import get_asr_url as _get_asr_url
from autosre.config import get_diarize_url as _get_diarize_url
from autosre.config import get_proxy_url as _get_proxy_url
from autosre.config import get_tts_url as _get_tts_url
from autosre.config import get_vllm_url as _get_vllm_url
from autosre.tui import (
    _bar,
    _container_info,
    _disk_usage,
    _get_loading_progress,
    _get_scribe_loading,
    _gpu_pid_utilization,
    _gpu_processes,
    _health,
    _mem_info,
    _nv_metrics,
)


def _model_info_at(base_url: str) -> dict[str, str]:
    """Model id + context window served at ``base_url``.

    URL-based twin of ``tui._model_info`` (which hardcodes localhost and is
    only right in host mode) so the panels can probe the resolved endpoint.
    """
    try:
        r = httpx.get(f"{base_url}/v1/models", timeout=1)
        d = r.json()["data"][0]
        return {"id": d["id"], "ctx": f"{d['max_model_len'] // 1024}K"}
    except Exception:
        return {"id": "unknown", "ctx": "?"}


def _scribe_backend_states() -> dict[str, tuple[bool, str | None]]:
    """Health of the scribe ASR/Diarize/TTS backends at their RESOLVED URLs.

    The config getters return the k3s ClusterIP in k3s mode, localhost in
    host mode, and None when a backend is undeployed - never probe a dead
    localhost port for those.
    """
    scribe_containers = {"ASR": "scribe-asr", "Diarize": "scribe-diarization", "TTS": "scribe-tts"}
    urls = {"ASR": _get_asr_url(), "Diarize": _get_diarize_url(), "TTS": _get_tts_url()}
    states: dict[str, tuple[bool, str | None]] = {}
    for name, url in urls.items():
        up = _health(f"{url}/health") if url else False
        loading = None if up else _get_scribe_loading(scribe_containers[name])
        states[name] = (up, loading)
    return states


def render_status() -> Panel:
    """Render the full system status panel - 3 equal columns, no dead space."""
    api_port = 8010
    proxy_port = 8011

    import socket
    import time as _time

    from .metrics import read_recent_requests, vllm_metrics

    def _dot(up: bool, loading: bool = False) -> str:
        if up:
            return "[green]●[/]"
        if loading:
            return "[yellow]◐[/]"
        return "[red]○[/]"

    def _fmt_latency(ms: float) -> str:
        if ms < 1000:
            return f"{ms:.0f}ms"
        if ms < 60000:
            return f"{ms / 1000:.1f}s"
        return f"{int(ms // 60000)}m{int((ms % 60000) // 1000):02d}s"

    # ── Gather all data ──────────────────────────────────────
    scribe_up = False
    meeting_rec = False
    meeting_clients = 0
    scribe_data: dict[str, Any] = {}
    try:
        r = httpx.get("https://localhost:8080/api/status", verify=False, timeout=1)  # noqa: S501
        if r.status_code == 200:
            scribe_up = True
            scribe_data = r.json()
            m = scribe_data.get("meeting", {})
            meeting_clients = scribe_data.get("connections", 0)
            meeting_rec = m.get("state") == "recording"
    except Exception:
        pass

    portal_up = False
    try:
        s = socket.socket()
        s.settimeout(0.2)
        s.connect(("127.0.0.1", 80))
        s.close()
        portal_up = True
    except Exception:
        pass

    scribe_states = _scribe_backend_states()

    vllm_url = resolve_vllm_url(api_port)
    vllm_up = _health(f"{vllm_url}/v1/models")
    vllm_info = _model_info_at(vllm_url) if vllm_up else None
    vllm_loading = None if vllm_up else _get_loading_progress()

    proxy_ok = False
    proxy_backend = False
    try:
        pr = httpx.get(f"{_get_proxy_url(proxy_port)}/health", timeout=1)
        proxy_ok = pr.status_code == 200
        proxy_backend = pr.json().get("backend") == "ok" if proxy_ok else False
    except Exception:
        pass

    mcp_ok = bool(shutil.which("autosre-mcp-search") and shutil.which("autosre-mcp-fetch"))
    nv = _nv_metrics()
    gpu_proc_list = _gpu_processes()  # Rich PID-resolved list
    gpu_pid_util = _gpu_pid_utilization()  # {PID: SM%}
    vm = vllm_metrics()
    containers = _container_info()
    disk = _disk_usage()

    # ── Header ───────────────────────────────────────────────
    header_parts = []
    if vllm_info:
        header_parts.append(f"{vllm_info['id'].split('/')[-1]}  ({vllm_info['ctx']})")
    header_parts.append(f"vLLM :{api_port}  Proxy :{proxy_port}")
    if meeting_rec:
        header_parts.append(
            f"[bold green]● REC[/] {meeting_clients} client{'s' if meeting_clients != 1 else ''}"
        )
    header_sub = "  │  ".join(header_parts)

    # ══════════════════════════════════════════════════════════
    # COLUMN 1: Services + Containers
    # ══════════════════════════════════════════════════════════
    col1_lines = []
    # Services
    col1_lines.append("[dim]── Services ──[/]")
    ui_detail = ":8080" if scribe_up else ""
    col1_lines.append(f" {_dot(scribe_up)} Scribe   [dim]{ui_detail}[/]")
    for name in ("ASR", "Diarize", "TTS"):
        up, loading = scribe_states[name]
        port_map = {"ASR": 8003, "Diarize": 8001, "TTS": 8002}
        detail = f":{port_map[name]}" if up else (loading or "")
        col1_lines.append(f" {_dot(up, bool(loading))} {name:8s} [dim]{detail}[/]")
    vllm_detail = f":{api_port}" if vllm_up else (vllm_loading or "")
    col1_lines.append(f" {_dot(vllm_up, bool(vllm_loading))} vLLM     [dim]{vllm_detail}[/]")
    col1_lines.append(
        f" {_dot(proxy_ok, proxy_ok and not proxy_backend)} Proxy    [dim]{f':{proxy_port}' if proxy_ok else ''}[/]"
    )
    col1_lines.append(f" {_dot(mcp_ok)} MCP      {_dot(portal_up)} Portal")

    # Containers
    col1_lines.append("")
    col1_lines.append("[dim]── Containers ──[/]")
    for c in containers:
        cname = c["name"].replace("scribe-", "").replace("autosre-", "")
        if "Up" in c["status"]:
            st = "[green]Up[/]"
        elif "Restarting" in c["status"]:
            st = "[yellow]Restart[/]"
        elif "Exited" in c["status"]:
            st = "[red]Exit[/]"
        else:
            st = f"[dim]{c['status'][:6]}[/]"
        uptime = c["uptime"].replace("About ", "~").replace(" ago", "")
        restart_str = f" [red bold]↻{c['restarts']}[/]" if c["restarts"] > 0 else ""
        col1_lines.append(f" {cname[:12]:12s} {st} [dim]{uptime[:8]}[/]{restart_str}")

    col1 = Text.from_markup("\n".join(col1_lines))

    # ══════════════════════════════════════════════════════════
    # COLUMN 2: Hardware + VRAM + Disk
    # ══════════════════════════════════════════════════════════
    col2 = Table(show_header=False, box=None, padding=(0, 1))
    col2.add_column("", style="bold", no_wrap=True)
    col2.add_column("", justify="right", no_wrap=True)

    if nv:
        cpu_pct = float(nv.get("cpu_pct", 0) or 0)
        gpu_pct = float(nv.get("gpu_pct", 0) or 0)
        mem_used = float(nv.get("mem_used_gb", 0) or 0)
        mem_total = float(nv.get("mem_total_gb", 128) or 128)
        mem_pct = mem_used / mem_total * 100 if mem_total > 0 else 0.0
        swap_mb = float(nv.get("swap_mb", 0) or 0)

        col2.add_row("CPU", f"{_bar(cpu_pct)} {cpu_pct:.0f}%")
        # GPU row - show top consumer when GPU is busy
        gpu_value = f"{_bar(gpu_pct)} {gpu_pct:.0f}%"
        if gpu_pct > 5 and gpu_pid_util and gpu_proc_list:
            top = max(gpu_proc_list, key=lambda p: gpu_pid_util.get(p["pid"], 0))
            top_sm = gpu_pid_util.get(top["pid"], 0)
            if top_sm > 0:
                gpu_value += f"  [dim]{top['name'][:14]}[/]"
        col2.add_row("GPU", gpu_value)
        col2.add_row("Memory", f"{_bar(mem_pct)} {mem_used:.0f}/{mem_total:.0f}GB")
        col2.add_row("Temp", f"CPU {nv.get('cpu_temp', 0):.0f}°  GPU {nv.get('gpu_temp', 0):.0f}°")
        col2.add_row("Power / Load", f"{nv.get('gpu_power', 0):.0f}W / {nv.get('load_1m', 0):.1f}")
        swap_style = "green" if swap_mb < 100 else "yellow" if swap_mb < 1000 else "red bold"
        col2.add_row("Swap", Text(f"{swap_mb:.0f}MB", style=swap_style))
    else:
        mem = _mem_info()
        col2.add_row("RAM", f"{mem['available'] // 1024}GB avail")

    # VRAM breakdown - show actual process names with VRAM and SM%
    if gpu_proc_list:
        col2.add_row(Text("── GPU processes ──", style="dim"), Text("VRAM   SM%", style="dim"))
        total_gb = 0.0
        for p in gpu_proc_list:
            gb = p["mb"] / 1024
            total_gb += gb
            sm = gpu_pid_util.get(p["pid"], 0)
            # Color: bold green if hot, yellow if warm, dim if idle
            if sm >= 30:
                style = "bold green"
                marker = "●"
            elif sm >= 5:
                style = "yellow"
                marker = "◐"
            else:
                style = "dim"
                marker = " "
            label_text = Text(f"{marker} ", style=style)
            label_text.append(p["name"][:18], style=style)
            value_text = Text(f"{gb:5.1f}GB ", style=style)
            value_text.append(f"{sm:3d}%", style="bold green" if sm >= 30 else style)
            col2.add_row(label_text, value_text)
        col2.add_row(Text("  Total", style="bold"), Text(f"{total_gb:.0f} / 128 GB", style="bold"))

    # Disk
    if disk:
        col2.add_row(Text("── Disk ──", style="dim"), Text(""))
        for label, size in disk.items():
            col2.add_row(f"  {label}", size)

    # ══════════════════════════════════════════════════════════
    # COLUMN 3: Inference + Requests
    # ══════════════════════════════════════════════════════════
    col3 = Table(show_header=False, box=None, padding=(0, 1))
    col3.add_column("", style="bold", no_wrap=True)
    col3.add_column("", justify="right", no_wrap=True)

    TTFT_P50_TARGET = 250
    TTFT_P99_TARGET = 1000
    TPOT_P50_TARGET = 30
    TPOT_P99_TARGET = 60

    def _metric_vs(val: float, target: float) -> Text:
        ratio = val / target if target > 0 else 0
        label = _fmt_latency(val)
        if ratio <= 1.0:
            return Text(f"{label} ✓", style="green")
        if ratio <= 2.0:
            return Text(f"{label} !", style="yellow")
        return Text(f"{label} ✗", style="red")

    if vm:
        ttft_p50 = vm.get("ttft_p50", 0) * 1000
        ttft_p99 = vm.get("ttft_p99", 0) * 1000
        tpot_p50 = vm.get("tpot_p50", 0) * 1000
        tpot_p99 = vm.get("tpot_p99", 0) * 1000
        running = int(vm.get("requests_running", 0))
        waiting = int(vm.get("requests_waiting", 0))
        kv_pct = vm.get("kv_cache_pct", 0) * 100
        gen_tps = vm.get("gen_tps", 0)
        total_reqs = vm.get("total_requests", 0)
        is_idle = running == 0 and waiting == 0

        if is_idle:
            col3.add_row("Status", Text("Idle", style="dim"))
        else:
            q_style = "green" if waiting == 0 else "yellow" if waiting <= 2 else "red"
            col3.add_row("Active/Queue", Text(f"{running} / {waiting}", style=q_style))

        if total_reqs > 0:
            if is_idle:
                col3.add_row(
                    "TTFT p50/99",
                    Text(f"{_fmt_latency(ttft_p50)} / {_fmt_latency(ttft_p99)}", style="dim"),
                )
                col3.add_row(
                    "TPOT p50/99",
                    Text(f"{_fmt_latency(tpot_p50)} / {_fmt_latency(tpot_p99)}", style="dim"),
                )
            else:
                col3.add_row("TTFT p50", _metric_vs(ttft_p50, TTFT_P50_TARGET))
                col3.add_row("TTFT p99", _metric_vs(ttft_p99, TTFT_P99_TARGET))
                col3.add_row("TPOT p50", _metric_vs(tpot_p50, TPOT_P50_TARGET))
                col3.add_row("TPOT p99", _metric_vs(tpot_p99, TPOT_P99_TARGET))

        kv_style = "green" if kv_pct < 70 else "yellow" if kv_pct < 90 else "red"
        col3.add_row("KV Cache", Text(f"{_bar(kv_pct)} {kv_pct:.0f}%", style=kv_style))
        col3.add_row("Prefix Hit", f"{vm.get('prefix_cache_hit_pct', 0):.0f}%")

        if is_idle:
            col3.add_row("Throughput", Text("- idle -", style="dim"))
        else:
            gen_style = "green" if gen_tps >= 30 else "yellow" if gen_tps >= 15 else "dim"
            col3.add_row("Gen tok/s", Text(f"{gen_tps:.0f}", style=gen_style))

        col3.add_row("Requests", f"{total_reqs:,}")
        preemptions = int(vm.get("preemptions", 0))
        if preemptions > 0:
            col3.add_row("Preemptions", Text(f"{preemptions}", style="red bold"))
    else:
        col3.add_row(Text("vLLM offline", style="dim"), Text(""))

    # Recent requests (inline in col3)
    now_ts = _time.time()
    recent = read_recent_requests(8)

    # Determine freshness: LIVE (< 10s), RECENT (< 5 min), STALE (older)
    freshness = "no data"
    last_age_s = None
    if recent:
        last_age_s = now_ts - recent[-1].get("ts", 0)
        if last_age_s < 10:
            freshness = "live"
        elif last_age_s < 300:
            freshness = "recent"
        else:
            freshness = "stale"

    # Header row with freshness badge
    if freshness == "live":
        badge = Text("● LIVE", style="green bold")
    elif freshness == "recent":
        badge = Text("◐ RECENT", style="yellow")
    elif freshness == "stale":
        badge = Text("○ STALE", style="dim red")
    else:
        badge = Text("", style="dim")
    col3.add_row(Text("── Requests ──", style="dim"), badge)

    # Show actively-running vLLM requests first (from metrics, most important)
    if vm and vm.get("requests_running", 0) > 0:
        running = int(vm["requests_running"])
        waiting = int(vm.get("requests_waiting", 0))
        msg = f"{running} active"
        if waiting > 0:
            msg += f", {waiting} queued"
        col3.add_row(Text("In Flight", style="bold"), Text(msg, style="green"))

    # Recent log entries
    active_recent = [req for req in recent if (now_ts - req.get("ts", 0)) < 300]
    if active_recent:
        for req in active_recent[-6:]:
            ts = _time.strftime("%H:%M:%S", _time.localtime(req.get("ts", 0)))
            lat = int(req.get("elapsed_ms", 0))
            lat_style = "green" if lat < 2000 else "yellow" if lat < 5000 else "red"
            out_tok = req.get("output_tokens", 0)
            src = req.get("source", "?")
            src_prefix = "T " if src == "translation" else "C "
            col3.add_row(
                Text(f"{src_prefix}{ts}", style="dim"),
                Text(f"{_fmt_latency(lat)}  {out_tok}tok", style=lat_style),
            )
    elif freshness == "stale" and last_age_s is not None:
        # Dim message for stale data
        if last_age_s > 3600:
            age_str = f"{int(last_age_s // 3600)}h ago"
        else:
            age_str = f"{int(last_age_s // 60)}m ago"
        col3.add_row(Text(f"Last: {age_str}", style="dim"), Text("(stale)", style="dim red"))
    elif not recent:
        col3.add_row(Text("No requests yet", style="dim"), Text(""))

    # ══════════════════════════════════════════════════════════
    # LAYOUT: 3 equal columns
    # ══════════════════════════════════════════════════════════
    col1_panel = Panel(
        col1, title="[bold]Services & Containers[/]", border_style="cyan", padding=(0, 1)
    )
    col2_panel = Panel(
        col2, title="[bold]Hardware & Storage[/]", border_style="cyan", padding=(0, 1)
    )
    col3_panel = Panel(
        col3, title="[bold]Inference & Requests[/]", border_style="cyan", padding=(0, 1)
    )

    layout = Table(show_header=False, box=None, padding=(0, 0), expand=True)
    layout.add_column("c1", ratio=1)
    layout.add_column("c2", ratio=1)
    layout.add_column("c3", ratio=1)
    layout.add_row(col1_panel, col2_panel, col3_panel)

    content = layout

    return Panel(
        content,
        title=Text.from_markup(f"[bold white on blue] Auto-SRE [/]  {header_sub}"),
        subtitle="[dim]autosre claude | autosre metrics -f | autosre stop[/]",
        border_style="blue",
        padding=(0, 0),
    )


def render_status_vertical() -> Panel:
    """Narrow stacked status panel for a left-sidebar tmux pane.

    Target width ~58 cols (fits in a 60-col pane after borders). Sections
    are stacked top-to-bottom: Services, Containers, Hardware, GPU
    processes, Inference, Recent requests. Uses the same data sources as
    :func:`render_status` so values stay consistent when the user resizes
    the window and the layout flips between full/vertical/compact.
    """
    from .metrics import read_recent_requests, vllm_metrics

    api_port = 8010
    proxy_port = 8011

    def _dot(up: bool, loading: bool = False) -> str:
        if up:
            return "[green]●[/]"
        if loading:
            return "[yellow]◐[/]"
        return "[red]○[/]"

    # ── Service health ───────────────────────────────────────
    scribe_up = _health("https://localhost:8080/api/status")
    scribe_states: dict[str, tuple[bool, str | None]] = _scribe_backend_states()

    vllm_url = resolve_vllm_url(api_port)
    vllm_up = _health(f"{vllm_url}/v1/models")
    vllm_info = _model_info_at(vllm_url) if vllm_up else None
    vllm_loading = None if vllm_up else _get_loading_progress()

    proxy_ok = False
    proxy_backend = False
    try:
        pr = httpx.get(f"{_get_proxy_url(proxy_port)}/health", timeout=1)
        proxy_ok = pr.status_code == 200
        proxy_backend = pr.json().get("backend") == "ok" if proxy_ok else False
    except Exception:
        pass

    nv = _nv_metrics()
    vm = vllm_metrics()
    gpu_proc_list = _gpu_processes()
    gpu_pid_util = _gpu_pid_utilization()
    containers = _container_info()

    # ── Build a flat list of (label, value) rows ────────────
    lines: list[str] = []

    lines.append("[bold cyan]── Services ──[/]")
    lines.append(f" {_dot(scribe_up)} Scribe    [dim]:8080[/]")
    for name in ("ASR", "Diarize", "TTS"):
        up, loading = scribe_states[name]
        port_map = {"ASR": 8003, "Diarize": 8001, "TTS": 8002}
        detail = f":{port_map[name]}" if up else (loading or "")
        lines.append(f" {_dot(up, bool(loading))} {name:<9s} [dim]{detail}[/]")
    vllm_detail = f":{api_port}" if vllm_up else (vllm_loading or "")
    if vllm_info:
        vllm_detail = f":{api_port}  [dim]{vllm_info['id'].split('/')[-1][:18]}[/]"
    lines.append(f" {_dot(vllm_up, bool(vllm_loading))} vLLM      [dim]{vllm_detail}[/]")
    lines.append(
        f" {_dot(proxy_ok, proxy_ok and not proxy_backend)} Proxy     [dim]:{proxy_port}[/]"
    )

    if containers:
        lines.append("")
        lines.append("[bold cyan]── Containers ──[/]")
        for c in containers[:6]:
            cname = c["name"].replace("scribe-", "").replace("autosre-", "")
            if "Up" in c["status"]:
                st = "[green]Up[/]"
            elif "Restarting" in c["status"]:
                st = "[yellow]Restart[/]"
            elif "Exited" in c["status"]:
                st = "[red]Exit[/]"
            else:
                st = f"[dim]{c['status'][:6]}[/]"
            uptime = c["uptime"].replace("About ", "~").replace(" ago", "")
            restart_str = f" [red bold]↻{c['restarts']}[/]" if c["restarts"] > 0 else ""
            lines.append(f" {cname[:14]:<14s} {st} [dim]{uptime[:8]}[/]{restart_str}")

    lines.append("")
    lines.append("[bold cyan]── Hardware ──[/]")
    if nv:
        cpu_pct = float(nv.get("cpu_pct", 0) or 0)
        gpu_pct = float(nv.get("gpu_pct", 0) or 0)
        mem_used = float(nv.get("mem_used_gb", 0) or 0)
        mem_total = float(nv.get("mem_total_gb", 128) or 128)
        mem_pct = mem_used / mem_total * 100 if mem_total > 0 else 0.0
        lines.append(f" CPU   {_bar(cpu_pct, 12)} {cpu_pct:>3.0f}%")
        lines.append(f" GPU   {_bar(gpu_pct, 12)} {gpu_pct:>3.0f}%")
        lines.append(f" VRAM  {_bar(mem_pct, 12)} {mem_used:.0f}/{mem_total:.0f}GB")
        lines.append(
            f" Temp  CPU {nv.get('cpu_temp', 0):.0f}°  GPU {nv.get('gpu_temp', 0):.0f}°  "
            f"[dim]{nv.get('gpu_power', 0):.0f}W[/]"
        )
    else:
        lines.append(" [dim]metrics unavailable[/]")

    if gpu_proc_list:
        lines.append("")
        lines.append("[bold cyan]── GPU processes ──[/]")
        total_gb = 0.0
        for p in gpu_proc_list[:5]:
            gb = p["mb"] / 1024
            total_gb += gb
            sm = gpu_pid_util.get(p["pid"], 0)
            if sm >= 30:
                style = "bold green"
                marker = "●"
            elif sm >= 5:
                style = "yellow"
                marker = "◐"
            else:
                style = "dim"
                marker = " "
            name = p["name"][:18]
            lines.append(f" [{style}]{marker} {name:<18s}[/] [dim]{gb:>5.1f}GB {sm:>3d}%[/]")

    lines.append("")
    lines.append("[bold cyan]── Inference ──[/]")
    if vm:
        running = int(vm.get("requests_running", 0))
        waiting = int(vm.get("requests_waiting", 0))
        kv_pct = vm.get("kv_cache_pct", 0) * 100
        gen_tps = vm.get("gen_tps", 0)
        total_reqs = vm.get("total_requests", 0)
        ttft_p50 = vm.get("ttft_p50", 0) * 1000
        tpot_p50 = vm.get("tpot_p50", 0) * 1000
        preemptions = int(vm.get("preemptions", 0))

        q_style = "green" if waiting == 0 else "yellow" if waiting <= 2 else "red"
        lines.append(f" Active/Queue  [{q_style}]{running} / {waiting}[/]")
        lines.append(f" Gen tok/s     {gen_tps:.0f}")
        lines.append(f" TTFT p50      {ttft_p50:.0f}ms")
        lines.append(f" TPOT p50      {tpot_p50:.0f}ms")
        kv_style = "green" if kv_pct < 70 else "yellow" if kv_pct < 90 else "red"
        lines.append(f" KV Cache      [{kv_style}]{_bar(kv_pct, 10)} {kv_pct:.0f}%[/]")
        lines.append(f" Requests      {int(total_reqs):,}")
        if preemptions > 0:
            lines.append(f" [red bold]Preemptions   {preemptions}[/]")
    else:
        lines.append(" [dim]vLLM offline[/]")

    # Recent requests (compact, last 4)
    import time as _time

    recent = read_recent_requests(4)
    if recent:
        lines.append("")
        lines.append("[bold cyan]── Recent ──[/]")
        for req in recent[-4:]:
            ts = _time.strftime("%H:%M:%S", _time.localtime(req.get("ts", 0)))
            lat = int(req.get("elapsed_ms", 0))
            lat_style = "green" if lat < 2000 else "yellow" if lat < 5000 else "red"
            out_tok = int(req.get("output_tokens", 0))
            src = req.get("source", "?")
            src_prefix = "T" if src == "translation" else "C"
            lines.append(f" {src_prefix} {ts}  [{lat_style}]{lat:>5}ms[/]  [dim]{out_tok}tok[/]")

    header_bits = []
    if vllm_info:
        header_bits.append(f"{vllm_info['id'].split('/')[-1][:20]}")
    header_bits.append(f":{api_port}/{proxy_port}")
    header_sub = " │ ".join(header_bits)

    body = Text.from_markup("\n".join(lines))
    return Panel(
        body,
        title=Text.from_markup("[bold white on blue] Auto-SRE [/]"),
        subtitle=f"[dim]{header_sub}[/]",
        border_style="blue",
        padding=(0, 1),
    )


def render_status_compact() -> Panel:
    """Compact single-row status panel for the top tmux pane (~6 rows).

    Deliberately minimal: one row per (services, containers, hardware,
    requests) so the whole thing fits in a pane that has been resized
    down to ~8 rows. Degrades silently if data sources are unreachable.
    """
    api_port = 8010
    proxy_port = 8011

    from .metrics import request_analytics, vllm_metrics

    def _dot(up: bool) -> str:
        return "[green]●[/]" if up else "[red]○[/]"

    vllm_up = _health(f"{_get_vllm_url()}/v1/models")
    proxy_ok = _health(f"{_get_proxy_url(proxy_port)}/health")
    scribe_up = _health("https://localhost:8080/api/status")

    nv = _nv_metrics() or {}
    vm = vllm_metrics() or {}
    analytics = request_analytics() or {}

    services_line = (
        f"{_dot(vllm_up)} vLLM :{api_port}  "
        f"{_dot(proxy_ok)} Proxy :{proxy_port}  "
        f"{_dot(scribe_up)} Scribe :8080"
    )
    # Key names must match the producers: _nv_metrics emits "gpu_temp",
    # vllm_metrics emits "requests_running"/"requests_waiting", and
    # request_analytics emits "requests_per_min" (the full/vertical panes
    # already read these; the compact pane rendered all zeros with the
    # old typo'd keys).
    hw_line = (
        f"GPU {nv.get('gpu_pct', 0):>3}%  "
        f"VRAM {nv.get('mem_used_gb', 0):.0f}/{nv.get('mem_total_gb', 0):.0f}GB  "
        f"CPU {nv.get('cpu_pct', 0):>3}%  "
        f"Temp {nv.get('gpu_temp', 0):>3}°C"
    )
    running = int(vm.get("requests_running", 0))
    waiting = int(vm.get("requests_waiting", 0))
    gen_tps = float(vm.get("gen_tps", 0))
    recent_reqs = int(analytics.get("requests_per_min", 0))
    req_line = (
        f"Running {running:>2}  Waiting {waiting:>2}  "
        f"Gen {gen_tps:>4.0f} tok/s  "
        f"Recent {recent_reqs:>3}/min"
    )

    body = Text.from_markup(f"{services_line}\n[dim]{hw_line}[/]\n[dim]{req_line}[/]")
    return Panel(
        body,
        title="[bold white on blue] Auto-SRE (compact) [/]",
        subtitle="[dim]q quit  s refresh  1 Claude  2 Swarm[/]",
        border_style="blue",
        padding=(0, 1),
    )
