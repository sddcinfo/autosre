"""Real-time vLLM introspection.

`autosre watch` opens a Rich live view that combines four data sources so
operators can see exactly what is happening inside the local vLLM
instance:

1. `/metrics` - Prometheus snapshot (engine state, KV cache, throughput).
2. `docker logs --follow autosre-vllm-local` - engine summary lines fire
   every ~10s and per-request HTTP access log lines fire immediately;
   these expose what is *currently* running inside vLLM, beyond aggregate
   counters.
3. `ss -ntp :8010` - which client process owns each open TCP stream.
4. Existing proxy / scribe JSONL request log - last N completed requests
   for short-term context (same source the `metrics` command uses).

Polls every refresh interval; the docker-logs subprocess is read in a
background thread so the UI never blocks on log silence.
"""

from __future__ import annotations

import contextlib
import re
import shutil
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

# The vLLM container/pod name prefix (k3s deployment: autosre-vllm-local).
CONTAINER_PREFIX = "autosre-vllm"

LOCAL_CONTAINER = f"{CONTAINER_PREFIX}-local"
_K3S_NAMESPACE = "autosre"
DEFAULT_VLLM_PORT = 8010
DEFAULT_NV_MONITOR_PORT = 9100
DEFAULT_NV_MONITOR_URL = f"http://localhost:{DEFAULT_NV_MONITOR_PORT}/metrics"
NV_MONITOR_BINARY = Path.home() / "tools" / "nv-monitor" / "nv-monitor"
NV_MONITOR_BOOT_TIMEOUT = 3.0
ENGINE_LOG_BUFFER = 200

# HTTP paths to drop from the live access feed. /metrics is self-polling
# noise because this watcher itself scrapes it every refresh; including
# those events would make the feed almost entirely about us.
IGNORED_ACCESS_PATHS: frozenset[str] = frozenset({"/metrics"})

# Side-by-side layout kicks in once the terminal is wide enough for both
# columns to render the wider tables (HTTP access, completed requests)
# without truncation. Narrower terminals fall back to a vertical stack.
WIDE_LAYOUT_MIN_COLS = 140

# Engine summary line emitted by vLLM's loggers.py every ~10s. The
# regex matches the substring starting at "Engine 000:"; the leading
# "(APIServer pid=1) INFO ..." timestamp prefix is ignored. See
# tests/test_watch.py::ENGINE_LINE for a real example.
ENGINE_LINE_RE = re.compile(
    r"Engine\s+\d+:\s+"
    r"Avg prompt throughput:\s+(?P<prompt_tps>[\d.]+)\s+tokens/s,\s+"
    r"Avg generation throughput:\s+(?P<gen_tps>[\d.]+)\s+tokens/s,\s+"
    r"Running:\s+(?P<running>\d+)\s+reqs,\s+"
    r"Waiting:\s+(?P<waiting>\d+)\s+reqs,\s+"
    r"GPU KV cache usage:\s+(?P<kv_pct>[\d.]+)%,\s+"
    r"Prefix cache hit rate:\s+(?P<prefix_pct>[\d.]+)%"
)

# Per-request HTTP access log line, e.g.
# (APIServer pid=1) INFO: 127.0.0.1:34964 - "POST /v1/chat/completions HTTP/1.1" 200 OK
ACCESS_LINE_RE = re.compile(
    r"(?P<client>\d{1,3}(?:\.\d{1,3}){3}:\d+)\s+-\s+"
    r'"(?P<method>[A-Z]+)\s+(?P<path>\S+)\s+HTTP/[\d.]+"\s+(?P<status>\d+)'
)


@dataclass
class EngineSnapshot:
    """Most recent engine summary line parsed from container logs."""

    ts: float = 0.0
    prompt_tps: float = 0.0
    gen_tps: float = 0.0
    running: int = 0
    waiting: int = 0
    kv_pct: float = 0.0
    prefix_pct: float = 0.0


@dataclass
class AccessEvent:
    """One HTTP request observed in container logs."""

    ts: float
    client: str
    method: str
    path: str
    status: int


@dataclass
class WatchState:
    """Mutable shared state populated by the log tailer and read by the renderer."""

    engine: EngineSnapshot = field(default_factory=EngineSnapshot)
    recent_access: deque[AccessEvent] = field(default_factory=lambda: deque(maxlen=20))
    recent_log_lines: deque[str] = field(default_factory=lambda: deque(maxlen=ENGINE_LOG_BUFFER))
    # Concurrency-over-time: a short history of num_requests_running for the
    # sparkline, the live max-num-seqs ceiling, and the last preemption count
    # (to show a per-tick delta = "are we being preempted right now").
    running_history: deque[int] = field(default_factory=lambda: deque(maxlen=48))
    max_num_seqs: int = 0
    prev_preemptions: float = -1.0
    tailer_alive: bool = False
    tailer_error: str = ""


def _update_preemption_delta(state: WatchState, vllm: dict[str, float]) -> None:
    """Set ``vllm["preemptions_delta"]`` and advance ``state.prev_preemptions``.

    A transiently failed scrape returns {} (no "preemptions" key). When that
    happens the baseline must be LEFT untouched: resetting prev_preemptions to 0
    would make the next good scrape compute max(0, lifetime_total - 0) and flash
    a red "(+N)" equal to the lifetime preemption count, falsely signalling that
    live traffic is actively evicting requests.
    """
    if "preemptions" not in vllm:
        vllm["preemptions_delta"] = 0
        return
    cur_p = vllm["preemptions"]
    vllm["preemptions_delta"] = (
        max(0, cur_p - state.prev_preemptions) if state.prev_preemptions >= 0 else 0
    )
    state.prev_preemptions = cur_p


def parse_engine_line(line: str) -> dict[str, float] | None:
    """Parse a vLLM Engine summary log line.

    Returns parsed numeric fields, or None if the line is not an engine
    summary line. Public so tests can exercise the regex independently.
    """
    m = ENGINE_LINE_RE.search(line)
    if not m:
        return None
    return {
        "prompt_tps": float(m["prompt_tps"]),
        "gen_tps": float(m["gen_tps"]),
        "running": float(m["running"]),
        "waiting": float(m["waiting"]),
        "kv_pct": float(m["kv_pct"]),
        "prefix_pct": float(m["prefix_pct"]),
    }


def parse_access_line(line: str, now: float | None = None) -> AccessEvent | None:
    """Parse a vLLM HTTP access log line into an AccessEvent.

    Returns None if the line is not an access log entry. `now` defaults
    to time.time(); accepted as an argument so tests get deterministic
    timestamps.
    """
    m = ACCESS_LINE_RE.search(line)
    if not m:
        return None
    return AccessEvent(
        ts=now if now is not None else time.time(),
        client=m["client"],
        method=m["method"],
        path=m["path"],
        status=int(m["status"]),
    )


def _tail_container_logs(
    container: str,
    state: WatchState,
    stop_event: threading.Event,
) -> None:
    """Tail the vLLM container/pod logs and feed `state`.

    Host/docker mode: ``docker logs --tail 50 --follow <container>``.
    k3s mode: ``kubectl logs -f --tail=50 -n autosre deploy/<container>`` via
    the shared privileged runner (the k3s kubeconfig is root-owned). The vLLM
    log format is identical either way, so parsing is unchanged.

    Runs on a background thread. Exits when stop_event is set or when the
    subprocess dies. On any failure, sets state.tailer_error.
    """
    from autosre.config import is_k3s_mode

    try:
        if is_k3s_mode():
            from autosre import k3s_cmd

            proc = k3s_cmd.kubectl_popen(
                "logs", "-f", "--tail=50", "-n", _K3S_NAMESPACE, f"deploy/{container}"
            )
        else:
            if shutil.which("docker") is None:
                state.tailer_error = "docker not on PATH"
                return
            proc = subprocess.Popen(
                ["docker", "logs", "--tail", "50", "--follow", container],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
    except OSError as exc:
        state.tailer_error = f"failed to spawn log tailer: {exc}"
        return

    state.tailer_alive = True
    assert proc.stdout is not None
    try:
        for raw in proc.stdout:
            if stop_event.is_set():
                break
            line = raw.rstrip("\n")
            if not line:
                continue
            state.recent_log_lines.append(line)
            engine = parse_engine_line(line)
            if engine is not None:
                state.engine = EngineSnapshot(
                    ts=time.time(),
                    prompt_tps=engine["prompt_tps"],
                    gen_tps=engine["gen_tps"],
                    running=int(engine["running"]),
                    waiting=int(engine["waiting"]),
                    kv_pct=engine["kv_pct"],
                    prefix_pct=engine["prefix_pct"],
                )
                continue
            event = parse_access_line(line)
            if event is not None and event.path not in IGNORED_ACCESS_PATHS:
                state.recent_access.append(event)
    finally:
        state.tailer_alive = False
        with contextlib.suppress(Exception):
            proc.terminate()


def tcp_clients(port: int = DEFAULT_VLLM_PORT) -> list[dict[str, Any]]:
    """Snapshot of TCP connections to `port`.

    Uses `ss -ntp` and resolves the owning process via /proc when ss does
    not return user-level info for connections owned by other users (the
    common case here, since vLLM runs as root and the clients are us).
    Returns a list of dicts with keys: state, local, peer, owner.
    """
    if shutil.which("ss") is None:
        return []
    try:
        out = subprocess.check_output(
            ["ss", "-ntp"], stderr=subprocess.DEVNULL, text=True, timeout=2
        )
    except subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError:
        return []

    rows: list[dict[str, Any]] = []
    for line in out.splitlines()[1:]:  # skip header
        if f":{port}" not in line:
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        state = parts[0]
        local = parts[3]
        peer = parts[4]
        owner = " ".join(parts[5:]) if len(parts) > 5 else ""
        owner = owner.strip() or _resolve_owner_from_proc(peer)
        rows.append({"state": state, "local": local, "peer": peer, "owner": owner})
    return rows


def _resolve_owner_from_proc(peer: str) -> str:
    """Best-effort: map a peer address to a process via /proc/net/tcp.

    Returns empty string if resolution fails; callers should treat that
    as "unknown owner" without raising.
    """
    if ":" not in peer:
        return ""
    try:
        _, port = peer.rsplit(":", 1)
        port_hex = f"{int(port):04X}"
    except ValueError, TypeError:
        return ""

    inode = ""
    for tcp_path in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            with Path(tcp_path).open() as f:
                next(f)  # header
                for tcp_line in f:
                    cols = tcp_line.split()
                    if len(cols) < 10:
                        continue
                    # Local field is hex IP:PORT in /proc/net/tcp
                    local_hex = cols[1]
                    if not local_hex.endswith(port_hex):
                        continue
                    inode = cols[9]
                    break
            if inode:
                break
        except OSError:
            continue
    if not inode:
        return ""

    target = Path(f"socket:[{inode}]")
    for proc_dir in Path("/proc").iterdir():
        if not proc_dir.name.isdigit():
            continue
        fd_dir = proc_dir / "fd"
        try:
            for fd in fd_dir.iterdir():
                try:
                    if fd.readlink() == target:
                        with (proc_dir / "comm").open() as f:
                            return f.read().strip()
                except OSError:
                    continue
        except OSError:
            continue
    return ""


_SPARK_TICKS = "▁▂▃▄▅▆▇█"


def _sparkline(values: list[int], ceiling: int = 0) -> str:
    """Unicode sparkline of `values`, scaled to `ceiling` (0 = autoscale to max)."""
    if not values:
        return ""
    hi = ceiling if ceiling > 0 else max(values)
    if hi <= 0:
        return _SPARK_TICKS[0] * len(values)
    return "".join(_SPARK_TICKS[min(7, round(v / hi * 7))] for v in values)


def _fetch_max_num_seqs() -> int:
    """Best-effort live `--max-num-seqs` of the vLLM deployment (the concurrency
    ceiling), read from the running spec so a profile swap that changes the cap is
    reflected. 0 when it can't be read (host/docker mode or no access)."""
    try:
        from autosre.config import is_k3s_mode

        if not is_k3s_mode():
            return 0
        from autosre import k3s_cmd

        cp = k3s_cmd.kubectl(
            "-n",
            _K3S_NAMESPACE,
            "get",
            "deploy",
            LOCAL_CONTAINER,
            "-o",
            "jsonpath={.spec.template.spec.containers[0].args}",
        )
        if cp.returncode != 0:
            return 0
        m = re.search(r"--max-num-seqs[=\s]+(\d+)", cp.stdout)
        return int(m.group(1)) if m else 0
    except Exception:  # best-effort introspection; never break watch over it
        return 0


def _render_engine_table(state: WatchState, vllm: dict[str, Any]) -> Any:
    """Render the engine-state key/value table."""
    from rich.table import Table
    from rich.text import Text

    eng = state.engine
    engine_table = Table.grid(padding=(0, 2))
    engine_table.add_column(style="bold")
    engine_table.add_column(justify="right")

    # Concurrency vs the live ceiling - running / max-num-seqs is THE usage signal.
    # Without the cap you can't tell "1 running" = idle (1/4) from saturated (4/4).
    running = int(vllm.get("requests_running", eng.running))
    cap = int(vllm.get("max_num_seqs", state.max_num_seqs) or 0)
    if cap > 0:
        util = running / cap
        bar = "█" * running + "░" * max(0, cap - running)
        conc_style = "green" if util < 0.75 else "yellow" if util < 1.0 else "red"
        engine_table.add_row("Concurrency", Text(f"{running}/{cap}  {bar}", style=conc_style))
    else:
        engine_table.add_row("Running", Text(str(running), style="cyan"))

    # Waiting, split by reason: capacity (GPU full) vs deferred (we yielded).
    waiting = int(vllm.get("requests_waiting", eng.waiting))
    w_cap = int(vllm.get("waiting_capacity", 0))
    w_def = int(vllm.get("waiting_deferred", 0))
    wait_style = "green" if waiting == 0 else "yellow" if waiting <= 2 else "red"
    wait_txt = str(waiting) + (f"  (cap {w_cap} / defer {w_def})" if waiting else "")
    engine_table.add_row("Waiting", Text(wait_txt, style=wait_style))

    # Concurrency over time - see saturation/idle dynamics at a glance.
    spark = _sparkline(list(state.running_history), ceiling=cap)
    if spark:
        engine_table.add_row("Conc. history", Text(spark, style="cyan"))

    kv_metric = vllm.get("kv_cache_pct")
    kv_pct = kv_metric * 100 if kv_metric is not None else eng.kv_pct
    kv_style = "green" if kv_pct < 70 else "yellow" if kv_pct < 90 else "red"
    engine_table.add_row("GPU KV cache", Text(f"{kv_pct:.1f}%", style=kv_style))
    engine_table.add_row(
        "Prefix cache hit",
        f"{vllm.get('prefix_cache_hit_pct', eng.prefix_pct):.1f}%",
    )
    engine_table.add_row("Prompt tok/s", f"{vllm.get('prompt_tps', eng.prompt_tps):.0f}")
    engine_table.add_row("Gen tok/s", f"{vllm.get('gen_tps', eng.gen_tps):.0f}")
    engine_table.add_row(
        "TTFT p50 / p99 (ms)",
        f"{vllm.get('ttft_p50', 0) * 1000:.0f} / {vllm.get('ttft_p99', 0) * 1000:.0f}",
    )
    # TPOT = per-output-token decode latency (was parsed but never shown); the
    # single best "how fast is each stream decoding" signal.
    engine_table.add_row(
        "TPOT p50 / p99 (ms)",
        f"{vllm.get('tpot_p50', 0) * 1000:.0f} / {vllm.get('tpot_p99', 0) * 1000:.0f}",
    )

    # Preemptions: total + this-tick delta. A non-zero delta means live traffic is
    # actively evicting low-priority (coding/audit) requests right now.
    preempt = int(vllm.get("preemptions", 0))
    p_delta = int(vllm.get("preemptions_delta", 0))
    p_style = "green" if p_delta == 0 else "red"
    engine_table.add_row(
        "Preemptions", Text(f"{preempt}" + (f"  (+{p_delta})" if p_delta else ""), style=p_style)
    )

    # Finished-reason: `length` = answers truncated at max_tokens (oversized
    # batches / wasted retries) - a real efficiency signal.
    f_len = int(vllm.get("finished_length", 0))
    if f_len:
        engine_table.add_row(
            "Truncated (len)",
            Text(f"{f_len} / {int(vllm.get('finished_stop', 0)) + f_len} done", style="yellow"),
        )

    tailer_status = (
        Text("● log tailer attached", style="green")
        if state.tailer_alive
        else Text(
            f"○ log tailer detached: {state.tailer_error or 'idle'}",
            style="yellow",
        )
    )
    engine_table.add_row("", tailer_status)
    return engine_table


def _render_nv_table(nv: dict[str, float]) -> Any:
    """Render the nv-monitor (GB10 host) metrics table.

    Empty `nv` means nv-monitor isn't reachable - show an actionable
    hint instead of a blank table so the operator knows to run
    `autosre start` or `nv-monitor -n -p 9100` themselves.
    """
    from rich.table import Table
    from rich.text import Text

    nv_table = Table.grid(padding=(0, 2))
    nv_table.add_column(style="bold")
    nv_table.add_column(justify="right")

    if not nv:
        nv_table.add_row(
            Text("nv-monitor not reachable", style="yellow"),
            Text("autosre start", style="dim"),
        )
        return nv_table

    gpu_util = nv.get("gpu_util_pct", 0.0)
    gpu_util_style = "green" if gpu_util < 70 else "yellow" if gpu_util < 90 else "red"
    nv_table.add_row("GPU util", Text(f"{gpu_util:.1f}%", style=gpu_util_style))

    gpu_temp = nv.get("gpu_temp_c", 0.0)
    gpu_temp_style = "green" if gpu_temp < 70 else "yellow" if gpu_temp < 85 else "red"
    nv_table.add_row("GPU temp", Text(f"{gpu_temp:.0f}°C", style=gpu_temp_style))
    nv_table.add_row("GPU power", f"{nv.get('gpu_power_w', 0.0):.1f} W")
    nv_table.add_row("GPU clock", f"{nv.get('gpu_clock_mhz', 0.0):.0f} MHz")
    nv_table.add_row("CPU util", f"{nv.get('cpu_util_pct', 0.0):.1f}%")
    # CPU temp/freq + load-1m dropped: on the GB10 the Grace CPU is rarely the
    # constraint during inference and those rows were never actionable. RAM/Swap
    # stay - unified memory pressure is the real OOM precursor here.

    ram_used = nv.get("ram_used_gb", 0.0)
    ram_total = nv.get("ram_total_gb", 0.0)
    ram_pct = (ram_used / ram_total * 100) if ram_total else 0.0
    ram_style = "green" if ram_pct < 80 else "yellow" if ram_pct < 95 else "red"
    nv_table.add_row(
        "RAM",
        Text(f"{ram_used:.1f} / {ram_total:.0f} GB", style=ram_style),
    )

    swap_used = nv.get("swap_used_gb", 0.0)
    swap_total = nv.get("swap_total_gb", 0.0)
    swap_pct = (swap_used / swap_total * 100) if swap_total else 0.0
    swap_style = "green" if swap_pct < 25 else "yellow" if swap_pct < 75 else "red"
    nv_table.add_row(
        "Swap",
        Text(f"{swap_used:.1f} / {swap_total:.0f} GB", style=swap_style),
    )

    nv_table.add_row("Load 1m", f"{nv.get('load_1m', 0.0):.2f}")
    return nv_table


def _render_tcp_table(tcp: list[dict[str, Any]], port: int) -> Any:
    from rich.table import Table
    from rich.text import Text

    tcp_table = Table(
        title=f"TCP clients :{port}",
        show_header=True,
        header_style="bold",
        expand=True,
    )
    tcp_table.add_column("State")
    tcp_table.add_column("Peer")
    tcp_table.add_column("Owner")
    if not tcp:
        tcp_table.add_row("[dim]none[/]", "", "")
        return tcp_table

    for row in tcp:
        state_style = "green" if row["state"] == "ESTAB" else "dim"
        tcp_table.add_row(
            Text(row["state"], style=state_style),
            row["peer"],
            row["owner"] or "[dim]?[/]",
        )
    return tcp_table


def _render_access_table(events: list[AccessEvent], max_rows: int) -> Any:
    from rich.table import Table
    from rich.text import Text

    access_table = Table(
        title="HTTP access (live from container/pod logs)",
        show_header=True,
        header_style="bold",
        expand=True,
    )
    access_table.add_column("Time", style="dim", no_wrap=True)
    access_table.add_column("Status", no_wrap=True)
    access_table.add_column("Method", no_wrap=True)
    access_table.add_column("Path")
    access_table.add_column("Client", no_wrap=True)
    if not events:
        access_table.add_row("", "", "", "[dim]no requests yet[/]", "")
        return access_table

    for evt in events[-max_rows:]:
        status_style = "green" if evt.status < 400 else "yellow" if evt.status < 500 else "red"
        access_table.add_row(
            time.strftime("%H:%M:%S", time.localtime(evt.ts)),
            Text(str(evt.status), style=status_style),
            evt.method,
            evt.path,
            evt.client,
        )
    return access_table


def _render_completed_table(
    recent_requests: list[dict[str, Any]],
    max_rows: int,
    prompt_width: int,
) -> Any:
    from rich.table import Table
    from rich.text import Text

    completed = Table(
        title="Recent completed requests (from JSONL)",
        show_header=True,
        header_style="bold",
        expand=True,
    )
    completed.add_column("Time", style="dim", no_wrap=True)
    completed.add_column("Source", no_wrap=True)
    completed.add_column("Latency", justify="right", no_wrap=True)
    completed.add_column("Tokens (in/out)", justify="right", no_wrap=True)
    completed.add_column("Prompt", max_width=prompt_width)
    if not recent_requests:
        completed.add_row("", "", "", "", "[dim]no completed requests in log[/]")
        return completed

    for r in recent_requests[-max_rows:]:
        src = r.get("source", "?")
        src_style = "yellow" if src == "translation" else "cyan"
        lat_ms = r.get("elapsed_ms", 0)
        lat_style = "green" if lat_ms < 2000 else "yellow" if lat_ms < 5000 else "red"
        completed.add_row(
            time.strftime("%H:%M:%S", time.localtime(r.get("ts", 0))),
            Text(src, style=src_style),
            Text(f"{lat_ms:.0f}ms", style=lat_style),
            f"{r.get('input_tokens', 0)}/{r.get('output_tokens', 0)}",
            Text(str(r.get("prompt_prefix", "")), style="dim"),
        )
    return completed


def render_layout(
    state: WatchState,
    vllm: dict[str, Any],
    tcp: list[dict[str, Any]],
    recent_requests: list[dict[str, Any]],
    *,
    width: int = 100,
    height: int = 40,
    port: int = DEFAULT_VLLM_PORT,
    nv: dict[str, float] | None = None,
) -> Any:
    """Render the watch view sized to the host terminal.

    Wide terminals (>= WIDE_LAYOUT_MIN_COLS cols) get a side-by-side
    layout: engine + nv-monitor host metrics + TCP on the left, live
    HTTP access + recent completed requests on the right. Narrower
    terminals fall back to a vertical stack to avoid truncation. Row
    counts and prompt-column width scale with available height/width.

    `nv` is the snapshot returned by metrics.nv_monitor_metrics(); an
    empty dict renders an "nv-monitor not reachable" hint instead.
    """
    from rich.layout import Layout
    from rich.panel import Panel

    engine = _render_engine_table(state, vllm)
    nv_table = _render_nv_table(nv or {})
    tcp_table = _render_tcp_table(tcp, port)

    wide = width >= WIDE_LAYOUT_MIN_COLS
    if wide:
        access_rows = max(8, (height - 14) // 2)
        completed_rows = max(6, (height - 14) // 2)
        prompt_width = max(40, (width - WIDE_LAYOUT_MIN_COLS // 2) // 2)
    else:
        access_rows = 10
        completed_rows = 6
        prompt_width = 50

    access = _render_access_table(list(state.recent_access), access_rows)
    completed = _render_completed_table(recent_requests, completed_rows, prompt_width)

    title = f"[bold]autosre watch[/]  ·  {LOCAL_CONTAINER}  ·  [dim]q or Ctrl-C to exit[/]"

    if wide:
        layout = Layout(name="root")
        layout.split_column(
            Layout(name="body"),
        )
        layout["body"].split_row(
            Layout(name="left", ratio=2, minimum_size=42),
            Layout(name="right", ratio=3),
        )
        layout["left"].split_column(
            Layout(
                Panel(engine, title="vLLM engine", border_style="cyan"),
                name="engine",
                size=14,
            ),
            Layout(
                Panel(nv_table, title="GB10 host (nv-monitor)", border_style="yellow"),
                name="nv",
                size=14,
            ),
            Layout(
                Panel(tcp_table, border_style="blue"),
                name="tcp",
            ),
        )
        layout["right"].split_column(
            Layout(Panel(access, border_style="green"), name="access"),
            Layout(Panel(completed, border_style="magenta"), name="completed"),
        )
        return Panel(layout, title=title, border_style="cyan", height=height)

    # Narrow fallback: same content, stacked vertically.
    from rich.console import Group

    return Panel(
        Group(engine, nv_table, tcp_table, access, completed),
        title=title,
        border_style="cyan",
    )


def _nv_url_reachable(url: str, timeout: float = 1.0) -> bool:
    """True if `url` answers with HTTP 200 within `timeout` seconds.

    Used to decide whether to auto-launch nv-monitor in `run_watch`.
    Any error counts as unreachable - we don't care to distinguish
    connection-refused from timeout from 5xx; either way we'd want
    to try spawning a fresh nv-monitor.
    """
    try:
        resp = httpx.get(url, timeout=timeout)
    except Exception:
        return False
    return resp.status_code == 200


def _maybe_launch_nv_monitor(
    url: str,
    binary: Path = NV_MONITOR_BINARY,
    port: int = DEFAULT_NV_MONITOR_PORT,
    boot_timeout: float = NV_MONITOR_BOOT_TIMEOUT,
) -> subprocess.Popen[bytes] | None:
    """Auto-launch nv-monitor when its URL is unreachable.

    Returns the spawned Popen if we started one, else None. Callers are
    responsible for terminating the returned process on shutdown - we
    only auto-kill processes we explicitly spawned (never `pkill -f
    nv-monitor`, which could clobber an unrelated session).

    The caller passes the resolved URL. We only auto-launch when:
      - the URL is unreachable, AND
      - the binary exists at `binary` (default ~/tools/nv-monitor/nv-monitor).

    A custom `--nv-url` pointing at a remote / non-default port still
    counts here only if the binary exists locally; otherwise we leave
    the "not reachable" hint visible so the operator can fix it.
    """
    if _nv_url_reachable(url):
        return None
    if not binary.exists():
        return None

    try:
        proc = subprocess.Popen(
            [str(binary), "-n", "-p", str(port)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError:
        return None

    deadline = time.monotonic() + boot_timeout
    while time.monotonic() < deadline:
        if _nv_url_reachable(url, timeout=0.5):
            return proc
        if proc.poll() is not None:
            # The process died before becoming reachable; nothing to clean up.
            return None
        time.sleep(0.2)
    # Process is running but didn't open the port in time; return it
    # anyway so the caller cleans it up on exit. The renderer will keep
    # showing the "not reachable" hint until /metrics responds.
    return proc


def _key_listener(stop_event: threading.Event) -> None:
    """Set stop_event when the user presses 'q' (or Q).

    Puts stdin into cbreak mode (ISIG remains enabled so Ctrl-C still
    delivers SIGINT) and polls with a short select() timeout so the
    thread notices stop_event being set elsewhere - e.g. by Ctrl-C -
    and exits without leaving the terminal in raw mode.

    No-op when stdin is not a tty (CI, piped invocations) or on
    platforms without termios (Windows). Failures during setup are
    swallowed because losing 'q' is far less important than crashing
    the watch loop.
    """
    import select
    import sys

    try:
        import termios
        import tty
    except ImportError:
        return

    if not sys.stdin.isatty():
        return

    fd = sys.stdin.fileno()
    try:
        old_attrs = termios.tcgetattr(fd)
    except termios.error:
        return

    try:
        tty.setcbreak(fd)
        while not stop_event.is_set():
            try:
                ready, _, _ = select.select([sys.stdin], [], [], 0.2)
            except OSError, ValueError:
                break
            if not ready:
                continue
            try:
                ch = sys.stdin.read(1)
            except OSError, ValueError:
                break
            if ch.lower() == "q":
                stop_event.set()
                break
    finally:
        with contextlib.suppress(termios.error, OSError):
            termios.tcsetattr(fd, termios.TCSADRAIN, old_attrs)


def run_watch(
    refresh: float = 1.0,
    port: int = DEFAULT_VLLM_PORT,
    nv_url: str = DEFAULT_NV_MONITOR_URL,
) -> None:
    """Open the live watch view. Blocks until 'q' or Ctrl-C.

    Spawns two background threads - a docker-logs tailer and a keyboard
    listener - and a foreground loop that polls vLLM /metrics + ss +
    nv-monitor /metrics + the JSONL log every `refresh` seconds, then
    redraws the Rich Live panel. Sized to the host terminal each
    refresh so resizing tmux panes mid-session reflows without restart.
    """
    from rich.console import Console
    from rich.live import Live

    from .metrics import nv_monitor_metrics, read_recent_requests, vllm_metrics

    state = WatchState()
    stop_event = threading.Event()

    # Auto-launch nv-monitor if its URL is unreachable and the binary
    # is available locally. We hold the Popen so we can SIGTERM it on
    # exit - we never pkill -f nv-monitor because that could clobber an
    # unrelated session.
    nv_proc = _maybe_launch_nv_monitor(nv_url)

    tailer = threading.Thread(
        target=_tail_container_logs,
        args=(LOCAL_CONTAINER, state, stop_event),
        daemon=True,
        name="autosre-watch-tailer",
    )
    tailer.start()

    keys = threading.Thread(
        target=_key_listener,
        args=(stop_event,),
        daemon=True,
        name="autosre-watch-keys",
    )
    keys.start()

    console = Console()

    def _layout() -> Any:
        return render_layout(
            state,
            vllm,
            tcp,
            recent,
            width=console.size.width,
            height=console.size.height,
            port=port,
            nv=nv,
        )

    vllm: dict[str, Any] = {}
    tcp: list[dict[str, Any]] = []
    recent: list[dict[str, Any]] = []
    nv: dict[str, float] = {}
    state.max_num_seqs = _fetch_max_num_seqs()  # concurrency ceiling (live spec)
    try:
        with Live(
            _layout(),
            console=console,
            refresh_per_second=max(1, int(1 / refresh)),
            screen=False,
        ) as live:
            while not stop_event.is_set():
                from autosre.config import get_vllm_url, is_k3s_mode

                metrics_url = (
                    f"{get_vllm_url()}/metrics"
                    if is_k3s_mode()
                    else f"http://localhost:{port}/metrics"
                )
                vllm = vllm_metrics(metrics_url)
                vllm["max_num_seqs"] = state.max_num_seqs
                state.running_history.append(int(vllm.get("requests_running", 0)))
                _update_preemption_delta(state, vllm)
                tcp = tcp_clients(port)
                nv = nv_monitor_metrics(nv_url)
                recent = read_recent_requests(20)
                live.update(_layout())
                # Interruptible sleep so 'q' exits within `refresh`s.
                stop_event.wait(refresh)
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        # Both helper threads are daemon=True and check stop_event on a
        # short timeout, so they exit promptly without join(). We avoid
        # blocking on docker logs in case the daemon is unresponsive.
        if nv_proc is not None and nv_proc.poll() is None:
            with contextlib.suppress(OSError, ProcessLookupError):
                nv_proc.terminate()
                try:
                    nv_proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    nv_proc.kill()
