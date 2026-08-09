"""Interactive TUI for autosre - Rich-based terminal interface."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any, cast

import httpx
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

console = Console()


def _health(url: str) -> bool:
    try:
        return httpx.get(url, timeout=1, verify=False).status_code == 200  # noqa: S501
    except Exception:
        return False


def _parse_container_logs(container: str, tail: int = 50) -> str:
    """Get recent docker logs for a container. Returns empty string on failure."""
    try:
        r = subprocess.run(
            ["docker", "logs", f"--tail={tail}", container],
            capture_output=True,
            text=True,
            check=False,
            timeout=2,
        )
        return (r.stderr + r.stdout) if r.returncode == 0 else ""
    except Exception:
        return ""


def _get_loading_progress(container: str = "autosre-vllm-local") -> str | None:
    """Parse docker logs to get vLLM loading progress with stage tracking.

    Startup stages (typical ~3 min for INT4 35B):
      1. Patching       (~2s)   - INT8 LM Head runtime patch
      2. Initializing    (~5s)   - vLLM engine config
      3. Loading weights (~15s)  - fastsafetensors shards
      4. Profiling       (~60s)  - KV cache + MoE kernel profiling
      5. Starting API    (~5s)   - uvicorn startup
    """
    import re

    logs = _parse_container_logs(container)
    if not logs.strip():
        return None

    # Stages are checked in reverse order: the latest stage wins
    stages: list[tuple[str, str]] = [
        ("Application startup complete", "[5/5] API starting..."),
        ("Available KV cache memory", "[4/5] KV cache allocation..."),
        ("Model loading took", "[4/5] Profiling..."),
        ("Initializing", "[2/5] Initializing vLLM engine..."),
        ("non-default args", "[2/5] Initializing vLLM engine..."),
        ("INT8 LM Head", "[1/5] Applying patches..."),
        ("Starting vLLM", "[1/5] Starting vLLM..."),
    ]

    # Weight loading progress (most detailed)
    matches = re.findall(
        r"Loading.*safetensors.*?(\d+)%\s+Completed\s+\|\s+(\d+)/(\d+)",
        logs,
    )
    if matches:
        pct, done, total = matches[-1]
        return f"[3/5] Loading weights: {pct}% ({done}/{total} shards)"

    for marker, msg in stages:
        if marker in logs:
            return msg

    return "[1/5] Starting container..."


def _get_scribe_loading(container: str) -> str | None:
    """Parse scribe container loading status."""
    import re

    logs = _parse_container_logs(container, tail=20)
    if not logs.strip():
        return None

    if "Application startup complete" in logs:
        return None  # healthy

    matches = re.findall(r"Loading.*?(\d+)%\s+Completed\s+\|\s+(\d+)/(\d+)", logs)
    if matches:
        pct, done, total = matches[-1]
        return f"Loading: {pct}% ({done}/{total})"

    if "Model loading took" in logs:
        return "Profiling..."

    if "Initializing" in logs or "Starting" in logs:
        return "Initializing..."

    return None


def _gpu_processes() -> list[dict[str, Any]]:
    """Get GPU processes with PID, friendly name, and VRAM usage.

    Resolves PIDs to docker containers or known process names so the TUI
    can show "scribe-tts: 4.4 GB" instead of "python: 4.4 GB".
    """
    try:
        r = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=2,
        )
    except Exception:
        return []

    procs = []
    for line in r.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            pid = int(parts[0])
            mb = int(parts[2])
        except ValueError:
            continue
        pname = parts[1]
        label = _resolve_gpu_pid(pid, pname)
        procs.append({"pid": pid, "name": label, "raw_name": pname, "mb": mb})

    procs.sort(key=lambda p: -cast("int", p["mb"]))
    return procs


# Cache PID → friendly name (rebuilt on each TUI tick is fine; PIDs are stable)
_pid_label_cache: dict[int, str] = {}


def _resolve_gpu_pid(pid: int, fallback_name: str) -> str:
    """Map a GPU process PID to its container name or model identity."""
    cached = _pid_label_cache.get(pid)
    if cached:
        return cached

    # Walk up the process tree to find a containerd-shim parent → docker container
    try:
        with Path(f"/proc/{pid}/status").open() as f:
            content = f.read()
        ppid = None
        for line in content.splitlines():
            if line.startswith("PPid:"):
                ppid = int(line.split()[1])
                break

        # Check if direct parent is containerd-shim → docker container
        # The cgroup file gives us the container ID directly
        with Path(f"/proc/{pid}/cgroup").open() as f:
            cgroup = f.read()
        for line in cgroup.splitlines():
            if "docker" in line or "containers" in line:
                import re

                m = re.search(r"([0-9a-f]{12,})", line)
                if m:
                    cid = m.group(1)[:12]
                    # Resolve to container name
                    try:
                        nr = subprocess.run(
                            ["docker", "inspect", "-f", "{{.Name}}", cid],
                            capture_output=True,
                            text=True,
                            check=False,
                            timeout=1,
                        )
                        if nr.returncode == 0 and nr.stdout.strip():
                            name = nr.stdout.strip().lstrip("/")
                            _pid_label_cache[pid] = name
                            return name
                    except Exception:
                        pass
                    _pid_label_cache[pid] = f"docker:{cid[:8]}"
                    return _pid_label_cache[pid]

        # Not in a container - check command line for vllm/uvicorn hints
        try:
            with Path(f"/proc/{pid}/cmdline").open() as f:
                cmdline = f.read().replace("\0", " ")
        except Exception:
            cmdline = ""

        if "EngineCore" in fallback_name and ppid:
            try:
                with Path(f"/proc/{ppid}/cmdline").open() as f:
                    parent_cmdline = f.read().replace("\0", " ")
                cmdline = parent_cmdline or cmdline
            except Exception:
                pass

        # Extract model name from vllm cmdline: "vllm serve <model>"
        if "vllm" in cmdline.lower():
            import re

            m = re.search(r"vllm\s+serve\s+(\S+)", cmdline)
            if m:
                model = m.group(1).split("/")[-1][:24]
                _pid_label_cache[pid] = f"vllm:{model}"
                return _pid_label_cache[pid]
            _pid_label_cache[pid] = "vllm"
            return "vllm"
    except Exception:
        pass

    # Fallback: just the process name
    _pid_label_cache[pid] = fallback_name[:20]
    return _pid_label_cache[pid]


def _gpu_pid_utilization() -> dict[int, int]:
    """Return {PID: SM%} for GPU processes.

    Uses `nvidia-smi pmon` for per-process compute utilization.
    Empty dict means GPU is fully idle.
    """
    try:
        r = subprocess.run(
            ["nvidia-smi", "pmon", "-c", "1", "-s", "u"],
            capture_output=True,
            text=True,
            check=False,
            timeout=2,
        )
    except Exception:
        return {}

    util: dict[int, int] = {}
    for line in r.stdout.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split()
        # Format: gpu pid type sm mem enc dec ... command
        if len(parts) < 5:
            continue
        try:
            pid = int(parts[1])
            sm_str = parts[3]
            if sm_str != "-":
                util[pid] = int(sm_str)
        except ValueError, IndexError:
            continue
    return util


def _mem_info() -> dict[str, int]:
    try:
        r = subprocess.run(["free", "-m"], capture_output=True, text=True, check=False)
        lines = r.stdout.strip().splitlines()
        mem = lines[1].split()
        swap_line = [ln for ln in lines if ln.startswith("Swap")]
        swap = swap_line[0].split() if swap_line else ["Swap:", "0", "0", "0"]
        return {
            "total": int(mem[1]),
            "used": int(mem[2]),
            "available": int(mem[6]),
            "swap_used": int(swap[2]),
        }
    except Exception:
        return {"total": 0, "used": 0, "available": 0, "swap_used": 0}


def _nv_metrics() -> dict[str, str | float]:
    """Fetch key metrics from nv-monitor prometheus endpoint."""
    result: dict[str, str | float] = {}
    try:
        resp = httpx.get("http://localhost:9100/metrics", timeout=1)
        for line in resp.text.splitlines():
            if line.startswith("#"):
                continue
            if "nv_cpu_usage_percent" in line and 'cpu="overall"' in line:
                result["cpu_pct"] = float(line.split()[-1])
            elif "nv_cpu_temperature" in line:
                result["cpu_temp"] = float(line.split()[-1])
            elif "nv_gpu_utilization_percent" in line:
                result["gpu_pct"] = float(line.split()[-1])
            elif "nv_gpu_temperature" in line:
                result["gpu_temp"] = float(line.split()[-1])
            elif "nv_gpu_power_watts" in line:
                result["gpu_power"] = float(line.split()[-1])
            elif "nv_memory_used_bytes" in line and "bufcache" not in line:
                result["mem_used_gb"] = float(line.split()[-1]) / 1e9
            elif "nv_memory_total_bytes" in line:
                result["mem_total_gb"] = float(line.split()[-1]) / 1e9
            elif "nv_swap_used_bytes" in line:
                result["swap_mb"] = float(line.split()[-1]) / 1e6
            elif "nv_load_average" in line and "1m" in line:
                result["load_1m"] = float(line.split()[-1])
    except Exception:
        pass
    return result


def _model_info(port: int) -> dict[str, str]:
    try:
        r = httpx.get(f"http://localhost:{port}/v1/models", timeout=1)
        d = r.json()["data"][0]
        return {"id": d["id"], "ctx": f"{d['max_model_len'] // 1024}K"}
    except Exception:
        return {"id": "unknown", "ctx": "?"}


def _container_info() -> list[dict[str, Any]]:
    """Get container names, status, uptime, restart count."""
    try:
        r = subprocess.run(
            [
                "docker",
                "ps",
                "-a",
                "--format",
                "{{.Names}}\t{{.Status}}\t{{.RunningFor}}",
                "--filter",
                "name=scribe",
                "--filter",
                "name=autosre",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=2,
        )
        containers = []
        for line in r.stdout.strip().splitlines():
            if not line.strip():
                continue
            parts = line.split("\t")
            name = parts[0] if parts else ""
            status = parts[1] if len(parts) > 1 else ""
            uptime = parts[2] if len(parts) > 2 else ""
            # Status reads like Up 2 hours (Restarting); pull the restart count
            restarts = 0
            try:
                ri = subprocess.run(
                    ["docker", "inspect", "-f", "{{.RestartCount}}", name],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=1,
                )
                restarts = int(ri.stdout.strip()) if ri.returncode == 0 else 0
            except Exception:
                pass
            containers.append(
                {"name": name, "status": status, "uptime": uptime, "restarts": restarts}
            )
        return containers
    except Exception:
        return []


def _disk_usage() -> dict[str, str]:
    """Get sizes of key directories.

    The meeting-scribe path is taken from ``$MEETING_SCRIBE_REPO``
    when set, falling back to ``~/meeting-scribe`` (the layout
    produced by meeting-scribe's bootstrap.sh)."""
    import os

    scribe_root = os.environ.get("MEETING_SCRIBE_REPO", "").strip() or str(
        Path.home() / "meeting-scribe"
    )
    result = {}
    dirs = {
        "HF Cache": "/data/huggingface",
        "Meetings": str(Path(scribe_root).expanduser() / "meetings"),
        "Proxy Logs": str(Path.home() / ".local/share/autosre"),
    }
    for label, path in dirs.items():
        try:
            r = subprocess.run(
                ["du", "-sh", path],
                capture_output=True,
                text=True,
                check=False,
                timeout=2,
            )
            if r.returncode == 0:
                result[label] = r.stdout.split()[0]
        except Exception:
            pass
    return result


def _hotspot_info() -> dict[str, Any] | None:
    """Get hotspot status from nmcli."""
    try:
        r = subprocess.run(
            ["nmcli", "-t", "-f", "NAME,TYPE,DEVICE", "con", "show", "--active"],
            capture_output=True,
            text=True,
            check=False,
            timeout=1,
        )
        for line in r.stdout.strip().splitlines():
            if "wireless" in line and ("AP" in line or "Demo" in line or "Hotspot" in line):
                name = line.split(":")[0]
                # Get SSID
                sr = subprocess.run(
                    ["nmcli", "-t", "-f", "802-11-wireless.ssid", "con", "show", name],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=1,
                )
                ssid = sr.stdout.strip().split(":")[-1] if sr.returncode == 0 else name
                cr = subprocess.run(
                    ["bash", "-c", "arp -an | grep -c '10.42.0.'"],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=1,
                )
                clients = int(cr.stdout.strip()) if cr.returncode == 0 else 0
                return {"ssid": ssid, "clients": clients}
    except Exception:
        pass
    return None


def _bar(pct: float, width: int = 15) -> str:
    """Bar chart: ████████░░░░░░░ 50%"""
    filled = int(pct / 100 * width)
    return "█" * filled + "░" * (width - filled)


def render_menu() -> None:
    """Render the action menu (standalone, used by tests)."""
    actions = Table(show_header=False, box=None, padding=(0, 1), expand=True)
    for _ in range(6):
        actions.add_column("", justify="center")
    actions.add_row(
        "[bold cyan]1[/] Launch Claude",
        "[bold cyan]2[/] Swarm Demo",
        "[bold cyan]3[/] Benchmark",
        "[bold cyan]4[/] Smoke Test",
        "[bold cyan]5[/] Tech Audit",
        "[bold cyan]q[/] Quit",
    )
    console.print(Panel(actions, border_style="dim", padding=(0, 1)))


def _read_key_with_timeout(timeout: float = 5.0) -> str | None:
    """Read a single keypress with timeout. Returns None on timeout."""
    import select
    import sys

    if not sys.stdin.isatty():
        return Prompt.ask(
            "\n[bold cyan]>[/]", choices=["1", "2", "3", "4", "5", "s", "q"], default="s"
        )

    import termios
    import tty

    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ready, _, _ = select.select([sys.stdin], [], [], timeout)
        if ready:
            return sys.stdin.read(1)
        return None
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


def main() -> None:
    """Interactive TUI main loop with auto-refresh.

    The TUI runs full-screen in the current pane. When the user picks
    an action (Claude Code, swarm demo, audit) the TUI process is
    replaced in-place via ``os.execvp`` so that pane becomes the main
    Claude / team-leader window - no tmux splits, no cramped sidebar.
    """
    from io import StringIO
    from pathlib import Path

    from . import tmux as tmux_mod
    from .tui_bench import run_benchmark, run_smoke
    from .tui_render import render_status, render_status_compact, render_status_vertical

    refresh_interval = 2.0  # seconds - enough to avoid flicker, short enough to feel live
    _last_output = ""  # cache last render to avoid blank screen on error

    def _dispatch_cmd(cmd: list[str], label: str) -> None:  # noqa: ARG001 - label kept for API symmetry
        """Replace the TUI with ``cmd`` in the current pane.

        The dispatched process inherits the TUI's cwd, which is
        whatever the operator invoked ``autosre`` from. Override via
        ``$AUTOSRE_DISPATCH_CWD`` if you want commands to land in a
        specific working tree (e.g. the autosre source checkout)."""
        override = os.environ.get("AUTOSRE_DISPATCH_CWD", "").strip()
        if override:
            target = Path(override).expanduser()
            if target.is_dir():
                os.chdir(target)
        os.execvp(cmd[0], cmd)

    while True:
        # Render to buffer first, then clear+print atomically - no blank flashes
        try:
            buf = StringIO()
            buf_console = Console(
                file=buf, width=console.width, height=console.height, force_terminal=True
            )
            ph = tmux_mod.pane_height() if tmux_mod.in_tmux() else None
            pw = tmux_mod.pane_width() if tmux_mod.in_tmux() else None
            # Render-variant selection is a pure (width, height) function
            # so manual resizes (tmux prefix-</>/resize-pane) flip the
            # layout naturally without any signal handling:
            #
            # wide + tall → full 3-column render_status
            # narrow+tall → vertical stacked sidebar
            # short → 3-line compact glance
            if pw is not None and ph is not None:
                if pw >= 100 and ph >= 26:
                    variant = "full"
                elif pw >= 50 and ph >= 28:
                    variant = "vertical"
                else:
                    variant = "compact"
            else:
                variant = "full"

            if variant == "full":
                panel = render_status()
            elif variant == "vertical":
                panel = render_status_vertical()
            else:
                panel = render_status_compact()
            buf_console.print(panel)

            show_menu_inline = variant == "full"
            if show_menu_inline:
                actions = Table(show_header=False, box=None, padding=(0, 1), expand=True)
                for _ in range(6):
                    actions.add_column("", justify="center")
                actions.add_row(
                    "[bold cyan]1[/] Launch Claude",
                    "[bold cyan]2[/] Swarm Demo",
                    "[bold cyan]3[/] Benchmark",
                    "[bold cyan]4[/] Smoke Test",
                    "[bold cyan]5[/] Tech Audit",
                    "[bold cyan]q[/] Quit",
                )
                buf_console.print(Panel(actions, border_style="dim", padding=(0, 1)))
                buf_console.print("\n[dim]Live refresh. Press a key to act.[/]")
            _last_output = buf.getvalue()
        except Exception as e:
            # On render error, show last known good output + error
            if not _last_output:
                _last_output = f"[red]Render error: {e}[/]\n"

        console.clear()
        console.file.write(_last_output)
        console.file.flush()

        choice = _read_key_with_timeout(refresh_interval)

        if choice is None:
            continue  # auto-refresh
        if choice in ("q", "Q", "\x03"):  # q or Ctrl+C
            break
        if choice in ("s", "S"):
            continue  # manual refresh
        if choice == "1":
            _dispatch_cmd(["autosre", "claude"], "Launching Claude Code")
        elif choice == "2":
            console.print()
            from .demo import SCENARIOS

            for sid, s in SCENARIOS.items():
                console.print(f"  [bold cyan]{sid}[/]) {s['name']}")
                console.print(f"     [dim]{s['desc']}[/]")
            scenario_choice = Prompt.ask("\n[bold]Scenario[/]", choices=[str(i) for i in SCENARIOS])
            _dispatch_cmd(
                ["autosre", "swarm-demo", "run", scenario_choice],
                "Launching swarm demo",
            )
        elif choice == "3":
            run_benchmark()
        elif choice == "4":
            run_smoke()
        elif choice == "5":
            _dispatch_cmd(
                [
                    "autosre",
                    "claude",
                    "Use agent teams to audit this codebase for tech debt. Spawn 4 agents in parallel: "
                    "(1) scan all Python files for hardcoded ports, IPs, URLs, and model names; "
                    "(2) find stale references to old models like nemotron or the FP8 checkpoint; "
                    "(3) check consistency between recipes, vllm.py models dict, and docker configs; "
                    "(4) validate that README and CLAUDE.md match actual behavior. "
                    "Each agent reports independently.",
                ],
                "Launching tech debt audit",
            )
