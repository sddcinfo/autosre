"""CLI entry point for autosre."""

import json
import sys
import time
from pathlib import Path

import click
import httpx

from . import __version__

# detect_platform / get_backend are re-exported explicitly (the `as` form) so the
# autosre/commands/* modules can resolve the test-patched `autosre.cli.<name>`
# attribute at call time and still type-check under strict mypy. k3s-only: vLLM
# is the single backend, so there is no host active-state to load.
from .backends import BackendType
from .backends import (
    detect_platform as detect_platform,  # noqa: PLC0414  (explicit re-export for _cli.*)
)
from .backends import get_backend as get_backend  # noqa: PLC0414
from .models import OPUS_1M


def _resolve_backend(backend: str) -> BackendType:
    """Resolve backend string to BackendType (k3s-only: always vLLM)."""
    return BackendType.VLLM if backend in ("auto", "vllm") else BackendType(backend)


@click.group(invoke_without_command=True)
@click.version_option(version=__version__)
@click.pass_context
def cli(ctx: click.Context) -> None:
    """Auto-SRE: Local LLM server management for Claude Code.

    Run with no arguments to open the interactive dashboard.
    """
    if ctx.invoked_subcommand is None:
        from .tui import main

        main()


@cli.command()
@click.option("--force", "-f", is_flag=True, help="Force reinstall")
def setup(force: bool) -> None:
    """Check the k3s vLLM stack is reachable.

    k3s-only: the stack is deployed via helm (``autosre k3s up``); there is no
    host backend to install.
    """
    b = get_backend(BackendType.VLLM)

    ok, missing = b.check_requirements()
    if not ok:
        click.secho("Missing requirements:", fg="red")
        for m in missing:
            click.echo(f"  - {m}")
        sys.exit(1)

    if not b.setup(force=force):
        sys.exit(1)


@cli.command()
def stop() -> None:
    """Scale the autosre vLLM to 0 and wait for the pod to be gone (free the GPU).

    k3s-only: this scales the ``autosre-vllm-local`` deployment to 0 and waits
    for the pod to terminate, so the GB10 is genuinely freed. The proxy / codex
    / browser pods (cheap, no GPU) stay up so ``autosre claude`` reports "vLLM
    down" cleanly. The helm release is kept; full teardown is ``autosre k3s
    down``.
    """
    from autosre import k3s_lifecycle as k3l

    runner = k3l.live_runner()
    if k3l.namespace_missing(runner):
        click.echo("  autosre stack not deployed (nothing to stop).")
        return

    rc, out = k3l.scale_vllm(runner, 0)
    if rc != 0:
        click.secho(f"  scale failed: {out[:200]}", fg="red")
        sys.exit(1)
    click.echo("  vLLM: scaling to 0, waiting for pod to terminate...")
    if k3l.wait_pod_gone(runner):
        click.secho("  vLLM: stopped (GPU freed)", fg="green")
    else:
        click.secho("  vLLM: scale issued but pod still terminating", fg="yellow")


@cli.command()
@click.option("--backend", "-b", type=click.Choice(["vllm"]), default="vllm", help="Backend (vllm)")
def status(backend: str) -> None:  # noqa: ARG001 - single backend; flag kept for compatibility
    """Show autosre pod + pinned-endpoint health (k3s)."""
    from autosre import k3s_cmd
    from autosre import k3s_lifecycle as k3l

    click.secho("Pods:", bold=True)
    pods = k3s_cmd.kubectl("get", "pods", "-n", "autosre")
    click.echo((pods.stdout or pods.stderr).rstrip())
    click.echo()

    click.secho("Endpoints:", bold=True)
    for name, ok in k3l.pinned_endpoint_health().items():
        mark = click.style("OK", fg="green") if ok else click.style("DOWN", fg="red")
        click.echo(f"  {name:22} {mark}")

    b = get_backend(BackendType.VLLM)
    s = b.status()
    click.echo()
    click.echo(f"  vLLM model: {s.get('model', 'unknown')}")
    click.echo(f"  vLLM URL:   {s.get('api_url', 'unknown')}")


@cli.command("precommit")
@click.option("--verbose", "-v", is_flag=True, default=False)
@click.option(
    "--warn-only",
    is_flag=True,
    default=False,
    help="Treat all hits as warnings (exit 0 even on block-level findings).",
)
@click.option(
    "--include-all-tracked",
    is_flag=True,
    default=False,
    help="Scan every tracked file (deep scan) instead of only the working tree.",
)
@click.pass_context
def precommit(
    ctx: click.Context,
    verbose: bool,
    warn_only: bool,
    include_all_tracked: bool,
) -> None:
    """Scan autosre working tree for sensitive data before commit.

    Uses the vendored ``precommit_scanner`` module - no external tool
    required. Flags credentials, private keys, MAC/IP leaks, and other
    block-level patterns.
    """
    from autosre import precommit_scanner

    repo_root = Path(__file__).resolve().parents[1]
    ctx.invoke(
        precommit_scanner.precommit,
        repo=repo_root,
        include_staged=True,
        include_all_tracked=include_all_tracked,
        verbose=verbose,
        warn_only=warn_only,
    )


@cli.command()
@click.option(
    "--prompt", "-p", default="Say 'hello world' and nothing else.", help="Test prompt to send"
)
def test(prompt: str) -> None:
    """Send a test prompt to verify the server is working."""
    click.echo("Testing server connection...")
    click.echo()

    b = get_backend(BackendType.VLLM)

    if not b.is_healthy():
        click.secho("ERROR: vLLM/proxy not responding. Run 'autosre start' first.", fg="red")
        sys.exit(1)

    try:
        model_id = b.get_claude_model_arg("")
    except RuntimeError as e:
        click.secho(f"ERROR: {e}", fg="red")
        sys.exit(1)

    click.echo(f"Backend: {b.name}")
    click.echo(f"Model: {model_id}")
    click.echo(f"Prompt: {prompt}")
    click.echo()

    try:
        with httpx.Client(timeout=60) as client:
            start_time = time.time()
            resp = client.post(
                f"{b.get_claude_env()['ANTHROPIC_BASE_URL']}/v1/messages",
                headers={
                    "Content-Type": "application/json",
                    "x-api-key": b.get_claude_env().get("ANTHROPIC_AUTH_TOKEN", "test"),
                },
                json={
                    "model": model_id,
                    "max_tokens": 100,
                    "messages": [{"role": "user", "content": prompt}],
                },
            )
            elapsed = time.time() - start_time

            if resp.status_code != 200:
                click.secho(f"ERROR: Server returned {resp.status_code}", fg="red")
                click.echo(resp.text)
                sys.exit(1)

            data = resp.json()
            content_blocks = data.get("content", [])

            text_parts = []
            for block in content_blocks:
                if block.get("type") == "thinking":
                    text_parts.append(f"[thinking] {block.get('thinking', '')}")
                elif block.get("type") == "text":
                    text_parts.append(block.get("text", ""))
            text = "\n".join(text_parts)
            usage = data.get("usage", {})

            click.secho("Response:", fg="cyan", bold=True)
            click.echo(text or "(empty - model may need different prompt format)")
            click.echo()
            click.echo(
                f"Tokens: {usage.get('input_tokens', '?')} in / {usage.get('output_tokens', '?')} out"
            )
            click.echo(f"Time: {elapsed:.2f}s")
            click.echo()
            click.secho("Server is working correctly!", fg="green")

    except httpx.TimeoutException:
        click.secho("ERROR: Request timed out", fg="red")
        sys.exit(1)
    except Exception as e:
        click.secho(f"ERROR: {e}", fg="red")
        sys.exit(1)


@cli.command("ui")
def tui() -> None:
    """Interactive TUI dashboard - status, benchmarks, demos."""
    from .tui import main

    main()


@cli.command()
@click.option(
    "--refresh",
    type=float,
    default=1.0,
    show_default=True,
    help="Refresh interval in seconds.",
)
@click.option(
    "--port",
    type=int,
    default=8010,
    show_default=True,
    help="vLLM API port (also used for the TCP-client snapshot).",
)
@click.option(
    "--nv-url",
    type=str,
    default="http://localhost:9100/metrics",
    show_default=True,
    help="nv-monitor Prometheus URL. Default matches `autosre start`'s "
    "headless launch (`nv-monitor -n -p 9100`).",
)
def watch(refresh: float, port: int, nv_url: str) -> None:
    """Live introspection of the local vLLM instance + GB10 host.

    Combines vLLM /metrics, docker-logs streaming, TCP client snapshot,
    nv-monitor host metrics (GPU util/temp/power, CPU, RAM, swap), and
    the recent-request JSONL log into one Rich live view. Press 'q' or
    Ctrl-C to exit.

    Unlike `autosre metrics --follow`, this command tails the vLLM
    container log so per-request HTTP events appear the moment vLLM
    handles them - not only when the proxy / scribe finalizes its JSONL
    entry after the response completes. nv-monitor surfaces GB10
    unified-memory and Grace big.LITTLE signals that vLLM's /metrics
    can't see.
    """
    from .watch import run_watch

    run_watch(refresh=refresh, port=port, nv_url=nv_url)


@cli.command()
def backends() -> None:
    """List available backends. k3s-only: vLLM is the single backend."""
    detected = detect_platform()
    b = get_backend(detected)
    click.echo("Available backends:")
    click.echo()
    click.echo(f"  {detected.value:10} - {b.description} {click.style('(k3s)', fg='cyan')}")
    click.echo()
    click.echo(f"Default backend: {detected.value}")


@cli.command()
@click.option("--model", "-m", multiple=True, help="Model name or index to bench (default: all)")
@click.option("--list", "list_models", is_flag=True, help="List available models for benchmarking")
@click.option("--concurrent", "-c", default=3, help="Number of concurrent requests to test")
@click.option("--history", is_flag=True, help="Show past benchmark results")
def bench(model: tuple[str, ...], list_models: bool, concurrent: int, history: bool) -> None:
    """Benchmark vLLM models on the local GPU.

    \b
    Tests each model for:
      - Single-request throughput (TTFT + decode TPS)
      - Concurrent throughput (aggregate TPS)
      - Tool calling validation
      - GPU memory usage

    \b
    Examples:
      autosre bench                    # benchmark all models
      autosre bench --list             # show available models
      autosre bench -m 0 -m 2         # bench models #0 and #2
      autosre bench -m "Nemotron"     # bench by name substring
      autosre bench --history         # show past results
    """
    from .bench import MODELS, print_result, print_summary_table, run_single_benchmark, save_results

    if list_models:
        click.echo("Available models for benchmarking:")
        click.echo()
        for i, spec in enumerate(MODELS):
            click.echo(f"  {i}) {spec.name}")
            click.echo(f"     {spec.model_id} (~{spec.weight_size_gb:.0f}GB weights)")
        return

    if history:
        import os

        data_dir = (
            Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
            / "autosre"
            / "benchmarks"
        )
        if not data_dir.exists():
            click.echo("No benchmark history.")
            return
        for f in sorted(data_dir.glob("bench-*.json"), reverse=True):
            import json as _json

            data = _json.loads(f.read_text())
            click.echo(f"\n  {data['timestamp']}")
            for r in data["results"]:
                if r.get("error"):
                    click.echo(f"    {r['name']:30s}  FAILED")
                else:
                    click.echo(
                        f"    {r['name']:30s}  {r['single_tps']:5.1f} tok/s  │  {r['concurrent_agg_tps']:5.1f} agg  │  {r['gpu_memory_mb'] // 1024}GB"
                    )
        return

    specs = []
    if model:
        for m in model:
            if m.isdigit():
                idx = int(m)
                if 0 <= idx < len(MODELS):
                    specs.append(MODELS[idx])
                else:
                    click.secho(f"Invalid index: {m} (0-{len(MODELS) - 1})", fg="red")
                    sys.exit(1)
            else:
                matched = [
                    s
                    for s in MODELS
                    if m.lower() in s.name.lower() or m.lower() in s.model_id.lower()
                ]
                if matched:
                    specs.extend(matched)
                else:
                    click.secho(f"No model matching: {m}", fg="red")
                    sys.exit(1)
    else:
        specs = list(MODELS)

    click.secho("Auto-SRE Model Benchmark", bold=True)
    click.echo(f"Models: {len(specs)}  |  Concurrent: {concurrent}x")
    click.echo()

    results = []
    for spec in specs:
        click.secho(f"━━━ {spec.name} ({spec.weight_size_gb:.0f}GB weights) ━━━", bold=True)
        result = run_single_benchmark(spec, concurrent_n=concurrent)
        print_result(result)
        results.append(result)

    click.echo()
    click.secho("Summary", bold=True)
    print_summary_table(results)

    path = save_results(results)
    click.echo(f"\nResults saved to: {path}")


@cli.group()
def models() -> None:
    """Manage models for the current backend."""
    pass


@models.command("list")
def models_list() -> None:
    """List the recipes the k3s vLLM can serve, and the deployed model."""
    b = get_backend(BackendType.VLLM)

    click.echo("Configured recipes:")
    for key, model_id in b.models.items():
        default = " (default)" if key == b.default_model else ""
        click.echo(f"  {key:18} -> {model_id}{default}")

    s = b.status()
    if s.get("server_running"):
        click.echo()
        click.echo(f"Currently deployed: {s.get('model', 'unknown')}")


@models.command("pull")
@click.argument("model", required=False)
def models_pull(model: str | None) -> None:  # noqa: ARG001 - k3s pulls via the chart
    """Models are pulled by the k3s deployment, not the host.

    k3s-only: weights are cached in the pod's HF mount by the deploy path
    (``meeting-scribe gb10 pull-models`` / ``autosre k3s up``). Change the
    served model by editing ``helm/autosre/values.yaml`` and running
    ``autosre k3s up``.
    """
    click.echo(
        "k3s-only: models are managed by the chart. Edit helm/autosre/values.yaml "
        "and run 'autosre k3s up' to change the served model."
    )


# ---------------------------------------------------------------------------
# Model swap + workflow registry (plan §1.2 / §1.3)
#
# ``autosre model`` (singular) hosts the model-swap verbs to match the
# plan-spec UX (``autosre model swap <recipe>``). The existing
# ``autosre models`` (plural) keeps its ``list`` / ``pull`` verbs untouched.
# ``autosre workflow`` is a new group for the workflow registry.
# ---------------------------------------------------------------------------


@cli.group()
def swarm() -> None:
    """Manage agent swarm (Claude Code agent teams)."""
    pass


@swarm.command("launch")
@click.option(
    "--template",
    "-t",
    type=click.Choice(
        [
            "code-review",
            "architecture-analysis",
            "incident-response",
            "content-generation",
            "data-analysis",
        ]
    ),
    help="Task template for the swarm",
)
@click.option("--model", "-m", help="Override model (default from active server)")
@click.option(
    "--provider",
    type=click.Choice(["local", "anthropic"]),
    default="local",
    help="Which provider to route through: local vLLM (default) or online Anthropic API",
)
@click.option(
    "--anthropic-model",
    default=OPUS_1M,
    help=f"Model id for --provider=anthropic (default {OPUS_1M})",
)
def swarm_launch(
    template: str | None,
    model: str | None,
    provider: str,
    anthropic_model: str,
) -> None:
    """Launch an agent swarm with optional task template.

    The team size comes from the template (see ``swarm templates``);
    there is no per-launch agent-count override.

    \b
    Examples:
      autosre swarm launch                                   # Local basic swarm
      autosre swarm launch -t code-review                    # Local, code review template
      autosre swarm launch -t incident-response -m nemotron-super
      autosre swarm launch --provider=anthropic -t code-review
      autosre swarm launch --provider=anthropic --anthropic-model=claude-opus-4-8
    """
    from autosre.swarm.launcher import SwarmLauncher
    from autosre.swarm.templates import TASK_TEMPLATES

    task_template = TASK_TEMPLATES.get(template) if template else None

    if provider == "anthropic":
        # Online mode uses Claude Code's native auth. The launcher still wants a
        # backend instance, but its env/model args are ignored once the provider
        # is anthropic, so the k3s vLLM client serves as the stub.
        b = get_backend(BackendType.VLLM)
        launcher = SwarmLauncher(
            b,
            template=task_template,
            provider="anthropic",
            anthropic_model=anthropic_model,
        )
        try:
            launcher.launch()
        except RuntimeError as e:
            click.secho(f"ERROR: {e}", fg="red")
            sys.exit(1)
        return

    b = get_backend(BackendType.VLLM)
    if not b.is_healthy():
        click.secho("ERROR: vLLM not running. Run 'autosre start' first.", fg="red")
        sys.exit(1)

    launcher = SwarmLauncher(b, template=task_template, provider="local")
    try:
        launcher.launch(model_key=model)
    except RuntimeError as e:
        click.secho(f"ERROR: {e}", fg="red")
        sys.exit(1)


@swarm.command("templates")
def swarm_templates() -> None:
    """List available task templates for agent swarms."""
    from autosre.swarm.templates import TASK_TEMPLATES

    click.echo("Available swarm templates:")
    click.echo()
    for name, tmpl in TASK_TEMPLATES.items():
        click.echo(f"  {name:25} {tmpl.num_agents} agents  {tmpl.description}")
        for i, role in enumerate(tmpl.agent_roles):
            click.echo(f"    Agent {i + 1}: {role}")
        click.echo()


# ── eval command group ─────────────────────────────────────────────


@cli.group("dedicated")
def dedicated_group() -> None:
    """Flip the GB10 between SHARED, DEDICATED-coding, and IMAGEGEN mode.

    DEDICATED scales meeting-scribe to 0 and applies the coding vLLM overlay (gpu_mem
    0.78, fp8 KV, preempt off). IMAGEGEN scales meeting-scribe AND the vLLM pod to 0 to
    free the whole GPU for a SwarmUI/ComfyUI pod (driven by `sddc imagegen`). All three
    are failure-atomic + reversible via a durable latch; the mode is re-asserted on boot
    by autosre-mode-reconcile (a reboot preserves the mode - only an explicit `down`
    restores shared).
    """


@dedicated_group.command("status")
@click.option("--json", "json_out", is_flag=True, help="Emit the latch as JSON (machine-readable).")
def dedicated_status(json_out: bool) -> None:
    """Show the current dedicated-mode latch."""
    from autosre import dedicated as _d

    latch = _d.read_latch()
    if json_out:
        click.echo(
            json.dumps({"mode": latch.mode, "phase": latch.phase, "snapshot": latch.snapshot})
        )
        return
    click.echo(f"mode:  {latch.mode}")
    click.echo(f"phase: {latch.phase}")
    if latch.snapshot:
        click.echo(f"snapshot: {latch.snapshot}")


@dedicated_group.command("up")
@click.option("--yes", is_flag=True, help="Skip the confirmation prompt.")
@click.option("--dry-run", is_flag=True, help="Print the plan without mutating the cluster.")
def dedicated_up(yes: bool, dry_run: bool) -> None:
    """Enter dedicated coding mode (scales meeting-scribe to 0, bounces vLLM onto the coding profile)."""

    from autosre import dedicated as _d

    if not dry_run and not yes:
        click.confirm(
            "DEDICATED up: scale meeting-scribe to 0 and bounce the vLLM pod onto the coding "
            "profile (~7min reload). Proceed?",
            abort=True,
        )
    res = _d.up(_d.LiveRunner(), dry_run=dry_run)
    click.echo(json.dumps(res, indent=2))
    if not res.get("ok"):
        raise click.exceptions.Exit(1)


@dedicated_group.command("down")
@click.option("--yes", is_flag=True, help="Skip the confirmation prompt.")
@click.option("--dry-run", is_flag=True, help="Print the plan without mutating the cluster.")
def dedicated_down(yes: bool, dry_run: bool) -> None:
    """Restore shared mode (stops autoswe.service, restores base vLLM + scales meeting-scribe back)."""

    from autosre import dedicated as _d

    if not dry_run and not yes:
        click.confirm(
            "DEDICATED down: stop autoswe.service, restore the shared vLLM profile, and scale "
            "meeting-scribe back up. Proceed?",
            abort=True,
        )
    res = _d.down(_d.LiveRunner(), dry_run=dry_run)
    click.echo(json.dumps(res, indent=2))
    if not res.get("ok"):
        raise click.exceptions.Exit(1)


@dedicated_group.command("aidp-up")
@click.option("--yes", is_flag=True, help="Skip the confirmation prompt.")
@click.option("--dry-run", is_flag=True, help="Print the plan without mutating the cluster.")
def dedicated_aidp_up(yes: bool, dry_run: bool) -> None:
    """Enter aidp mode (scales meeting-scribe to 0, shrinks the vLLM onto the aidp profile).

    Only the vLLM reprofile + latch happen here; scaling the aidp data stack
    up is owned by `sddc k3s mode aidp`. Restore with `dedicated down`.
    """

    from autosre import dedicated as _d
    from autosre import dedicated_aidp as _da

    if not dry_run and not yes:
        click.confirm(
            "AIDP up: scale meeting-scribe to 0 and bounce the vLLM pod onto the aidp "
            "profile (util 0.40, 64k context, ~7min reload). Proceed?",
            abort=True,
        )
    res = _da.up_aidp(_d.LiveRunner(), dry_run=dry_run)
    click.echo(json.dumps(res, indent=2))
    if not res.get("ok"):
        raise click.exceptions.Exit(1)


@dedicated_group.command("imagegen-up")
@click.option("--yes", is_flag=True, help="Skip the confirmation prompt.")
@click.option("--dry-run", is_flag=True, help="Print the plan without mutating the cluster.")
def dedicated_imagegen_up(yes: bool, dry_run: bool) -> None:
    """Vacate the GPU for image generation (scales meeting-scribe AND the vLLM pod to 0).

    Requires the shared baseline; run `dedicated down` first if in coding mode. This
    only frees the GPU; bringing up the SwarmUI pod is owned by `sddc imagegen up`.
    """

    from autosre import dedicated as _d

    if not dry_run and not yes:
        click.confirm(
            "IMAGEGEN up: scale meeting-scribe to 0 AND scale the vLLM pod to 0 (frees "
            "the whole GPU; no coding/scribe inference until `dedicated down`). Proceed?",
            abort=True,
        )
    res = _d.up_imagegen(_d.LiveRunner(), dry_run=dry_run)
    click.echo(json.dumps(res, indent=2))
    if not res.get("ok"):
        raise click.exceptions.Exit(1)


@dedicated_group.command("reconcile")
def dedicated_reconcile() -> None:
    """Apply the durable latch's desired mode (used by autosre-mode-reconcile.service on boot)."""

    from autosre import dedicated as _d

    res = _d.reconcile(_d.LiveRunner())
    click.echo(json.dumps(res))


# Command groups that live in autosre/commands/ are registered here to keep this
# module under the file-size ceiling. They carry no test-patched module-globals.
from .commands.perf import perf  # noqa: E402

cli.add_command(perf)


from .commands.cluster import cluster  # noqa: E402
from .commands.configure import configure  # noqa: E402
from .commands.demo import demo  # noqa: E402
from .commands.dropbox import dropbox  # noqa: E402
from .commands.images import images  # noqa: E402
from .commands.k3s import k3s  # noqa: E402
from .commands.keys import keys  # noqa: E402
from .commands.mcp import mcp  # noqa: E402
from .commands.provision import provision  # noqa: E402
from .commands.ssh_cmds import ssh_group  # noqa: E402
from .commands.swarm_demo import swarm_demo  # noqa: E402
from .commands.workflow import workflow  # noqa: E402

cli.add_command(cluster)
cli.add_command(configure)
cli.add_command(demo)
cli.add_command(dropbox)
cli.add_command(images)
cli.add_command(k3s)
cli.add_command(keys)
cli.add_command(mcp)
cli.add_command(provision)
cli.add_command(ssh_group)
cli.add_command(swarm_demo)
cli.add_command(workflow)


from .commands.claude import claude  # noqa: E402

# _build_codex_config_toml is re-exported for tests that exercise it via autosre.cli.
from .commands.codex_cmd import _build_codex_config_toml, codex  # noqa: E402,F401
from .commands.eval_cmds import eval_group  # noqa: E402
from .commands.metrics import metrics  # noqa: E402
from .commands.start import start  # noqa: E402

cli.add_command(claude)
cli.add_command(codex)
cli.add_command(eval_group)
cli.add_command(metrics)
cli.add_command(start)

if __name__ == "__main__":
    cli()
