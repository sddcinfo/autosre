"""``autosre swarm-demo`` commands."""

from __future__ import annotations

import sys

import click
import httpx


@click.group("swarm-demo")
def swarm_demo() -> None:
    """Agent swarm demo targeting meeting-scribe.

    Creates sandbox copies of meeting-scribe, launches Claude Code
    with agent teams on the local LLM. Each run is timestamped.
    """
    pass


@swarm_demo.command("check")
def demo_check() -> None:
    """Check prerequisites and auto-start servers."""
    from autosre.demo import _active_config, run_check

    cfg = _active_config()
    run_check(cfg)


@swarm_demo.command("run")
@click.argument("scenario", type=int, required=False)
def swarm_run(scenario: int | None) -> None:
    """Run a demo scenario (1-6). Shows menu if no scenario given."""
    from autosre.demo import SCENARIOS, _active_config, _ensure_server, launch_scenario, run_check

    cfg = _active_config()

    if scenario is None:
        click.secho("Demo Scenarios", bold=True)
        click.echo()
        for sid, s in SCENARIOS.items():
            click.echo(f"  {sid}) {s['name']}")
            click.echo(f"     {s['desc']}")
            click.echo()
        scenario = click.prompt("Select scenario", type=int)

    if scenario not in SCENARIOS:
        click.secho(f"Invalid scenario: {scenario} (1-{len(SCENARIOS)})", fg="red")
        sys.exit(1)

    if not run_check(cfg):
        sys.exit(1)

    _ensure_server(cfg)
    launch_scenario(cfg, scenario)


@swarm_demo.command("smoke")
def demo_smoke() -> None:
    """Quick smoke test - verify completion, tool calling, streaming."""
    from autosre.demo import _active_config, _ensure_server, _get_model_id, _proxy_url, _vllm_url

    cfg = _active_config()
    _ensure_server(cfg)

    vllm = _vllm_url(cfg)
    proxy = _proxy_url(cfg)
    model_id = _get_model_id(vllm)

    click.secho("Smoke Test", bold=True)
    click.echo()

    failed = False

    # Basic completion
    click.echo("  Basic completion: ", nl=False)
    try:
        resp = httpx.post(
            f"{proxy}/v1/messages",
            json={
                "model": model_id,
                "max_tokens": 50,
                "messages": [{"role": "user", "content": "Say OK"}],
            },
            timeout=30,
        )
        assert resp.json()["type"] == "message"
        click.secho("OK", fg="green")
    except Exception as e:
        click.secho(f"FAIL ({e})", fg="red")
        failed = True

    # Tool calling
    click.echo("  Tool calling: ", nl=False)
    try:
        resp = httpx.post(
            f"{proxy}/v1/messages",
            json={
                "model": model_id,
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
        assert any(b["type"] == "tool_use" for b in resp.json()["content"])
        click.secho("OK", fg="green")
    except Exception as e:
        click.secho(f"FAIL ({e})", fg="red")
        failed = True

    # Streaming
    click.echo("  Streaming: ", nl=False)
    try:
        with (
            httpx.Client(timeout=15) as client,
            client.stream(
                "POST",
                f"{proxy}/v1/messages",
                json={
                    "model": model_id,
                    "max_tokens": 20,
                    "stream": True,
                    "messages": [{"role": "user", "content": "Hi"}],
                },
            ) as resp,
        ):
            first_line = next(resp.iter_lines())
            assert "message_start" in first_line
        click.secho("OK", fg="green")
    except Exception as e:
        click.secho(f"FAIL ({e})", fg="red")
        failed = True

    click.echo()
    if failed:
        # A smoke test must signal failure via exit code so scripts/CI
        # can gate on it, not just via the red FAIL lines above.
        click.secho("Smoke test FAILED.", fg="red", bold=True)
        sys.exit(1)
    click.secho("Done!", fg="green", bold=True)


@swarm_demo.command("runs")
def demo_runs() -> None:
    """List past demo runs."""
    from autosre.demo import list_runs

    click.secho("Demo Run History", bold=True)
    click.echo()
    list_runs()


@swarm_demo.command("clean")
def demo_clean() -> None:
    """Remove all demo run sandboxes."""
    from autosre.demo import _runs_dir

    runs = _runs_dir()
    if runs.exists():
        import shutil as _shutil

        _shutil.rmtree(runs)
        click.secho("All runs cleaned.", fg="green")
    else:
        click.echo("No runs to clean.")
