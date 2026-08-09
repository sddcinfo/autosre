"""``autosre start`` command (k3s-native).

Brings the autosre vLLM up in k3s: scale the ``autosre-vllm-local`` deployment
to 1, wait for the rollout, and warm it with one real inference request. The
proxy / codex-proxy / browser pods are part of the same helm release and stay
up across start/stop; ``start`` is the GPU-bearing verb. Full deploy/teardown
is ``autosre k3s up`` / ``autosre k3s down``.
"""

from __future__ import annotations

import sys

import click


@click.command()
def start() -> None:
    """Scale the autosre vLLM up, wait for Ready, and warm it.

    Refuses while the GPU is vacated for imagegen mode (run
    ``autosre dedicated down`` to restore the coding stack first). If the stack
    is not deployed yet, points at ``autosre k3s up``.
    """
    from autosre import k3s_lifecycle as k3l

    block = k3l.imagegen_block_reason()
    if block:
        click.secho(f"  refused: {block}", fg="yellow")
        sys.exit(1)

    runner = k3l.live_runner()
    if k3l.namespace_missing(runner):
        click.secho("  autosre stack not deployed. Run 'autosre k3s up' first.", fg="red")
        sys.exit(1)

    click.echo("Starting autosre vLLM (k3s)...")
    rc, out = k3l.scale_vllm(runner, 1)
    if rc != 0:
        click.secho(f"  scale failed: {out[:200]}", fg="red")
        sys.exit(1)

    click.echo("  waiting for rollout...")
    if not k3l.wait_rollout(runner):
        click.secho("  vLLM rollout did not become Ready", fg="red")
        sys.exit(1)
    click.secho("  vLLM: ready", fg="green")

    click.echo("  warming up...")
    if k3l.warmup_vllm():
        click.secho("  warmup: ok", fg="green")
    else:
        click.secho("  warmup: skipped (vLLM not answering inference yet)", fg="yellow")

    click.secho("autosre vLLM is up.", fg="green", bold=True)
