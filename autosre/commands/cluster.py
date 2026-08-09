"""``autosre cluster`` commands."""

from __future__ import annotations

import sys

import click


@click.group()
def cluster() -> None:
    """Manage k3s cluster on GB10 nodes (optional overlay)."""
    pass


@cluster.command("bootstrap")
def cluster_bootstrap() -> None:
    """Bootstrap k3s cluster with GPU and Network operators."""
    from autosre.backends.vllm_config import VllmConfig
    from autosre.cluster.manager import ClusterManager

    try:
        config = VllmConfig.load()
    except FileNotFoundError as e:
        click.secho(f"ERROR: {e}", fg="red")
        sys.exit(1)

    mgr = ClusterManager(config)
    if not mgr.bootstrap():
        sys.exit(1)


@cluster.command("teardown")
@click.confirmation_option(prompt="Tear down the k3s cluster?")
def cluster_teardown() -> None:
    """Tear down the k3s cluster from all nodes."""
    from autosre.backends.vllm_config import VllmConfig
    from autosre.cluster.manager import ClusterManager

    try:
        config = VllmConfig.load()
    except FileNotFoundError as e:
        click.secho(f"ERROR: {e}", fg="red")
        sys.exit(1)

    mgr = ClusterManager(config)
    mgr.teardown()


@cluster.command("status")
def cluster_status_cmd() -> None:
    """Show k3s cluster status."""
    from autosre.backends.vllm_config import VllmConfig
    from autosre.cluster.manager import ClusterManager

    try:
        config = VllmConfig.load()
    except FileNotFoundError as e:
        click.secho(f"ERROR: {e}", fg="red")
        sys.exit(1)

    mgr = ClusterManager(config)
    s = mgr.status()

    status_str = (
        click.style("READY", fg="green") if s.cluster_ready else click.style("NOT READY", fg="red")
    )
    click.echo(f"Cluster:         {status_str}")
    click.echo(f"k3s server:      {'running' if s.k3s_server_running else 'stopped'}")
    click.echo(f"GPU Operator:    {'ready' if s.gpu_operator_ready else 'not deployed'}")
    click.echo(f"Network Operator: {'ready' if s.network_operator_ready else 'not deployed'}")

    if s.nodes:
        click.echo(f"\nNodes ({len(s.nodes)}):")
        for n in s.nodes:
            ready = (
                click.style("Ready", fg="green") if n.ready else click.style("NotReady", fg="red")
            )
            click.echo(f"  {n.hostname:15} {n.ip:15} {ready} {','.join(n.roles)}")

    if s.error:
        click.secho(f"\nError: {s.error}", fg="red")


@cluster.command("validate")
def cluster_validate() -> None:
    """Run GPU, NCCL, and RDMA validation tests."""
    from autosre.backends.vllm_config import VllmConfig
    from autosre.cluster.manager import ClusterManager

    try:
        config = VllmConfig.load()
    except FileNotFoundError as e:
        click.secho(f"ERROR: {e}", fg="red")
        sys.exit(1)

    mgr = ClusterManager(config)

    click.secho("GPU Validation:", bold=True)
    gpus = mgr.validate_gpus()
    for node_name, count in gpus.items():
        click.echo(f"  {node_name}: {count} GPU(s)")

    click.echo()
    click.secho("NCCL Validation:", bold=True)
    mgr.validate_nccl()

    click.echo()
    click.secho("RDMA Validation:", bold=True)
    mgr.validate_rdma()
