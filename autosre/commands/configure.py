"""``autosre configure`` commands."""

from __future__ import annotations

import sys

import click


@click.group()
def configure() -> None:
    """Configure backend connections."""
    pass


@configure.command("vllm")
@click.option(
    "--node",
    "-n",
    "node_ips",
    multiple=True,
    required=True,
    help="GB10 node IP (first = head, rest = workers). Repeat for multiple nodes.",
)
@click.option("--ssh-user", default="root", help="SSH username for all nodes")
@click.option("--ssh-key", default=None, help="Path to SSH private key")
@click.option("--docker-image", default=None, help="Override Docker image")
@click.option("--hf-cache", default="/data/huggingface", help="HuggingFace cache dir on nodes")
def configure_vllm(
    node_ips: tuple[str, ...],
    ssh_user: str,
    ssh_key: str | None,
    docker_image: str | None,
    hf_cache: str,
) -> None:
    """Configure vLLM backend with GB10 node addresses.

    \b
    First --node is the head, additional --node values are workers.

    \b
    Examples:
      autosre configure vllm --node 192.168.1.101                    # Single node
      autosre configure vllm --node 192.168.1.101 --node 192.168.1.102  # 2-node cluster
    """
    from autosre.backends.vllm_config import VllmConfig
    from autosre.infra.ssh import SSHRunner
    from autosre.infra.types import GB10Node, NodeRole

    nodes = []
    for i, ip in enumerate(node_ips):
        role = NodeRole.HEAD if i == 0 else NodeRole.WORKER
        node = GB10Node(
            hostname=f"gb10-{i + 1}",
            ip=ip,
            ssh_user=ssh_user,
            ssh_key=ssh_key,
            role=role,
        )
        nodes.append(node)

    # Validate SSH connectivity
    click.echo("Validating SSH connectivity...")
    for node in nodes:
        runner = SSHRunner(node)
        role_label = "head" if node.role is NodeRole.HEAD else "worker"
        if runner.is_reachable():
            click.secho(f"  {node.ip} ({role_label}): OK", fg="green")
        else:
            click.secho(f"  {node.ip} ({role_label}): UNREACHABLE", fg="red")
            click.echo("Fix SSH connectivity before proceeding.")
            sys.exit(1)

    config = VllmConfig(nodes=nodes, hf_cache_dir=hf_cache)
    if docker_image:
        config.docker_image = docker_image

    # Save
    config.save()
    click.echo()
    click.secho(f"vLLM config saved to {config.default_path()}", fg="green")
    click.echo(f"  Head:    {config.head_node.ip}")
    for w in config.worker_nodes:
        click.echo(f"  Worker:  {w.ip}")
    click.echo(f"  Image:   {config.docker_image}")
    click.echo(f"  HF cache: {config.hf_cache_dir}")
    click.echo()
    click.echo("Start serving with: autosre start -b vllm")
