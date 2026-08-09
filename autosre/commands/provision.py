"""``autosre provision`` commands."""

from __future__ import annotations

import sys

import click


@click.group()
def provision() -> None:
    """Provision and manage GB10 node lifecycle."""
    pass


@provision.command("setup")
@click.argument("node_ip")
@click.option("--ssh-user", default="root", help="SSH username")
@click.option("--hf-token", envvar="HF_TOKEN", help="HuggingFace API token for gated models")
def provision_setup(node_ip: str, ssh_user: str, hf_token: str | None) -> None:
    """Provision a GB10 node from vanilla DGX OS to production-ready.

    Idempotent - safe to re-run on an already provisioned node.
    """
    from autosre.infra.types import GB10Node
    from autosre.provision.provisioner import Provisioner

    node = GB10Node(hostname="gb10", ip=node_ip, ssh_user=ssh_user)
    p = Provisioner(node, hf_token=hf_token)
    if not p.provision():
        sys.exit(1)


@provision.command("validate")
@click.argument("node_ip")
@click.option("--ssh-user", default="root", help="SSH username")
def provision_validate(node_ip: str, ssh_user: str) -> None:
    """Validate a GB10 node is properly provisioned."""
    from autosre.infra.types import GB10Node
    from autosre.provision.provisioner import Provisioner

    node = GB10Node(hostname="gb10", ip=node_ip, ssh_user=ssh_user)
    p = Provisioner(node)

    ok, issues = p.validate()
    if ok:
        click.secho("All checks passed!", fg="green")
    else:
        click.secho("Validation FAILED:", fg="red")
        for issue in issues:
            click.echo(f"  - {issue}")
        sys.exit(1)


@provision.command("backup")
@click.argument("node_ip")
@click.option("--ssh-user", default="root", help="SSH username")
def provision_backup(node_ip: str, ssh_user: str) -> None:
    """Backup critical state on a GB10 node before wipe."""
    from autosre.infra.types import GB10Node
    from autosre.provision.provisioner import Provisioner

    node = GB10Node(hostname="gb10", ip=node_ip, ssh_user=ssh_user)
    p = Provisioner(node)
    p.pre_wipe_backup()
    p.save_docker_images()
    click.secho("Backup complete.", fg="green")


@provision.command("restore")
@click.argument("node_ip")
@click.option("--ssh-user", default="root", help="SSH username")
def provision_restore(node_ip: str, ssh_user: str) -> None:
    """Restore state and re-provision a GB10 node after wipe."""
    from autosre.infra.types import GB10Node
    from autosre.provision.provisioner import Provisioner

    node = GB10Node(hostname="gb10", ip=node_ip, ssh_user=ssh_user)
    p = Provisioner(node)
    if not p.post_wipe_restore():
        click.secho("Restore failed.", fg="red")
        sys.exit(1)
    p.load_docker_images()
    click.secho("Restore and re-provision complete.", fg="green")


@provision.command("sync-models")
@click.argument("source_ip")
@click.argument("dest_ip")
@click.option("--ssh-user", default="root", help="SSH username")
def provision_sync_models(source_ip: str, dest_ip: str, ssh_user: str) -> None:
    """Copy HuggingFace models between GB10 nodes."""
    from autosre.infra.types import GB10Node
    from autosre.provision.lifecycle import NodeLifecycle

    source = GB10Node(hostname="source", ip=source_ip, ssh_user=ssh_user)
    dest = GB10Node(hostname="dest", ip=dest_ip, ssh_user=ssh_user)
    lifecycle = NodeLifecycle([source, dest])
    lifecycle.sync_models(source, dest)


@provision.command("sync-images")
@click.argument("source_ip")
@click.argument("dest_ip")
@click.option("--ssh-user", default="root", help="SSH username")
def provision_sync_images(source_ip: str, dest_ip: str, ssh_user: str) -> None:
    """Copy saved Docker images between GB10 nodes."""
    from autosre.infra.types import GB10Node
    from autosre.provision.lifecycle import NodeLifecycle

    source = GB10Node(hostname="source", ip=source_ip, ssh_user=ssh_user)
    dest = GB10Node(hostname="dest", ip=dest_ip, ssh_user=ssh_user)
    lifecycle = NodeLifecycle([source, dest])
    lifecycle.sync_docker_images(source, dest)


@provision.command("rolling-rebuild")
def provision_rolling_rebuild() -> None:
    """Guided rolling rebuild of all configured GB10 nodes.

    Rebuilds one node at a time. Cluster models degrade to a solo
    model during each rebuild window.
    """
    from autosre.backends.vllm_config import VllmConfig
    from autosre.provision.lifecycle import NodeLifecycle

    try:
        config = VllmConfig.load()
    except FileNotFoundError as e:
        click.secho(f"ERROR: {e}", fg="red")
        sys.exit(1)

    lifecycle = NodeLifecycle(config.nodes)
    if not lifecycle.rolling_rebuild():
        sys.exit(1)


@provision.command("wipe-all")
def provision_wipe_all() -> None:
    """Full wipe and rebuild of all GB10 nodes (destructive)."""
    from autosre.backends.vllm_config import VllmConfig
    from autosre.provision.lifecycle import NodeLifecycle

    try:
        config = VllmConfig.load()
    except FileNotFoundError as e:
        click.secho(f"ERROR: {e}", fg="red")
        sys.exit(1)

    lifecycle = NodeLifecycle(config.nodes)
    if not lifecycle.full_wipe_both():
        sys.exit(1)
