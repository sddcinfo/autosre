"""``autosre keys`` commands."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

import click

if TYPE_CHECKING:
    from pathlib import Path


@click.group()
def keys() -> None:
    """Manage SSH key pairs for operational remote access."""
    pass


@keys.command("generate")
@click.option("--name", "-n", default=None, help="Key name (default: autosre_ed25519)")
@click.option(
    "--type",
    "key_type",
    type=click.Choice(["ed25519", "rsa", "ecdsa"]),
    default="ed25519",
    help="Key algorithm",
)
@click.option("--comment", "-c", default=None, help="Comment embedded in the public key")
@click.option("--force", "-f", is_flag=True, help="Overwrite an existing key with this name")
def keys_generate(name: str | None, key_type: str, comment: str | None, force: bool) -> None:
    """Generate a passphrase-less SSH key pair for autosre operations."""
    from autosre.infra.keys import DEFAULT_KEY_NAME, SSHKeyManager

    mgr = SSHKeyManager()
    resolved_name = name or DEFAULT_KEY_NAME

    existed = mgr.path_for(resolved_name).exists and not force
    try:
        pair = mgr.generate(resolved_name, key_type=key_type, comment=comment, force=force)
    except (RuntimeError, ValueError) as e:
        click.secho(f"ERROR: {e}", fg="red")
        sys.exit(1)

    if existed:
        click.secho(f"Key already exists: {pair.private_key}", fg="yellow")
    else:
        click.secho(f"Generated key: {pair.private_key}", fg="green")
    click.echo(f"Public key:  {pair.public_key}")
    click.echo()
    click.echo(pair.read_public_key())


@keys.command("list")
def keys_list() -> None:
    """List SSH key pairs in ~/.ssh."""
    from autosre.infra.keys import SSHKeyManager

    mgr = SSHKeyManager()
    pairs = mgr.list_keys()
    if not pairs:
        click.echo(f"No SSH key pairs found in {mgr.key_dir}")
        return
    for pair in pairs:
        click.echo(f"  {pair.name:<24} {pair.private_key}")


@keys.command("show")
@click.argument("name", required=False)
def keys_show(name: str | None) -> None:
    """Print the public key for NAME (default: autosre_ed25519)."""
    from autosre.infra.keys import DEFAULT_KEY_NAME, SSHKeyManager

    mgr = SSHKeyManager()
    pair = mgr.path_for(name or DEFAULT_KEY_NAME)
    if not pair.exists:
        click.secho(f"Key not found: {pair.private_key}", fg="red")
        click.echo("Run: autosre keys generate")
        sys.exit(1)
    click.echo(pair.read_public_key())


@keys.command("copy-command")
@click.argument("target")
@click.option("--name", "-n", default=None, help="Key name (default: autosre_ed25519)")
def keys_copy_command(target: str, name: str | None) -> None:
    """Print the ssh-copy-id command to install a key on TARGET (user@host).

    Autosre does not run ssh-copy-id itself - installing a key requires
    the remote password, which you should enter interactively.
    """
    from autosre.infra.keys import DEFAULT_KEY_NAME, SSHKeyManager

    mgr = SSHKeyManager()
    pair = mgr.path_for(name or DEFAULT_KEY_NAME)
    if not pair.exists:
        click.secho(f"Key not found: {pair.private_key}", fg="red")
        click.echo("Run: autosre keys generate")
        sys.exit(1)
    try:
        cmd = mgr.copy_id_command(target, pair)
    except ValueError as e:
        click.secho(f"ERROR: {e}", fg="red")
        sys.exit(1)
    click.echo(" ".join(cmd))


@keys.command("agent-setup")
@click.option("--name", "-n", default=None, help="Key name (default: autosre_ed25519)")
@click.option("--socket", default=None, help="Override ssh-agent socket path")
def keys_agent_setup(name: str | None, socket: str | None) -> None:
    """Load the key into ssh-agent and configure ~/.ssh/config to use it.

    After running this once, ``ssh user@host`` will use the loaded key
    without ``-i`` or per-host config entries.
    """
    from pathlib import Path

    from autosre.infra.keys import (
        DEFAULT_KEY_NAME,
        SSHKeyManager,
        add_to_agent,
        agent_keys,
        detect_agent_socket,
        ensure_config_uses_agent,
    )

    mgr = SSHKeyManager()
    pair = mgr.path_for(name or DEFAULT_KEY_NAME)
    if not pair.exists:
        click.secho(f"Key not found: {pair.private_key}", fg="red")
        click.echo("Run: autosre keys generate")
        sys.exit(1)

    sock_path: Path | None
    if socket:
        sock_path = Path(socket)
        if not sock_path.exists():
            click.secho(f"ERROR: socket does not exist: {sock_path}", fg="red")
            sys.exit(1)
    else:
        sock_path = detect_agent_socket()
        if sock_path is None:
            click.secho(
                "ERROR: no ssh-agent socket found "
                "(checked $XDG_RUNTIME_DIR/gcr/ssh and $SSH_AUTH_SOCK)",
                fg="red",
            )
            sys.exit(1)

    click.echo(f"Using ssh-agent socket: {sock_path}")

    try:
        modified = ensure_config_uses_agent(sock_path)
    except OSError as e:
        click.secho(f"ERROR: failed to update ssh config: {e}", fg="red")
        sys.exit(1)
    if modified:
        click.secho("Updated ~/.ssh/config managed block", fg="green")
    else:
        click.secho("~/.ssh/config managed block already up-to-date", fg="yellow")

    try:
        added = add_to_agent(pair, sock_path)
    except RuntimeError as e:
        click.secho(f"ERROR: {e}", fg="red")
        sys.exit(1)
    if added:
        click.secho(f"Added {pair.private_key} to ssh-agent", fg="green")
    else:
        click.secho(f"{pair.private_key} already loaded in ssh-agent", fg="yellow")

    try:
        loaded = agent_keys(sock_path)
    except RuntimeError as e:
        click.secho(f"ERROR: {e}", fg="red")
        sys.exit(1)

    click.echo()
    click.echo("Loaded keys:")
    if not loaded:
        click.echo("  (none)")
    else:
        for line in loaded:
            click.echo(f"  {line}")

    click.echo()
    click.secho("Try: ssh <user>@<host>", fg="green")


@keys.command("agent-status")
def keys_agent_status() -> None:
    """Show ssh-agent socket and loaded keys."""
    from autosre.infra.keys import agent_keys, detect_agent_socket

    sock = detect_agent_socket()
    if sock is None:
        click.secho(
            "No ssh-agent socket found (checked $XDG_RUNTIME_DIR/gcr/ssh and $SSH_AUTH_SOCK)",
            fg="red",
        )
        sys.exit(1)

    click.echo(f"Socket: {sock}")
    try:
        loaded = agent_keys(sock)
    except RuntimeError as e:
        click.secho(f"ERROR: {e}", fg="red")
        sys.exit(1)

    click.echo("Loaded keys:")
    if not loaded:
        click.echo("  (none)")
    else:
        for line in loaded:
            click.echo(f"  {line}")
