"""``autosre ssh`` commands."""

from __future__ import annotations

import click


@click.group("ssh")
def ssh_group() -> None:
    """Blessed remote-execution wrappers for GB10 / workstation nodes.

    Use these instead of bare ``ssh`` in scripts and Claude Code sessions.
    They route through :class:`autosre.infra.ssh.SSHRunner`, log to the
    XDG state dir, and are exempt from the bare-SSH guard rule.
    """


@ssh_group.command("exec", context_settings={"ignore_unknown_options": True})
@click.argument("target")
@click.argument("remote_cmd", nargs=-1, required=True)
@click.option("--user", default=None, help="SSH user (defaults to TARGET's user@ or current).")
@click.option("--key", default=None, help="Path to an SSH private key.")
@click.option("--timeout", type=int, default=60, show_default=True)
def ssh_exec(
    target: str,
    remote_cmd: tuple[str, ...],
    user: str | None,
    key: str | None,
    timeout: int,
) -> None:
    """Run REMOTE_CMD on TARGET via the autosre SSH wrapper.

    Examples:

        autosre ssh exec <user>@<host> -- docker info
        autosre ssh exec <host> --user <user> -- nvidia-smi
    """
    import sys as _sys

    from autosre.infra.ssh import SSHRunner
    from autosre.infra.types import GB10Node

    if "@" in target:
        ssh_user, host = target.split("@", 1)
    else:
        host = target
        ssh_user = user or ""

    node = GB10Node(
        hostname=host,
        ip=host,
        ssh_user=ssh_user or user or "root",
        ssh_key=key,
    )
    runner = SSHRunner(node)
    result = runner.run(list(remote_cmd), timeout=timeout, check=False)
    if result.stdout:
        _sys.stdout.write(result.stdout)
    if result.stderr:
        _sys.stderr.write(result.stderr)
    raise SystemExit(result.returncode)


# ---------------------------------------------------------------------------
# Dropbox command group
# ---------------------------------------------------------------------------
