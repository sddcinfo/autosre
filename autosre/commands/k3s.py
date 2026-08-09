"""``autosre k3s`` commands (deploy / teardown / status)."""

from __future__ import annotations

import shutil
import sys

import click


@click.group()
def k3s() -> None:
    """Manage autosre in k3s (vLLM + proxy + browser as k8s pods)."""
    pass


@k3s.command("up")
def k3s_up() -> None:
    """Deploy the autosre stack into k3s.

    Delegates to the public ``meeting-scribe k3s deploy --stack autosre`` - the
    meeting-scribe CLI owns the cluster lifecycle (helm + chart paths + operator
    UID + preempt patch) so a blank box needs no private monorepo. Falls back to
    the private ``sddc k3s deploy`` only if the public console isn't installed.
    """
    import subprocess as _sp

    driver = shutil.which("meeting-scribe")
    if driver:
        argv = [driver, "k3s", "deploy", "--stack", "autosre"]
    else:
        sddc = shutil.which("sddc")
        if not sddc:
            click.secho(
                "neither meeting-scribe nor sddc found in PATH; install the meeting-scribe CLI first",
                fg="red",
            )
            sys.exit(1)
        argv = [sddc, "k3s", "deploy", "--stack", "autosre"]

    result = _sp.run(argv, check=False)
    sys.exit(result.returncode)


@k3s.command("down")
def k3s_down() -> None:
    """Remove the autosre k3s namespace (helm uninstall)."""
    from autosre import k3s_cmd

    r = k3s_cmd.kubectl("delete", "namespace", "autosre", "--ignore-not-found", timeout=120)
    click.echo((r.stdout or r.stderr).rstrip())
    sys.exit(r.returncode)


@k3s.command("status")
def k3s_status() -> None:
    """Show autosre pod and service status in k3s."""
    from autosre import k3s_cmd

    click.secho("Pods:", bold=True)
    pods = k3s_cmd.kubectl("get", "pods", "-n", "autosre")
    click.echo((pods.stdout or pods.stderr).rstrip())
    click.echo()
    click.secho("Services:", bold=True)
    svcs = k3s_cmd.kubectl("get", "svc", "-n", "autosre")
    click.echo((svcs.stdout or svcs.stderr).rstrip())
