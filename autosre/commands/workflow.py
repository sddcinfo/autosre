"""``autosre workflow`` commands."""

from __future__ import annotations

import json
import sys

import click


@click.group()
def workflow() -> None:
    """Manage workflow registry entries for the model-swap machinery.

    Workflows declare which recipe they currently depend on so that
    :command:`autosre model swap` can preempt or refuse appropriately.
    """


@workflow.command("register")
@click.option("--workflow", "workflow_name", required=True)
@click.option("--owner-pid", type=int, required=True)
@click.option("--required-recipe", required=True)
@click.option(
    "--preemptible/--non-preemptible",
    "preemptible",
    required=True,
    help=(
        "Preemptible workflows (e.g. ppt-craft) yield to non-preemptible "
        "ones (e.g. meeting-scribe) when a swap is requested."
    ),
)
@click.option("--scope", default="")
@click.option("--ttl", "ttl_seconds", type=int, default=1800)
@click.option(
    "--preempt-signal-path",
    default=None,
    help="Where to write the file that signals 'please yield' (preemptible only).",
)
def workflow_register_cmd(
    workflow_name: str,
    owner_pid: int,
    required_recipe: str,
    preemptible: bool,
    scope: str,
    ttl_seconds: int,
    preempt_signal_path: str | None,
) -> None:
    """Register a workflow. Prints a JSON record of the registered entry."""
    from autosre.workflows import EInval, RegisterRequest, WorkflowError, register

    try:
        w = register(
            RegisterRequest(
                workflow=workflow_name,
                owner_pid=owner_pid,
                required_recipe=required_recipe,
                preemptible=preemptible,
                scope=scope,
                ttl_seconds=ttl_seconds,
                preempt_signal_path=preempt_signal_path,
            )
        )
    except EInval as e:
        click.secho(f"  {e}", fg="red", err=True)
        sys.exit(64)
    except WorkflowError as e:
        click.secho(f"  {e}", fg="yellow", err=True)
        sys.exit(e.exit_code)
    click.echo(json.dumps(w.to_dict()))


@workflow.command("renew")
@click.option("--workflow", "workflow_name", required=True)
@click.option("--owner-pid", type=int, required=True)
@click.option("--ttl", "ttl_seconds", type=int, default=None)
def workflow_renew_cmd(workflow_name: str, owner_pid: int, ttl_seconds: int | None) -> None:
    """Renew a workflow registration."""
    from autosre.workflows import WorkflowError, renew

    try:
        w = renew(workflow_name, owner_pid, ttl_seconds=ttl_seconds)
    except WorkflowError as e:
        click.secho(f"  {e}", fg="yellow", err=True)
        sys.exit(e.exit_code)
    click.echo(json.dumps(w.to_dict()))


@workflow.command("release")
@click.option("--workflow", "workflow_name", required=True)
@click.option("--owner-pid", type=int, required=True)
def workflow_release_cmd(workflow_name: str, owner_pid: int) -> None:
    """Release (remove) a workflow registration."""
    from autosre.workflows import WorkflowError, release

    try:
        removed = release(workflow_name, owner_pid)
    except WorkflowError as e:
        click.secho(f"  {e}", fg="yellow", err=True)
        sys.exit(e.exit_code)
    click.echo("released" if removed else "no-op")


@workflow.command("list")
def workflow_list_cmd() -> None:
    """List active workflow registrations after orphan / dead reconciliation."""
    from autosre.workflows import list_workflows

    workflows_list = list_workflows()
    if not workflows_list:
        click.echo("(no active workflows)")
        return
    for w in workflows_list:
        click.echo(json.dumps(w.to_dict()))


@workflow.command("request-preempt")
@click.option("--workflow", "workflow_name", required=True)
@click.option("--owner-pid", type=int, required=True)
@click.option("--requested-by", required=True)
def workflow_request_preempt_cmd(workflow_name: str, owner_pid: int, requested_by: str) -> None:
    """Ask a preemptible workflow to yield (writes its preempt-signal file)."""
    from autosre.workflows import WorkflowError, request_preempt

    try:
        wrote = request_preempt(workflow_name, owner_pid, requested_by=requested_by)
    except WorkflowError as e:
        click.secho(f"  {e}", fg="yellow", err=True)
        sys.exit(e.exit_code)
    click.echo("signaled" if wrote else "already-set")
