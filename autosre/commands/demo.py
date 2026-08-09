"""``autosre demo`` commands."""

from __future__ import annotations

import sys

import click


@click.group()
def demo() -> None:
    """Manage enterprise demo scenarios."""
    pass


@demo.command("list")
def demo_list() -> None:
    """List available demo scenarios."""
    from autosre.demos.scenario import DemoScenario, list_scenarios

    scenarios = list_scenarios()
    if not scenarios:
        click.echo("No scenarios found.")
        return

    click.echo("Available demo scenarios:")
    click.echo()
    for name in scenarios:
        try:
            s = DemoScenario.load(name)
            cluster = " [cluster]" if s.cluster_required else ""
            click.echo(f"  {name:25} {s.total_minutes:3}min  {s.model:20} {s.audience}{cluster}")
        except Exception:
            click.echo(f"  {name:25} (error loading)")


@demo.command("run")
@click.argument("scenario")
@click.option(
    "--audience",
    "-a",
    type=click.Choice(["cxo", "engineering", "finance", "hr", "marketing", "product"]),
    help="Override audience profile",
)
@click.option("--skip-preflight", is_flag=True, help="Skip preflight checks")
def demo_run(scenario: str, audience: str | None, skip_preflight: bool) -> None:
    """Run a demo scenario.

    \b
    Examples:
      autosre demo run enterprise-overview
      autosre demo run deep-tech --audience engineering
      autosre demo run quick-impact --skip-preflight
    """
    from autosre.demos.audience import AUDIENCE_PROFILES
    from autosre.demos.runner import DemoRunner
    from autosre.demos.scenario import DemoScenario

    try:
        s = DemoScenario.load(scenario)
    except FileNotFoundError as e:
        click.secho(f"ERROR: {e}", fg="red")
        sys.exit(1)

    profile = None
    if audience:
        profile = AUDIENCE_PROFILES.get(audience)
    elif s.audience in AUDIENCE_PROFILES:
        profile = AUDIENCE_PROFILES[s.audience]

    runner = DemoRunner(s, audience=profile)
    if not runner.run(skip_preflight=skip_preflight):
        sys.exit(1)


@demo.command("preflight")
@click.argument("scenario")
def demo_preflight(scenario: str) -> None:
    """Run preflight checks for a demo scenario."""
    from autosre.demos.runner import DemoRunner
    from autosre.demos.scenario import DemoScenario

    try:
        s = DemoScenario.load(scenario)
    except FileNotFoundError as e:
        click.secho(f"ERROR: {e}", fg="red")
        sys.exit(1)

    runner = DemoRunner(s)
    ok, issues = runner.preflight()

    if ok:
        click.secho("All preflight checks passed!", fg="green")
    else:
        click.secho("Preflight FAILED:", fg="red")
        for issue in issues:
            click.echo(f"  - {issue}")
        sys.exit(1)


@demo.command("incident")
@click.option(
    "--fault",
    "fault_id",
    default=None,
    help="Fault to inject (default: the recommended one). See --list-faults.",
)
@click.option("--list-faults", is_flag=True, help="List available faults and exit.")
@click.option(
    "--restore",
    "do_restore",
    is_flag=True,
    help="Revert a previously injected fault and exit (safety net).",
)
@click.option("--status", "show_status", is_flag=True, help="Show the live fault state and exit.")
@click.option(
    "--headless",
    is_flag=True,
    help="Launch the investigation with `autosre claude --headless` (autonomous) "
    "instead of the interactive TUI.",
)
@click.option(
    "--no-launch",
    is_flag=True,
    help="Inject the fault and print the kickoff prompt, but don't launch Claude.",
)
@click.option("-y", "--yes", is_flag=True, help="Skip the confirmation prompt before injecting.")
def demo_incident(
    fault_id: str | None,
    list_faults: bool,
    do_restore: bool,
    show_status: bool,
    headless: bool,
    no_launch: bool,
    yes: bool,
) -> None:
    """Live SRE incident: inject a k3s fault, then let the local model fix it.

    Breaks a *secondary* meeting-scribe backend (speaker diarization) in k3s so
    a warning surfaces, then hands a short investigation prompt to the local
    model via `autosre claude`. Core ASR/translation are never touched. The
    fault is always reversible with `--restore`.

    \b
    Examples:
      autosre demo incident                 # inject + investigate interactively
      autosre demo incident --headless      # autonomous investigation
      autosre demo incident --no-launch     # inject only, print the prompt
      autosre demo incident --restore       # revert the fault
    """
    import json
    import shutil
    import subprocess

    from autosre.demos import incident as inc

    if list_faults:
        click.secho("Available faults:", bold=True)
        for fid, f in inc.FAULTS.items():
            marker = " (default)" if fid == inc.DEFAULT_FAULT else ""
            click.echo(f"  {fid}{marker}")
            click.echo(f"      {f.summary}")
        return

    if do_restore:
        try:
            click.echo(inc.restore())
        except inc.IncidentError as e:
            click.secho(f"Restore failed: {e}", fg="red")
            sys.exit(1)
        return

    if show_status:
        state = inc.load_state()
        if state is None:
            click.echo("No injected fault on record.")
            return
        click.secho("Injected fault:", bold=True)
        click.echo(json.dumps(state, indent=2))
        return

    # Refuse to stack faults: an existing state file means one is already live.
    if inc.load_state() is not None:
        click.secho(
            "A fault is already injected. Run `autosre demo incident --restore` first "
            "(or `--status` to inspect it).",
            fg="yellow",
        )
        sys.exit(1)

    fault = inc.FAULTS.get(fault_id or inc.DEFAULT_FAULT)
    if fault is None:
        click.secho(
            f"Unknown fault '{fault_id}'. Run `autosre demo incident --list-faults`.",
            fg="red",
        )
        sys.exit(1)

    click.secho(f"Fault: {fault.fault_id}", bold=True)
    click.echo(f"  {fault.summary}")
    click.echo(f"  Target: {fault.namespace}/{fault.deployment} (secondary backend)")
    click.echo()

    if not yes and not click.confirm("Inject this fault into the LIVE cluster now?", default=False):
        click.echo("Aborted - nothing changed.")
        return

    # Inject.
    try:
        state = inc.inject(fault)
    except inc.IncidentError as e:
        click.secho(f"Injection failed: {e}", fg="red")
        sys.exit(1)
    click.secho("Fault injected.", fg="green")

    click.echo("Waiting for the failing pod to surface...")
    symptom = inc.pod_symptom(state)
    click.secho(f"  Pod status: {symptom}", fg="yellow")
    click.secho("  (meeting-scribe now reports speaker diarization as unavailable.)", fg="yellow")
    click.echo()

    # Kickoff prompt.
    prompt = inc.build_prompt(fault)
    click.secho("─── Kickoff prompt ───", fg="cyan", bold=True)
    click.echo(prompt)
    click.secho("──────────────────────", fg="cyan", bold=True)
    click.echo()

    if no_launch:
        click.echo("Fault is live; investigation not launched (--no-launch).")
        click.echo("  Launch:  autosre claude" + (" --headless" if headless else ""))
        click.echo("  Revert:  autosre demo incident --restore")
        return

    autosre_bin = shutil.which("autosre")
    if not autosre_bin:
        click.secho(
            "Could not find the `autosre` executable to launch the investigation. "
            "The fault is live; revert with `autosre demo incident --restore`.",
            fg="red",
        )
        sys.exit(1)

    argv = [autosre_bin, "claude", "--auto-start"]
    if headless:
        argv.append("--headless")
    argv.append(prompt)

    click.secho("Launching the local model to investigate...", fg="cyan")
    click.echo()
    subprocess.run(argv, check=False)

    # The model may have remediated by editing the Deployment directly, so check
    # the live cluster rather than trusting the state file.
    click.echo()
    if inc.is_resolved(state):
        click.secho("Diarization backend restored - incident resolved.", fg="green")
        inc.clear_state()
    else:
        click.secho(
            "Fault still appears active. Revert with `autosre demo incident --restore`.",
            fg="yellow",
        )
