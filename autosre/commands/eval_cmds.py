"""``autosre eval`` command."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import click

import autosre.cli as _cli
from autosre.models import OPUS_1M


@click.group("eval")
def eval_group() -> None:
    """Run eval suites, list past runs, compare runs bidirectionally."""
    pass


@eval_group.command("suites")
@click.option("--show", default=None, help="Show one suite in detail")
def eval_suites(show: str | None) -> None:
    """List available eval suites, or show one in detail."""
    from autosre.eval.suite import load_all_suites

    suites = load_all_suites()
    if show:
        suite = suites.get(show)
        if suite is None:
            click.secho(f"ERROR: unknown suite: {show}", fg="red")
            sys.exit(1)
        click.echo(f"{suite.name}: {suite.description}")
        click.echo(f"  category: {suite.category}")
        click.echo(f"  agents:   {suite.num_agents}")
        for i, role in enumerate(suite.agent_roles):
            click.echo(f"    Agent {i + 1}: {role}")
        return
    click.echo("Available eval suites:")
    click.echo()
    for name, suite in suites.items():
        click.echo(f"  {name:16} {suite.num_agents} agents  {suite.description}")


@eval_group.command("run")
@click.option(
    "--provider",
    type=click.Choice(["local", "anthropic"]),
    required=True,
    help="Which provider to route through for this run",
)
@click.option(
    "--suite",
    "suites",
    multiple=True,
    required=True,
    help="Suite name(s); repeat --suite or use a comma-separated list",
)
@click.option(
    "--target",
    type=click.Path(exists=True, file_okay=False, dir_okay=True, path_type=Path),
    default=Path(),
    help="Target repository path (default: cwd)",
)
@click.option("--run-id", default=None, help="Short tag appended to the run directory name")
@click.option(
    "--anthropic-model",
    default=OPUS_1M,
    help="Model id when provider=anthropic",
)
@click.option(
    "--allow-dirty",
    is_flag=True,
    help="Allow snapshotting an unclean tree via a full file-copy",
)
@click.option(
    "--keep-worktrees",
    is_flag=True,
    help="Do not remove per-suite worktrees after the run (debugging)",
)
def eval_run(
    provider: str,
    suites: tuple[str, ...],
    target: Path,
    run_id: str | None,
    anthropic_model: str,
    allow_dirty: bool,
    keep_worktrees: bool,
) -> None:
    """Capture a single-provider eval run.

    \b
    Examples:
      autosre eval run --provider=local --suite=security --target=.
      autosre eval run --provider=anthropic --suite=security,a11y,i18n --target=.
    """
    from autosre.eval.report import write_report_md
    from autosre.eval.runner import EvalRunner
    from autosre.swarm.launcher import SwarmLauncher

    suite_list = _split_suites(suites)

    def factory(prov, _suite):  # type: ignore[no-untyped-def]
        from autosre.backends import BackendType

        b = _cli.get_backend(BackendType.VLLM)
        if prov == "anthropic":
            # Online mode uses Claude Code's native auth; the k3s vLLM client is
            # only a stub for the launcher API here.
            return SwarmLauncher(
                b,
                provider="anthropic",
                anthropic_model=anthropic_model,
            )
        if not b.is_healthy():
            click.secho(
                "ERROR: provider=local requires 'autosre start' first.",
                fg="red",
            )
            sys.exit(1)
        return SwarmLauncher(b, provider="local")

    # The local vLLM proxy logs in k3s mode to /data/autosre/proxy-requests.jsonl,
    # not the host default; point the capture reader at the same file the proxy
    # writes (metrics resolves the k3s-vs-host path).
    from autosre import metrics

    runner = EvalRunner(launcher_factory=factory, proxy_log_path=metrics.PROXY_LOG_PATH)
    try:
        result = runner.run(
            provider=provider,  # type: ignore[arg-type]
            suites=suite_list,
            target=target.resolve(),
            run_id=run_id,
            anthropic_model=anthropic_model,
            allow_dirty=allow_dirty,
            keep_worktrees=keep_worktrees,
        )
    except ValueError as e:
        click.secho(f"ERROR: {e}", fg="red")
        sys.exit(1)

    report_path = write_report_md(result)
    click.secho(f"Run complete: {result.run_dir}", fg="green", bold=True)
    click.echo(f"  Findings: {sum(len(s.findings) for s in result.suites)}")
    click.echo(f"  Report:   {report_path}")


@eval_group.command("list")
def eval_list() -> None:
    """List past eval runs under ~/.local/share/autosre/eval-runs/."""
    from autosre.eval.runner import EVAL_RUNS_ROOT

    root = EVAL_RUNS_ROOT
    if not root.exists():
        click.echo("(no runs yet)")
        return
    runs = sorted(
        [p for p in root.iterdir() if p.is_dir() and (p / "manifest.json").exists()],
        reverse=True,
    )
    if not runs:
        click.echo("(no runs yet)")
        return
    for run in runs:
        import json as _json

        data = _json.loads((run / "manifest.json").read_text())
        click.echo(
            f"  {run.name:60} provider={data.get('provider'):9} "
            f"suites={len(data.get('suites') or [])}"
        )


@eval_group.command("show")
@click.argument("run")
def eval_show(run: str) -> None:
    """Print the report.md for a run (by id or directory path)."""
    from autosre.eval.report import load_report_md
    from autosre.eval.runner import EVAL_RUNS_ROOT

    run_dir = _resolve_run_dir(run, EVAL_RUNS_ROOT)
    click.echo(load_report_md(run_dir))


@eval_group.command("compare")
@click.argument("run_a")
@click.argument("run_b")
@click.option("--suite", "suite_filter", multiple=True, help="Limit to these suites")
@click.option("--allow-sha-mismatch", is_flag=True)
@click.option("--allow-suite-mismatch", is_flag=True)
@click.option("--allow-same-provider", is_flag=True)
@click.option("--include-failed-suites", is_flag=True)
@click.option("--no-judge", is_flag=True, help="Skip the Opus judge tier")
def eval_compare(
    run_a: str,
    run_b: str,
    suite_filter: tuple[str, ...],
    allow_sha_mismatch: bool,
    allow_suite_mismatch: bool,
    allow_same_provider: bool,
    include_failed_suites: bool,
    no_judge: bool,
) -> None:
    """Compare two independent eval runs bidirectionally."""

    from autosre.eval.differ import (
        CompareOverrides,
        CompareRefusedError,
        compare,
        write_compare_dir,
    )
    from autosre.eval.judge import Judge
    from autosre.eval.report import write_compare_md
    from autosre.eval.runner import EVAL_RUNS_ROOT

    a_dir = _resolve_run_dir(run_a, EVAL_RUNS_ROOT)
    b_dir = _resolve_run_dir(run_b, EVAL_RUNS_ROOT)

    overrides = CompareOverrides(
        allow_sha_mismatch=allow_sha_mismatch,
        allow_suite_mismatch=allow_suite_mismatch,
        allow_same_provider=allow_same_provider,
        include_failed_suites=include_failed_suites,
    )

    judge = None if no_judge else Judge()

    try:
        result = compare(
            a_dir,
            b_dir,
            overrides=overrides,
            suite_filter=list(suite_filter) if suite_filter else None,
            judge=judge,
        )
    except CompareRefusedError as e:
        click.secho(f"ERROR: {e}", fg="red")
        sys.exit(2)

    ts = time.strftime("%Y-%m-%dT%H-%M-%S", time.gmtime())
    out_dir = EVAL_RUNS_ROOT / "compares" / f"{ts}-{a_dir.name}-vs-{b_dir.name}"
    index_path = EVAL_RUNS_ROOT / "compares.jsonl"
    write_compare_dir(result, out_dir, index_path=index_path)
    write_compare_md(result, out_dir)
    click.secho(f"Compare written: {out_dir}", fg="green", bold=True)
    click.echo(f"  compare.md:   {out_dir / 'compare.md'}")
    click.echo(f"  compare.json: {out_dir / 'compare.json'}")


def _split_suites(suites: tuple[str, ...]) -> list[str]:
    out: list[str] = []
    for entry in suites:
        for part in entry.split(","):
            stripped = part.strip()
            if stripped:
                out.append(stripped)
    return out


def _resolve_run_dir(run: str, root: Path) -> Path:
    """Accept either a full path or a bare run id under ``root``."""
    p = Path(run)
    if p.is_absolute() and p.exists():
        return p
    candidate = root / run
    if candidate.exists():
        return candidate
    # Fuzzy: any dir ending with run
    if root.exists():
        for child in root.iterdir():
            if child.name.endswith(run) and (child / "manifest.json").exists():
                return child
    click.secho(f"ERROR: run not found: {run}", fg="red")
    sys.exit(1)
