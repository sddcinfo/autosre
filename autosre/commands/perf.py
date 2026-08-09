"""``autosre perf`` - concurrent-workload regression harness for the shared vLLM."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import click

from autosre.config import get_vllm_url as _get_vllm_url


@click.group("perf")
def perf() -> None:
    """Concurrent-workload regression harness for the shared vLLM.

    \b
    Drives translation (priority=-10) and coding (priority=10) workloads
    simultaneously against the running vLLM on :8010, records per-workload
    TTFT / TPS percentiles plus vLLM scheduler counters, and compares
    against a committed named baseline under benchmarks/baselines/.

    \b
    Exit codes:
      0 - clean (within tolerance, or no baseline to compare)
      1 - warn-only violations
      2 - one or more fail-severity violations
    """


def _check_gpu_contention(allow: bool) -> None:
    """Preflight for `autosre perf run`: refuse to benchmark when anything
    other than the target vLLM is holding GPU context.

    Detects (a) running meeting-scribe containers by name and (b) any
    non-autosre-vllm-local process in ``nvidia-smi --query-compute-apps``.
    Both produce wildly inflated TTFT / depressed TPS numbers that are
    not comparable to a committed baseline. Exits non-zero unless
    ``--allow-contention`` is passed.
    """
    import subprocess as _sp

    if allow:
        click.secho(
            "  [warn] --allow-contention set - numbers will not be comparable to the baseline",
            fg="yellow",
        )
        return

    offenders: list[str] = []

    try:
        r = _sp.run(
            [
                "docker",
                "ps",
                "--filter",
                "name=scribe",
                "--format",
                "{{.Names}}",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        scribe_names = [n for n in r.stdout.splitlines() if n.strip()]
        if scribe_names:
            offenders.append(f"meeting-scribe containers: {', '.join(scribe_names)}")
    except FileNotFoundError, _sp.TimeoutExpired:
        pass

    # k3s mode: the docker check above only sees compose containers. A running
    # meeting-scribe POD contends too - GPU sharing is raw passthrough, so an
    # un-quiesced scribe pod silently poisons the bench. (k3s-aware preflight.)
    try:
        from autosre.config import is_k3s_mode

        if is_k3s_mode():
            from autosre import k3s_cmd

            r = k3s_cmd.kubectl(
                "get",
                "pods",
                "-n",
                "meeting-scribe",
                "--field-selector=status.phase=Running",
                "-o",
                "jsonpath={.items[*].metadata.name}",
                timeout=15,
            )
            pods = [p for p in r.stdout.split() if p.strip()]
            if pods:
                offenders.append(f"meeting-scribe k3s pods Running: {', '.join(pods)}")
    except Exception:
        pass

    try:
        r = _sp.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        gpu_procs = [line for line in r.stdout.splitlines() if line.strip()]
        # Expect ONLY the autosre vLLM EngineCore(s). ANY foreign process is
        # contention regardless of count - a single stray python holding CUDA
        # context alongside one EngineCore poisons the bench just the same.
        foreign = [line for line in gpu_procs if "VLLM::EngineCore" not in line]
        if foreign:
            offenders.append(
                "non-vLLM process(es) holding GPU context (contention):\n    "
                + "\n    ".join(foreign)
            )
        if not any("VLLM::EngineCore" in line for line in gpu_procs):
            offenders.append("no vLLM EngineCore found on the GPU - is autosre-vllm-local up?")
    except FileNotFoundError, _sp.TimeoutExpired:
        pass

    if offenders:
        click.secho(
            "refusing to run perf benchmark - GPU contention detected:",
            fg="red",
            bold=True,
        )
        for line in offenders:
            click.echo(f"  • {line}")
        click.echo()
        click.echo("Quiesce the environment and retry:")
        click.echo(
            "  systemctl --user stop meeting-scribe.service  # stop systemd supervisor first"
        )
        click.echo(
            "  meeting-scribe gb10 down                      # then the compose stack + autoheal"
        )
        click.echo("  autosre perf run                              # re-run")
        click.echo()
        click.echo("Restore after benchmarking:")
        click.echo("  systemctl --user start meeting-scribe.service")
        click.echo()
        click.echo("Or bypass (numbers will not match the baseline):")
        click.echo("  autosre perf run --allow-contention")
        raise click.exceptions.Exit(code=3)


@perf.command("run")
@click.option(
    "--baseline",
    "-b",
    default=None,
    help="Named baseline to compare against. Defaults to the committed production baseline "
    "for --profile shared; the dedicated profile has no committed baseline yet, so it "
    "REQUIRES an explicit --baseline or --no-compare.",
)
@click.option(
    "--profile",
    type=click.Choice(["shared", "dedicated"]),
    default="shared",
    help="Workload profile. 'shared' = translation + coding co-tenancy (the default, the "
    "committed production envelope). 'dedicated' = coding + audit-shaped ingest with NO "
    "translation phases (run it against the dedicated overlay: scribe at 0, util 0.78). "
    "--saturate-slots is ignored in dedicated (no priority scheduling to exercise).",
)
@click.option("--duration", "-d", default=60, help="Seconds per measured phase.")
@click.option("--coding-concurrency", default=2, help="Parallel coding requests during contention.")
@click.option(
    "--ingest-concurrency",
    default=16,
    help="Parallel ingest requests in the dedicated profile (16 mirrors the repo-audit "
    "client's fan-out). Ignored in the shared profile.",
)
@click.option(
    "--translation-rps", default=2.0, help="Translation requests per second during contention."
)
@click.option(
    "--saturate-slots", is_flag=True, help="Add a saturation phase that forces priority preemption."
)
@click.option(
    "--saturate-concurrency",
    default=16,
    help="Coding concurrency for the --saturate-slots phase. Sweep this (e.g. 8/16/24/32) to "
    "find the dedicated-coding max_num_seqs knee. Previously fixed at 16 in RunConfig.",
)
@click.option(
    "--url",
    "target_url",
    default=None,
    help="Target a specific vLLM base URL (e.g. a staging server http://<clusterip>:8015) "
    "instead of the pinned production ClusterIP. Redirects both the /v1/models probe and the "
    "harness workload, and implies --no-proxy-check (the :8011 proxy stays pinned to prod).",
)
@click.option("--no-proxy-check", is_flag=True, help="Skip the :8011 proxy sanity check.")
@click.option("--no-save", is_flag=True, help="Don't write the run JSON/markdown to disk.")
@click.option(
    "--no-compare", is_flag=True, help="Skip baseline comparison even if the baseline exists."
)
@click.option(
    "--allow-contention",
    is_flag=True,
    help="Bypass the GPU-contention preflight (meeting-scribe ASR/TTS/diarize containers sharing the GPU). "
    "Numbers will not be comparable to the baseline.",
)
@click.option(
    "--model",
    "model_id",
    default=None,
    help="Override the model id sent in chat-completion payloads. Defaults to the hardcoded "
    "3.5-INT4 id; set this when benching a different loaded model (e.g. 3.6-FP8) against "
    "the running vLLM endpoint.  When unset but an active backend is detected, the id is "
    "auto-resolved from `/v1/models` so a cold-swapped server doesn't silently produce "
    "4xx errors against the old hardcoded id.",
)
@click.option(
    "--lock-clocks/--no-lock-clocks",
    default=True,
    help="Pin the GPU graphics clock (floor == ceiling) around the measured phases so "
    "boost/thermal drift doesn't inflate run-to-run spread. Best-effort: records "
    "locked=false and runs unlocked if the privileged wrapper or sudo isn't available.",
)
@click.option(
    "--lock-clock-mhz",
    default=None,
    type=int,
    help="Explicit graphics clock to lock to. Defaults to the GPU's max supported clock.",
)
def perf_run(
    baseline: str | None,
    profile: str,
    duration: int,
    coding_concurrency: int,
    ingest_concurrency: int,
    translation_rps: float,
    saturate_slots: bool,
    saturate_concurrency: int,
    target_url: str | None,
    no_proxy_check: bool,
    no_save: bool,
    no_compare: bool,
    allow_contention: bool,
    model_id: str | None,
    lock_clocks: bool,
    lock_clock_mhz: int | None,
) -> None:
    """Run the concurrent-workload benchmark and compare against a baseline."""
    import asyncio
    import json as _json
    import os as _os
    import sys as _sys
    from pathlib import Path as _Path

    import httpx as _httpx

    from autosre.perf.baseline import compare, load_baseline
    from autosre.perf.harness import RunConfig
    from autosre.perf.harness import run as run_harness
    from autosre.perf.report import render_markdown, render_stdout

    if baseline is None:
        if profile == "dedicated":
            # Fail closed until the dedicated NVFP4 baseline is captured and
            # committed; wiring a default that names a missing file would turn
            # every dedicated run into a confusing FileNotFoundError instead.
            if not no_compare:
                click.secho(
                    "No dedicated baseline is committed yet: pass --baseline <name> "
                    "or --no-compare.",
                    fg="red",
                )
                _sys.exit(2)
        else:
            baseline = "gb10_qwen36_fp8_flashinfer"

    _check_gpu_contention(allow_contention)

    # Resolve the served model id from /v1/models when the caller didn't
    # pin one explicitly. Without this, `perf run` silently defaults to
    # the hardcoded 3.5-INT4 id and fires thousands of 4xx-erroring
    # requests against any other loaded model.
    if model_id is None:
        vllm_url = target_url or _get_vllm_url()
        try:
            resp = _httpx.get(f"{vllm_url}/v1/models", timeout=5)
            if resp.status_code == 200:
                data = resp.json()
                served = data.get("data", [])
                if served:
                    resolved = served[0].get("id")
                    if isinstance(resolved, str) and resolved:
                        model_id = resolved
                        click.echo(f"  model: auto-detected served id = {model_id}")
        except Exception:
            pass

    cfg_kwargs: dict[str, Any] = {
        "duration_seconds": duration,
        "profile": profile,
        "coding_concurrency": coding_concurrency,
        "ingest_concurrency": ingest_concurrency,
        "translation_rps": translation_rps,
        "saturate_slots": saturate_slots,
        "saturate_concurrency": saturate_concurrency,
        # A staging --url stays off the pinned :8011 proxy, so its sanity check
        # cannot pass; force it off rather than fail a run that is otherwise fine.
        "run_proxy_check": not no_proxy_check and target_url is None,
        "lock_clocks": lock_clocks,
        "lock_clock_mhz": lock_clock_mhz,
    }
    if target_url:
        cfg_kwargs["vllm_url"] = target_url
    if model_id:
        cfg_kwargs["model_id"] = model_id
    cfg = RunConfig(**cfg_kwargs)

    if profile == "dedicated":
        click.secho(
            f"perf run [dedicated] - duration={duration}s  coding_conc={coding_concurrency}  "
            f"ingest_conc={ingest_concurrency}",
            bold=True,
        )
        if saturate_slots:
            click.secho("  (--saturate-slots ignored in the dedicated profile)", fg="yellow")
    else:
        click.secho(
            f"perf run - duration={duration}s  coding_conc={coding_concurrency}  "
            f"translation_rps={translation_rps}",
            bold=True,
        )
        if saturate_slots:
            click.echo("  (saturation phase enabled)")
    click.echo()

    result = asyncio.run(run_harness(cfg))

    if lock_clocks:
        if result.environment.get("gpu_clock_locked"):
            click.echo(f"  clocks locked @ {result.environment.get('gpu_clock_mhz_locked')} MHz")
        else:
            reason = result.environment.get("gpu_clock_lock_error", "unknown")
            click.secho(f"  clocks NOT locked: {reason}", fg="yellow")

    base = None
    violations = []
    baseline_missing = False
    if not no_compare:
        # The early fail-closed exit above guarantees a name by this point.
        assert baseline is not None
        try:
            base = load_baseline(baseline)
            violations = compare(result, base)
        except FileNotFoundError:
            # Fail closed: a typo'd --baseline must not skip the regression
            # gate and exit 0. The run is still rendered/saved below, then we
            # exit nonzero. Use --no-compare to run without a baseline.
            baseline_missing = True
            click.secho(
                f"Baseline '{baseline}' not found - comparison impossible "
                "(pass --no-compare to skip the gate deliberately).",
                fg="red",
            )

    render_stdout(result, base, violations)

    if not no_save:
        data_dir = (
            _Path(_os.environ.get("XDG_DATA_HOME", _Path.home() / ".local" / "share"))
            / "autosre"
            / "perf"
        )
        data_dir.mkdir(parents=True, exist_ok=True)
        json_path = data_dir / f"run-{result.timestamp}.json"
        md_path = data_dir / f"run-{result.timestamp}.md"
        json_path.write_text(_json.dumps(result.to_json(), indent=2, ensure_ascii=False) + "\n")
        md_path.write_text(render_markdown(result, base, violations, title="autosre perf run"))
        click.echo(f"run saved: {json_path}")
        click.echo(f"markdown:  {md_path}")

    fails = [v for v in violations if v.severity == "fail"]
    warns = [v for v in violations if v.severity == "warn"]
    if fails or baseline_missing:
        _sys.exit(2)
    if warns:
        _sys.exit(1)
    _sys.exit(0)


@perf.command("save-baseline")
@click.argument("name")
@click.option(
    "--from",
    "from_run",
    type=click.Path(exists=True, path_type=Path),
    help="Promote a specific run JSON (defaults to most recent).",
)
def perf_save_baseline(name: str, from_run: Path | None) -> None:
    """Promote a run to a committed baseline under benchmarks/baselines/."""
    import json as _json
    import os as _os
    from pathlib import Path as _Path

    from autosre.perf.baseline import baselines_dir, save_baseline
    from autosre.perf.harness import (
        PhaseResult,
        ProxySanity,
        RunResult,
        SchedulerCounters,
    )
    from autosre.perf.report import render_markdown

    if from_run is None:
        data_dir = (
            _Path(_os.environ.get("XDG_DATA_HOME", _Path.home() / ".local" / "share"))
            / "autosre"
            / "perf"
        )
        candidates = sorted(data_dir.glob("run-*.json"))
        if not candidates:
            click.secho(
                "No runs found in $XDG_DATA_HOME/autosre/perf/. Run `autosre perf run` first.",
                fg="red",
            )
            sys.exit(1)
        from_run = candidates[-1]
        click.echo(f"Promoting most recent run: {from_run}")

    raw = _json.loads(from_run.read_text())
    run = RunResult(
        timestamp=raw["timestamp"],
        config=raw["config"],
        environment=raw["environment"],
        phases=[PhaseResult(**p) for p in raw["phases"]],
        scheduler=SchedulerCounters(**raw["scheduler"]),
        proxy_sanity=ProxySanity(**raw["proxy_sanity"]) if raw.get("proxy_sanity") else None,
    )

    # Verify recipe files haven't changed since perf run BEFORE writing the
    # baseline, so a drift-failing run never leaves an unvalidated (and
    # save_baseline-overwritten) baseline on disk that a later `perf run -b`
    # would silently compare against. recipe_hashes keys are repo-root-relative
    # (recipe_content_hashes uses `git ls-files --full-name`), so resolve them
    # against the repo root, NOT Path.cwd() - otherwise the drift gate silently
    # no-ops from any subdirectory and the relative_to() below raises.
    import subprocess as _sp

    from autosre.hooks_backend import recipe_guard as _rg

    root_proc = _sp.run(
        ["git", "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    if root_proc.returncode != 0:
        click.secho(
            "ERROR: save-baseline must run inside the autosre git repo "
            "(recipe hashes are repo-root-relative and cannot be verified here).",
            fg="red",
        )
        sys.exit(1)
    repo_root = _Path(root_proc.stdout.strip())

    run_recipe_hashes: dict[str, str] = raw.get("environment", {}).get("recipe_hashes", {})
    for rel_path, validated_hash in run_recipe_hashes.items():
        full = repo_root / rel_path
        if not full.exists():
            continue
        current_hash = _rg.content_hash(full.read_text())
        if current_hash != validated_hash:
            click.secho(
                f"ERROR: {rel_path} has changed since perf run "
                f"(run hash: {validated_hash[:12]}…, current: {current_hash[:12]}…). "
                f"Re-run `autosre perf run` with the current recipe.",
                fg="red",
            )
            sys.exit(1)

    # Drift check passed: now write the baseline + markdown.
    json_path = save_baseline(name, run)
    md_path = baselines_dir() / f"{name}.md"
    md_path.write_text(render_markdown(run, None, [], title=f"baseline: {name}"))

    approved = 0
    for rel_path, validated_hash in run_recipe_hashes.items():
        if _rg.is_protected_recipe(rel_path):
            _rg.write_perf_approval(str(repo_root / rel_path), validated_hash)
            approved += 1
    if approved:
        click.echo(f"Minted {approved} recipe approval token(s)")

    def _display(p: Path) -> Path:
        # Repo-root-relative for the git add hint; absolute when the file
        # lives outside the repo (e.g. a redirected baselines dir in tests).
        try:
            return p.relative_to(repo_root)
        except ValueError:
            return p

    click.secho(f"Wrote {json_path}", fg="green")
    click.secho(f"Wrote {md_path}", fg="green")
    click.echo()
    click.echo("To commit:")
    click.echo(f"  git add {_display(json_path)} {_display(md_path)}")
    click.echo(f"  git commit -m 'perf: add {name} baseline'")


@perf.command("compare")
@click.argument("run_path", type=click.Path(exists=True, path_type=Path))
@click.option(
    "--baseline",
    "-b",
    default="gb10_qwen36_fp8_flashinfer",
    help="Baseline name to compare against.",
)
def perf_compare(run_path: Path, baseline: str) -> None:
    """Re-run baseline comparison on a stored run JSON (offline)."""
    import json as _json

    from autosre.perf.baseline import compare, load_baseline
    from autosre.perf.harness import (
        PhaseResult,
        ProxySanity,
        RunResult,
        SchedulerCounters,
    )
    from autosre.perf.report import render_stdout

    raw = _json.loads(run_path.read_text())
    run = RunResult(
        timestamp=raw["timestamp"],
        config=raw["config"],
        environment=raw["environment"],
        phases=[PhaseResult(**p) for p in raw["phases"]],
        scheduler=SchedulerCounters(**raw["scheduler"]),
        proxy_sanity=ProxySanity(**raw["proxy_sanity"]) if raw.get("proxy_sanity") else None,
    )
    base = load_baseline(baseline)
    violations = compare(run, base)
    render_stdout(run, base, violations)

    fails = [v for v in violations if v.severity == "fail"]
    warns = [v for v in violations if v.severity == "warn"]
    if fails:
        sys.exit(2)
    if warns:
        sys.exit(1)


@perf.command("list")
def perf_list() -> None:
    """List committed baselines and recent runs."""
    import os as _os
    from pathlib import Path as _Path

    from autosre.perf.baseline import baselines_dir

    click.secho("Committed baselines", bold=True)
    bdir = baselines_dir()
    if bdir.exists():
        for f in sorted(bdir.glob("*.json")):
            click.echo(f"  {f.stem}  ({f})")
    else:
        click.echo("  (none)")

    click.echo()
    click.secho("Recent runs", bold=True)
    data_dir = (
        _Path(_os.environ.get("XDG_DATA_HOME", _Path.home() / ".local" / "share"))
        / "autosre"
        / "perf"
    )
    if data_dir.exists():
        runs = sorted(data_dir.glob("run-*.json"), reverse=True)[:10]
        for f in runs:
            click.echo(f"  {f.stem}  ({f})")
    else:
        click.echo("  (none)")


@perf.command("show")
@click.argument("name")
def perf_show(name: str) -> None:
    """Render a baseline's markdown to stdout."""
    from autosre.perf.baseline import baselines_dir

    md = baselines_dir() / f"{name}.md"
    if not md.exists():
        click.secho(f"Baseline markdown not found: {md}", fg="red")
        sys.exit(1)
    click.echo(md.read_text())


@perf.command("approve-edit")
@click.option("--recipe", "recipe_path", required=True, help="Path to the protected recipe YAML")
@click.option(
    "--old-string",
    "old_string",
    required=True,
    help="Exact substring to replace (same semantics as the Edit tool)",
)
@click.option(
    "--new-string",
    "new_string",
    required=True,
    help="Replacement substring (same semantics as the Edit tool)",
)
@click.option(
    "--yes",
    is_flag=True,
    help="Skip the interactive confirmation prompt (for scripted use)",
)
@click.option(
    "--ttl-seconds",
    type=int,
    default=None,
    help="Approval lifetime in seconds (default: 7200 = 2h)",
)
def perf_approve_edit(
    recipe_path: str,
    old_string: str,
    new_string: str,
    yes: bool,
    ttl_seconds: int | None,
) -> None:
    """Mint an approval token for a specific recipe edit without re-benching.

    Companion to the PreToolUse recipe guard: an agent can suggest a
    recipe change but cannot apply it until a fresh approval token
    exists for the exact post-edit content.  ``save-baseline`` mints
    such tokens automatically after a validated perf run; this
    command is the explicit human-consent path for changes that are
    known safe or are about to be perf-validated in a separate
    tuning loop.

    The flow:

    \b
    1. Agent proposes a change (--old-string / --new-string).
    2. Operator runs this command, reviews the diff + list of
       perf-sensitive params that will change, and either confirms
       (interactive [y/N] prompt) or passes --yes.
    3. Token is written keyed on hash(post-edit-content); any
       subsequent Edit-tool call applying the exact same old/new
       strings passes the PreToolUse recipe guard.

    Example::

        autosre perf approve-edit \\
          --recipe autosre/backends/recipes/qwen3.6-35b-a3b-nvfp4.yaml \\
          --old-string "max_num_batched_tokens: 4096" \\
          --new-string "max_num_batched_tokens: 8192"
    """
    from autosre.hooks_backend import recipe_guard

    path = Path(recipe_path)
    if not path.exists():
        click.secho(f"Recipe not found: {path}", fg="red")
        sys.exit(1)

    if not recipe_guard.is_protected_recipe(str(path)):
        click.secho(
            f"Not a protected recipe: {path}\n"
            "  The Edit tool guard only gates files under backends/recipes/, "
            "meeting_scribe/recipes/, or meeting_scribe/stage_configs/.  "
            "No approval needed here.",
            fg="yellow",
        )
        sys.exit(1)

    try:
        after, diff, perf_changed = recipe_guard.preview_edit(str(path), old_string, new_string)
    except ValueError as exc:
        click.secho(f"ERROR: {exc}", fg="red")
        sys.exit(1)

    click.secho("Proposed recipe edit:", bold=True)
    click.echo(f"  recipe:   {path.resolve()}")
    if perf_changed:
        click.echo("  changes:  " + ", ".join(perf_changed))
    else:
        click.secho(
            "  changes:  (no perf-sensitive params - Edit would not need approval anyway)",
            fg="yellow",
        )

    click.echo()
    click.secho("Diff:", bold=True)
    for line in diff.splitlines():
        if line.startswith("+") and not line.startswith("+++"):
            click.secho(line, fg="green")
        elif line.startswith("-") and not line.startswith("---"):
            click.secho(line, fg="red")
        else:
            click.echo(line)

    click.echo()

    if not yes:
        confirmed = click.confirm(
            "Approve this edit? (This grants the recipe-guard approval "
            "for the exact hash of the post-edit content.)",
            default=False,
        )
        if not confirmed:
            click.secho("Aborted - no token written.", fg="yellow")
            sys.exit(1)

    write_kwargs: dict[str, Any] = {"source": "approve-edit"}
    if ttl_seconds is not None:
        write_kwargs["ttl_seconds"] = ttl_seconds
    token_path = recipe_guard.write_perf_approval(
        str(path),
        recipe_guard.content_hash(after),
        **write_kwargs,
    )
    click.secho("Approval token written.", fg="green")
    click.echo(f"  path:      {token_path}")
    click.echo(f"  ttl:       {ttl_seconds if ttl_seconds is not None else 'default (7200 s)'}")
    click.echo(
        "The agent can now apply the proposed Edit via the standard tool call; "
        "the guard will match the hash and pass."
    )


@perf.command("boot")
@click.option(
    "--baseline",
    "-b",
    default=None,
    help="Boot baseline name to compare against (without boot_ prefix).",
)
@click.option(
    "--save-baseline",
    "save_name",
    default=None,
    help="Save result as a boot baseline with this name.",
)
@click.option("--no-compare", is_flag=True, help="Skip baseline comparison.")
@click.option("--no-save", is_flag=True, help="Don't write run result to disk.")
def perf_boot(
    baseline: str | None,
    save_name: str | None,
    no_compare: bool,
    no_save: bool,
) -> None:
    """Benchmark meeting-scribe cold-boot time.

    Stops the service and compose stack, starts the service, and measures
    wall-clock time until all backends are healthy. Isolates the run from
    the compose watchdog timer.
    """
    import json as _json
    import os as _os
    from pathlib import Path as _Path

    from autosre.perf.boot import (
        compare_boot,
        load_boot_baseline,
        render_boot_markdown,
        render_boot_stdout,
        run_boot_benchmark,
        save_boot_baseline,
    )

    click.secho("perf boot - cold-start benchmark", bold=True)
    click.echo()

    result = run_boot_benchmark()

    base = None
    violations = []
    if not no_compare and baseline:
        try:
            base = load_boot_baseline(baseline)
            violations = compare_boot(result, base)
        except FileNotFoundError:
            click.secho(f"Boot baseline '{baseline}' not found - skipping comparison.", fg="yellow")
        except ValueError as e:
            click.secho(f"Boot baseline error: {e}", fg="red")

    render_boot_stdout(result, base, violations)

    if not no_save:
        data_dir = (
            _Path(_os.environ.get("XDG_DATA_HOME", _Path.home() / ".local" / "share"))
            / "autosre"
            / "perf"
        )
        data_dir.mkdir(parents=True, exist_ok=True)
        json_path = data_dir / f"boot-{result.timestamp}.json"
        md_path = data_dir / f"boot-{result.timestamp}.md"
        json_path.write_text(_json.dumps(result.to_json(), indent=2, ensure_ascii=False) + "\n")
        md_path.write_text(render_boot_markdown(result, base, violations))
        click.echo(f"run saved: {json_path}")

    if save_name:
        from autosre.perf.boot import boot_baselines_dir

        json_path = save_boot_baseline(save_name, result)
        md_path = boot_baselines_dir() / f"boot_{save_name}.md"
        md_path.write_text(
            render_boot_markdown(result, None, [], title=f"boot baseline: {save_name}")
        )
        click.secho(f"Baseline saved: {json_path}", fg="green")
        click.secho(f"Markdown:       {md_path}", fg="green")

    fails = [v for v in violations if v.severity == "fail"]
    warns = [v for v in violations if v.severity == "warn"]
    if fails:
        sys.exit(2)
    if warns:
        sys.exit(1)


@perf.command("smoke")
def perf_smoke() -> None:
    """Run end-to-end smoke tests against all meeting-scribe backends.

    \b
    Tests each backend with a single request:
      ASR (8003)         - audio transcription via /v1/chat/completions
      TTS (8002)         - text-to-speech via /v1/audio/speech
      Diarization (8001) - speaker diarization via /v1/diarize
      Translation (8010) - JA→EN translation via /v1/chat/completions

    Exit codes: 0 = all pass, 2 = any failure.
    """
    import asyncio

    from autosre.perf.smoke import render_smoke_stdout
    from autosre.perf.smoke import run_smoke as _run_smoke

    click.secho("perf smoke - backend health validation", bold=True)
    click.echo()

    results = asyncio.run(_run_smoke())
    render_smoke_stdout(results)

    if any(not r.passed for r in results):
        sys.exit(2)
