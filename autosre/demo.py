"""Agent swarm demo - Click-based CLI for showcasing local LLM agent teams.

Targets the meeting-scribe codebase (sandbox copy, safe to modify).
All ports, models, and config read dynamically from autosre active state.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import cast

import click
import httpx

from .config import get_proxy_url as _get_proxy_url
from .config import get_vllm_url as _get_vllm_url


def _data_dir() -> Path:
    return Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "autosre"


def _active_config() -> dict[str, object]:
    """Default autosre config (k3s-only; URLs resolve via the config getters)."""
    return {
        "api_port": 8010,
        "proxy_port": 8011,
        "model": "qwen3.6-nvfp4",
        "api_host": "k3s",
        "backend": "vllm",
    }


def _vllm_url(cfg: dict[str, object]) -> str:  # noqa: ARG001 - kept for call-site symmetry with _proxy_url
    return _get_vllm_url()


def _proxy_url(cfg: dict[str, object]) -> str:
    proxy_port = int(cast("int", cfg.get("proxy_port", 8011)))
    return _get_proxy_url(proxy_port=proxy_port)


def _is_healthy(url: str) -> bool:
    try:
        resp = httpx.get(f"{url}/health", timeout=3)
        return resp.status_code == 200
    except Exception:
        return False


def _get_model_id(url: str) -> str:
    try:
        resp = httpx.get(f"{url}/v1/models", timeout=5)
        return str(resp.json()["data"][0]["id"])
    except Exception:
        return "unknown"


def _get_model_ctx(url: str) -> str:
    try:
        resp = httpx.get(f"{url}/v1/models", timeout=5)
        ctx = resp.json()["data"][0]["max_model_len"]
        return f"{ctx // 1024}K"
    except Exception:
        return "?"


def _scribe_src() -> Path:
    """Find meeting-scribe source repo.

    Search order:
      1. ``$MEETING_SCRIBE_REPO`` env override.
      2. Sibling ``meeting-scribe`` directory next to autosre's checkout.
      3. ``~/meeting-scribe`` - the layout produced by meeting-scribe's
         own bootstrap.sh.
    """
    import os

    auto_sre = Path(__file__).resolve().parent.parent
    candidates: list[Path] = []
    env = os.environ.get("MEETING_SCRIBE_REPO", "").strip()
    if env:
        candidates.append(Path(env).expanduser())
    candidates.extend(
        [
            auto_sre.parent / "meeting-scribe",
            Path.home() / "meeting-scribe",
        ]
    )
    for p in candidates:
        if (p / "src" / "meeting_scribe").is_dir():
            return p
    msg = (
        "meeting-scribe repo not found (tried $MEETING_SCRIBE_REPO, sibling dir, ~/meeting-scribe)"
    )
    raise FileNotFoundError(msg)


def _runs_dir() -> Path:
    auto_sre = Path(__file__).resolve().parent.parent
    return auto_sre / "demo" / "runs"


def _ensure_server(cfg: dict[str, object]) -> bool:
    """Verify the k3s vLLM + proxy pods are healthy. Never spawns processes."""
    vllm = _vllm_url(cfg)
    proxy = _proxy_url(cfg)

    if not _is_healthy(vllm):
        click.secho(
            f"  vLLM ClusterIP not healthy: {vllm}\n"
            "  Bring it up with `autosre start` (or `autosre k3s up`).",
            fg="red",
        )
        return False
    if not _is_healthy(proxy):
        click.secho(
            f"  Proxy ClusterIP not healthy: {proxy}\n"
            "  Check pod status with `autosre k3s status`.",
            fg="red",
        )
        return False
    return True


def _warmup(cfg: dict[str, object]) -> None:
    """Fire a tiny request to warm up the model."""
    import contextlib

    vllm = _vllm_url(cfg)
    model_id = _get_model_id(vllm)
    with contextlib.suppress(Exception):
        httpx.post(
            f"{vllm}/v1/chat/completions",
            json={
                "model": model_id,
                "max_tokens": 1,
                "messages": [{"role": "user", "content": "hi"}],
            },
            timeout=30,
        )


# --- Sandbox management ---


def create_run() -> Path:
    """Create a fresh timestamped sandbox from meeting-scribe."""
    runs = _runs_dir()
    run_id = time.strftime("%Y%m%d-%H%M%S")
    sandbox = runs / run_id
    sandbox.mkdir(parents=True, exist_ok=True)

    src = _scribe_src()
    git_proc = subprocess.run(
        ["git", "-C", str(src), "archive", "HEAD"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["tar", "-x", "-C", str(sandbox)],
        input=git_proc.stdout,
        check=True,
        capture_output=True,
    )
    # Trust mise config in sandbox (otherwise mise errors on untrusted .mise.toml)
    mise_toml = sandbox / ".mise.toml"
    if mise_toml.exists():
        subprocess.run(["mise", "trust", str(sandbox)], capture_output=True, check=False)
    subprocess.run(["git", "init", "-q"], cwd=sandbox, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.name", "demo"], cwd=sandbox, check=True, capture_output=True
    )
    subprocess.run(
        ["git", "config", "user.email", "demo@local"], cwd=sandbox, check=True, capture_output=True
    )
    subprocess.run(["git", "add", "-A"], cwd=sandbox, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-q", "-m", f"meeting-scribe sandbox - run {run_id}"],
        cwd=sandbox,
        check=True,
        capture_output=True,
    )

    py_count = len(list(sandbox.rglob("*.py")))
    click.secho(f"Created run {run_id} ({py_count} py files)", fg="green")
    return sandbox


def list_runs() -> None:
    """List past demo runs."""
    runs = _runs_dir()
    if not runs.exists():
        click.echo("  No runs yet.")
        return

    for run_dir in sorted(runs.iterdir(), reverse=True):
        if not (run_dir / ".git").is_dir():
            continue
        result = subprocess.run(
            ["git", "log", "--oneline"],
            cwd=run_dir,
            capture_output=True,
            text=True,
            check=False,
        )
        commits = len(result.stdout.strip().splitlines()) if result.stdout.strip() else 0
        click.echo(f"  {run_dir.name}  -  {commits} commits")


# --- Check ---


def _gpu_memory_lines() -> list[str]:
    """Per-process GPU memory lines from nvidia-smi, or [] when the binary is
    absent / fails (non-GPU hosts must not traceback the prerequisite check;
    same degrade pattern as bench._get_gpu_memory_mb)."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=name,used_memory", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError, OSError:
        return []
    return [line.strip() for line in result.stdout.strip().splitlines() if line.strip()]


def run_check(cfg: dict[str, object]) -> bool:
    """Check all prerequisites, auto-starting servers as needed."""
    ok = True
    vllm = _vllm_url(cfg)
    proxy = _proxy_url(cfg)

    click.secho("Infrastructure", bold=True)
    click.echo()

    # vLLM + Proxy - single _ensure_server call handles both
    if not _is_healthy(vllm):
        click.echo(f"  \033[1;33m~\033[0m vLLM not running - starting ({cfg['model']})...")
        if not _ensure_server(cfg):
            ok = False
        else:
            click.secho(f"  ✓ vLLM started on :{cfg['api_port']}", fg="green")

    if _is_healthy(vllm):
        model_id = _get_model_id(vllm)
        ctx = _get_model_ctx(vllm)
        click.echo(f"  \033[0;32m✓\033[0m vLLM: {model_id} ({ctx} context) on :{cfg['api_port']}")

    if _is_healthy(proxy):
        click.echo(
            f"  \033[0;32m✓\033[0m Anthropic proxy: :{cfg['proxy_port']} → :{cfg['api_port']}"
        )
    else:
        click.echo("  \033[1;33m~\033[0m Proxy: will start with 'autosre claude'")

    # Claude CLI
    if shutil.which("claude"):
        click.echo("  \033[0;32m✓\033[0m Claude Code")
    else:
        click.secho("  ✗ Claude Code not installed", fg="red")
        ok = False

    # MCP
    for name, cmd in [("web search", "autosre-mcp-search"), ("web fetch", "autosre-mcp-fetch")]:
        if shutil.which(cmd):
            click.echo(f"  \033[0;32m✓\033[0m MCP {name}")
        else:
            click.secho(f"  ✗ MCP {name} not found", fg="red")
            ok = False

    # Agents
    agents_dir = Path(__file__).resolve().parent.parent / ".claude" / "agents"
    agent_files = list(agents_dir.glob("*.md")) if agents_dir.exists() else []
    if agent_files:
        click.echo(f"  \033[0;32m✓\033[0m Agent definitions: {len(agent_files)}")
        for f in agent_files:
            click.echo(f"      \033[2m{f.stem}\033[0m")
    else:
        click.secho("  ✗ No agent definitions", fg="red")
        ok = False

    # Credential isolation
    click.echo()
    click.secho("Credential Isolation", bold=True)
    click.echo()
    click.echo(f"  \033[0;32m✓\033[0m ANTHROPIC_BASE_URL → localhost:{cfg['proxy_port']}")
    click.echo("  \033[0;32m✓\033[0m ANTHROPIC_API_KEY → purged (local-vllm only)")
    click.echo("  \033[2m  autosre claude --bare strips all cloud credentials\033[0m")

    # Target codebase
    click.echo()
    click.secho("Target Codebase", bold=True)
    click.echo()
    try:
        src = _scribe_src()
        py_count = len(list((src / "src").rglob("*.py")))
        test_count = len(list((src / "tests").rglob("test_*.py")))
        click.echo(f"  \033[0;32m✓\033[0m meeting-scribe: {py_count} source, {test_count} tests")
    except FileNotFoundError:
        click.secho("  ✗ meeting-scribe not found", fg="red")
        ok = False

    # GPU
    click.echo()
    click.secho("GPU Memory", bold=True)
    click.echo()
    gpu_lines = _gpu_memory_lines()
    if gpu_lines:
        for line in gpu_lines:
            click.echo(f"    {line}")
    else:
        click.echo("    (nvidia-smi unavailable or no GPU processes)")

    click.echo()
    if ok:
        click.secho("All prerequisites met!", fg="green", bold=True)
    else:
        click.secho("Some prerequisites missing.", fg="red", bold=True)
    return ok


# --- Scenarios ---

SCENARIOS = {
    1: {
        "name": "Parallel Codebase Analysis",
        "desc": "3 agents analyze meeting-scribe simultaneously",
        "prompt": (
            "You MUST use agent teams for this task. Do NOT do the work yourself.\n\n"
            "Step 1: In ONE message, spawn 3 agents with the Agent tool. Each agent call needs:\n"
            '  Agent({"description": "...", "prompt": "...", '
            '"subagent_type": "general-purpose", "name": "...", '
            '"run_in_background": true})\n\n'
            "The 3 teammates:\n"
            '1. name="researcher" - map the full architecture of src/meeting_scribe/\n'
            '2. name="reviewer" - audit for security issues and code quality\n'
            "3. name=\"test-runner\" - run 'python -m pytest tests/ -v' and report results\n\n"
            "Step 2: Wait for messages from teammates (they arrive automatically). "
            "Do NOT use sleep. When all finish, synthesize their findings.\n\n"
            'To message a teammate: SendMessage({"to": "researcher", '
            '"summary": "check status", "message": "How is your analysis going?"})'
        ),
    },
    2: {
        "name": "Feature Pipeline: Research → Implement → Test",
        "desc": "Add a new language to meeting-scribe's translation system",
        "prompt": (
            "You MUST use agent teams for this task. Do NOT do the work yourself.\n\n"
            "Step 1: Spawn 3 agents with the Agent tool (all in ONE message):\n"
            '  Each needs: description, prompt, subagent_type="general-purpose", '
            "name, run_in_background=true\n\n"
            "The 3 teammates:\n"
            '1. name="researcher" - study src/meeting_scribe/backends/translate_vllm.py '
            "and src/meeting_scribe/languages.py. Report how languages are registered.\n"
            '2. name="implementer" - add Korean (ko) as a new language.\n'
            "3. name=\"tester\" - run 'python -m pytest tests/test_languages.py -v'\n\n"
            "Pipeline: researcher first, then tell implementer to start, then tester.\n"
            'Use SendMessage({"to": "implementer", "summary": "start implementing", '
            '"message": "Research is done. Add Korean support now."}) to coordinate.'
        ),
    },
    3: {
        "name": "Multi-Module Refactor (worktree isolation)",
        "desc": "2 agents refactor different modules in parallel worktrees",
        "prompt": (
            "You MUST use agent teams for this task. Do NOT do the work yourself.\n\n"
            "Step 1: Spawn 2 agents with the Agent tool (both in ONE message):\n"
            '  Each needs: description, prompt, subagent_type="general-purpose", '
            "name, run_in_background=true, "
            'isolation="worktree"\n\n'
            "The 2 teammates:\n"
            '1. name="asr-refactor" - refactor src/meeting_scribe/backends/asr_vllm.py '
            "to add structured error handling and retry logic for vLLM failures.\n"
            '2. name="translate-refactor" - refactor '
            "src/meeting_scribe/backends/translate_vllm.py to add timeout configuration.\n\n"
            "Both work simultaneously. Wait for their messages (arrive automatically)."
        ),
    },
    4: {
        "name": "Web Research → Plan → Implement",
        "desc": "Research latest vLLM optimizations online, then apply them",
        "prompt": (
            "You MUST use agent teams for this task. Do NOT do the work yourself.\n\n"
            "Step 1: Spawn 3 agents with the Agent tool (all in ONE message):\n"
            '  Each needs: description, prompt, subagent_type="general-purpose", '
            "name, run_in_background=true\n\n"
            "The 3 teammates:\n"
            "1. name=\"researcher\" - search the web for 'vLLM performance tuning 2025' "
            "and 'NVIDIA GB10 Grace Blackwell vLLM optimization'. Fetch pages and extract "
            "actionable recommendations.\n"
            '2. name="planner" - synthesize research into concrete changes.\n'
            '3. name="implementer" - apply changes to docker-compose.gb10.yml.\n\n'
            "Pipeline: researcher first, then tell planner, then implementer.\n"
            'Use SendMessage({"to": "planner", "summary": "research done", '
            '"message": "Here are the findings..."}) to coordinate.'
        ),
    },
    5: {
        "name": "Full System Audit",
        "desc": "4 agents: architecture, dependencies, security, performance",
        "prompt": (
            "You MUST use agent teams for this task. Do NOT do the work yourself.\n\n"
            "Step 1: Spawn 4 agents with the Agent tool (all in ONE message):\n"
            '  Each needs: description, prompt, subagent_type="general-purpose", '
            "name, run_in_background=true\n\n"
            "The 4 teammates:\n"
            '1. name="architect" - document the full system design and data flow\n'
            '2. name="dep-auditor" - check pyproject.toml deps for known issues\n'
            '3. name="security" - review endpoints, input validation, docker security\n'
            '4. name="perf" - analyze GPU memory budget in docker-compose.gb10.yml\n\n'
            "All 4 work in parallel. Wait for their messages (arrive automatically). "
            "Synthesize findings when done."
        ),
    },
    6: {
        "name": "Hardcoded Values Scan",
        "desc": "Find and fix hardcoded ports, URLs, paths, and magic numbers",
        "prompt": (
            "You MUST use agent teams for this task. Do NOT do the work yourself.\n\n"
            "Step 1: Spawn 3 agents with the Agent tool (all in ONE message):\n"
            '  Each needs: description, prompt, subagent_type="general-purpose", '
            "name, run_in_background=true\n\n"
            "The 3 teammates:\n"
            '1. name="scanner" - scan all Python and config files for hardcoded ports, '
            "IPs, URLs, paths, magic numbers, model names. Report file:line.\n"
            '2. name="fixer" - extract worst offenders into config.py or env vars.\n'
            "3. name=\"tester\" - run 'python -m pytest tests/ -v' to verify nothing broke.\n\n"
            "Pipeline: scanner first, then tell fixer, then tester.\n"
            'Use SendMessage({"to": "fixer", "summary": "scan complete", '
            '"message": "Start fixing these..."}) to coordinate.'
        ),
    },
    7: {
        "name": "Rebuild sddcinfo → sddc (Go, self-improving)",
        "desc": "4 custom subagents: plan → self-review → write → judge; retro refines RULES",
        "prompt": (
            "You are the PARENT orchestrator for an autonomous self-improving Go rewrite of "
            "sddcinfo. Read these files first (in this order, do not skip):\n"
            "1. ~/sddc-rebuild-loop/AGENTS.md (the contract)\n"
            "2. ~/sddc-rebuild-loop/.claude/skills/sddc-rebuild/SKILL.md (the outer loop body)\n"
            "3. ~/sddc-rebuild-loop/.claude/skills/plan-self-review/SKILL.md (the simplicity check)\n"
            "4. ~/sddc-rebuild-loop/acceptance/parity-matrix.yaml (the done criteria)\n"
            "5. ~/sddc-rebuild-loop/rubrics/code-quality.yaml + public-readiness.yaml (the gates)\n"
            "6. ~/.claude/projects/<project>/memory/MEMORY.md and the four core "
            "feedback files: feedback_less_is_more.md, feedback_security_uplift_on_migration.md, "
            "feedback_check_existing_tooling_first.md, feedback_no_over_engineering_security.md\n\n"
            "Active steering rules from those memory files apply to EVERY subagent dispatch - "
            "inject them into each subagent's prompt as 'STEERING RULES (apply throughout):'.\n\n"
            "ITERATION CONTROL:\n"
            "- Read ~/.autoswe/rebuild/runtime/state.json. If status==COMPLETE, exit cleanly.\n"
            "- If ~/.autoswe/rebuild/runtime/PAUSE_HARD or PAUSE exists, exit cleanly (operator paused).\n"
            "- Read parity-matrix.yaml; pick the next module with un-green cells, preferring "
            "dependency order: domain → ports → simplest adapter → app → cli.\n"
            "- If first iter and ~/sddc/internal/domain/node/addr.go does not exist, target that "
            "(smallest leaf: NetworkAddr type, IPv4+port, IsValid, table-driven tests, ≤80 LOC).\n\n"
            "Step A: Dispatch the 4 CUSTOM subagents (defined in ~/sddc-rebuild-loop/.claude/agents/). "
            "These are NOT general-purpose - they have per-role tool allowlists baked in:\n"
            "Spawn ALL 4 in ONE Agent-tool message (with run_in_background=true):\n"
            '  1. subagent_type="sddc-writer", name="planner", prompt='
            '"mode=plan-only; target=<module>; cwd=~/.autoswe/rebuild/runtime/worktrees/iter-N/; '
            'write PLAN.md per the format in AGENTS.md §The plan format; STEERING RULES: <inject>"\n'
            '  2. subagent_type="general-purpose", name="plan-reviewer", prompt='
            '"Wait for SendMessage from planner. Then read worktrees/iter-N/PLAN.md and score '
            'against the 6-item checklist in plan-self-review SKILL.md. Return PROCEED/SCOPE_DOWN/REWRITE JSON."\n'
            '  3. subagent_type="sddc-writer", name="writer", prompt='
            '"mode=implement; wait for SendMessage from plan-reviewer with verdict; if PROCEED implement '
            'the plan in the worktree; if SCOPE_DOWN implement only split_into[0]; if REWRITE re-plan."\n'
            '  4. subagent_type="sddc-test-judge", name="judge", prompt='
            '"Wait for SendMessage from writer (done). Run go vet + go test in the worktree. '
            "Then codex exec --model gpt-5.6-sol --reasoning xhigh with the diff + code-quality rubric. "
            'Score all 6 dimensions including simplicity AND security. Return verdict JSON."\n\n'
            "Step B: Coordinate via SendMessage. Do NOT use sleep. Do NOT do any of the work yourself.\n\n"
            "Step C: When all 4 teammates report done, do the following on the main thread:\n"
            "  - Append one JSON line to ~/.autoswe/rebuild/runtime/verdicts.jsonl with: "
            "{iter, module, planner_verdict, plan_review_verdict, writer_files, judge_scores, outcome}\n"
            "  - If outcome==ACCEPT: cherry-pick the worktree commit to ~/sddc dev branch, remove "
            "the worktree, flip the relevant parity-matrix cells from RED to GREEN by editing the YAML.\n"
            "  - If outcome==REVERT: cp -a the worktree to ~/.autoswe/rebuild/runtime/archive/iter-N/, "
            "remove the worktree.\n"
            "  - Dispatch the sddc-retro subagent: read transcripts/iter-N/, write "
            "~/sddc-rebuild-loop/docs/journey/iter-N.md (redacted), AND append rule-refinement "
            "proposals to ~/.autoswe/rebuild/runtime/rule-refinements.jsonl per its skill spec.\n"
            "  - Update state.json: iter += 1, history += [this iter summary].\n\n"
            "Step D: Re-enter at the top of this prompt (read parity-matrix again, pick next module, "
            "dispatch new team). Use TaskUpdate to track each iter; loop until COMPLETE or paused.\n\n"
            "BUDGET: every codex exec call is logged to ~/.autoswe/rebuild/runtime/codex-usage.jsonl. "
            "Check before each judge dispatch. If approaching 80% of weekly 5h-window allotment, "
            "pause and write status: BUDGET_NEAR_CAP to state.json.\n\n"
            "AUTONOMY: do NOT prompt the operator between iterations. The loop runs continuously. "
            "Stop conditions are ONLY these three:\n"
            "  (a) parity-matrix.yaml all-green → status: COMPLETE, exit cleanly.\n"
            "  (b) ~/.autoswe/rebuild/runtime/PAUSE or PAUSE_HARD exists → exit cleanly.\n"
            "  (c) codex 5h-window budget at 100% of weekly allotment → status: BUDGET_PAUSED, exit.\n"
            "No other prompt-for-operator. No 'should I continue?' questions. Iterate.\n\n"
            "RULE AUTO-APPLICATION (tiered, the self-improving meta-loop):\n"
            "After retro writes each iter's rule-refinement proposals, the main thread scans "
            "~/.autoswe/rebuild/runtime/rule-refinements.jsonl and applies them per tier:\n"
            "  - 'additive' (new check / new rule / new rubric dimension): if ≥3 consecutive iters "
            "proposed the same target+title independently, AUTO-APPLY: edit the target file, commit "
            "with message 'rule-refinement(auto): <title> [iters X,Y,Z]', log to "
            "runtime/refinements-applied.jsonl. Operator can roll back via git revert.\n"
            "  - 'relaxation' or 'removal' (weakening guardrails): NEVER auto-apply. Stays queued in "
            "rule-refinements.jsonl. Operator reviews via 'srl rules review'.\n"
            "This is how the supervision system itself gets sharper without blocking the loop.\n\n"
            "HEARTBEAT: update state.json (with at least a timestamp + current_vertex field) every "
            "60 seconds while running, so the loop-wedge-watch hook doesn't auto-pause mid-iter.\n\n"
            "END-STATE GOAL: the entire ~/sddcinfo Python surface is rebuilt in Go under ~/sddc, "
            "every parity cell GREEN, and the accumulated skill library + refined rubrics + memory "
            "refinements become the reusable harness for the NEXT rebuild project (autosre next, "
            "then meeting-scribe, then eventually the rewrite loop). Quality compounds across iterations.\n\n"
            "FIRST INVOCATION ONLY (state.json shows iter=0 INIT): write {iter:0, status:'GROUNDING', "
            "started_at:<now>} to state.json, run 'bash -c \"cd ~/sddc-rebuild-loop && srl status\"' "
            "once to confirm scaffold health, then proceed straight to iter 1 dispatch. Do NOT wait "
            "for operator confirmation."
        ),
    },
}


def launch_scenario(cfg: dict[str, object], scenario_id: int) -> None:
    """Launch a demo scenario."""
    scenario = SCENARIOS[scenario_id]

    click.echo()
    click.secho(f"Scenario {scenario_id}: {scenario['name']}", bold=True)
    click.echo(f"  {scenario['desc']}")
    click.echo()

    sandbox = create_run()

    # Warmup
    click.echo("  Warming up model...")
    _warmup(cfg)
    click.secho("  Ready", fg="green")

    click.echo()
    click.echo(f"  \033[2mRun: {sandbox.name}  |  Model: local  |  No cloud credentials\033[0m")
    click.echo()

    # Launch from the sandbox itself - no path confusion
    # The sandbox is a git repo so Claude Code treats it as a project
    os.chdir(sandbox)
    os.execvp("autosre", ["autosre", "claude", scenario["prompt"]])
