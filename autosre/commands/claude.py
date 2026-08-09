"""``autosre claude`` command."""

from __future__ import annotations

import os
import shutil
import sys
import time
from pathlib import Path

import click

import autosre.cli as _cli
from autosre.backends import BackendType
from autosre.claude_version import require_claude_version

# Per-launch temp files leak because execvpe replaces this process before any
# cleanup can run; GC anything older than this on the next launch.
_LAUNCH_FILE_TTL_S = 86400


def _gc_stale_launch_files(tmp_root: Path) -> None:
    """Best-effort removal of prior launches' per-launch temp files.

    ``autosre claude`` writes ``autosre-{mcp,settings}-<uuid>.json`` then
    execs into ``claude``, so it can never delete its own files. Sweeping
    stale ones (older than ``_LAUNCH_FILE_TTL_S``) on the way in bounds the
    accumulation. Never raises: a GC failure must not block a launch.
    """
    now = time.time()
    for pattern in ("autosre-mcp-*.json", "autosre-settings-*.json"):
        for stale in tmp_root.glob(pattern):
            try:
                if now - stale.stat().st_mtime > _LAUNCH_FILE_TTL_S:
                    stale.unlink()
            except OSError:
                continue


def _seed_claude_onboarding(cwd: Path) -> None:
    """Seed the launching user's ``~/.claude.json`` so Claude Code drops straight
    into the session instead of prompting.

    Claude Code 2.1.x records workspace trust + first-run onboarding in
    ``~/.claude.json`` (NOT the per-project ``projects/<slug>/`` marker files the
    older releases used). A fresh operator account (e.g. ``delladmin`` on an
    appliance) therefore hits the "Is this a project you trust?" dialog and the
    theme picker, and never reaches the prompt. We pre-accept trust + project
    onboarding for ``cwd`` and complete the global first-run bits (onboarding,
    theme, the ``local-vllm`` API-key approval) so any user goes straight in.

    Best-effort and idempotent: only writes when something actually changes, and
    never raises (a config-seed failure must not block the launch).
    """
    import json

    cfg_path = Path.home() / ".claude.json"
    try:
        cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    except OSError, ValueError:
        cfg = {}
    if not isinstance(cfg, dict):
        cfg = {}

    dirty = False
    # Global first-run state (suppresses the onboarding + theme picker).
    if not cfg.get("hasCompletedOnboarding"):
        cfg["hasCompletedOnboarding"] = True
        dirty = True
    if not cfg.get("theme"):
        cfg["theme"] = "dark"
        dirty = True
    # The proxy ignores the key, but Claude Code still prompts to approve an
    # unrecognized ANTHROPIC_API_KEY; pre-approve the local sentinel.
    api = cfg.get("customApiKeyResponses")
    if not isinstance(api, dict):
        api = {}
        cfg["customApiKeyResponses"] = api
    approved = api.get("approved")
    if not isinstance(approved, list):
        approved = []
        api["approved"] = approved
    if "local-vllm" not in approved:
        approved.append("local-vllm")
        dirty = True

    # Per-project workspace trust + onboarding for the launch dir.
    projects = cfg.get("projects")
    if not isinstance(projects, dict):
        projects = {}
        cfg["projects"] = projects
    entry = projects.get(str(cwd))
    if not isinstance(entry, dict):
        entry = {}
        projects[str(cwd)] = entry
    if not entry.get("hasTrustDialogAccepted") or not entry.get("hasCompletedProjectOnboarding"):
        entry["hasTrustDialogAccepted"] = True
        entry["hasCompletedProjectOnboarding"] = True
        dirty = True

    if not dirty:
        return
    try:
        tmp = cfg_path.with_suffix(".json.autosre-tmp")
        tmp.write_text(json.dumps(cfg, indent=2))
        tmp.replace(cfg_path)
    except OSError:
        pass


@click.command(context_settings={"ignore_unknown_options": True})
@click.option("--auto-start", is_flag=True, help="Auto-start server if not running")
@click.option(
    "--headless",
    is_flag=True,
    help="Non-interactive --print mode: run the prompt to completion, stream tool "
    "calls, then EXIT (vs the interactive TUI, which idles at a prompt after the "
    "turn). Required for unattended loops like autoswe, whose wrapper waits for "
    "claude to exit before respawning.",
)
@click.argument("prompt", nargs=-1, type=click.UNPROCESSED)
def claude(auto_start: bool, headless: bool, prompt: tuple[str, ...]) -> None:
    """Launch Claude Code against the k3s vLLM.

    Verifies the vLLM is healthy (scaling it up with --auto-start), purges cloud
    credentials, sets local-only credentials pointing at the proxy pod, seeds
    ~/.claude.json so the session starts without trust/onboarding prompts, and
    execs claude with the local --model.

    Any extra arguments are passed through as the initial prompt.
    """
    # k3s-only: the proxy + vLLM are pods. We never start a host process - just
    # ensure the vLLM is up (scaling it from 0 with --auto-start) and connect.
    b = _cli.get_backend(BackendType.VLLM)
    model_key = b.default_model

    if not b.is_healthy():
        if auto_start:
            from autosre import k3s_lifecycle as k3l

            click.echo("vLLM not running, starting...")
            ok, msg = k3l.ensure_vllm_up()
            if not ok:
                click.secho(f"ERROR: {msg}", fg="red")
                sys.exit(1)
            if not b.is_healthy():
                click.secho("ERROR: vLLM/proxy still not responding", fg="red")
                sys.exit(1)
        else:
            click.secho("ERROR: vLLM not running. Run 'autosre start' first.", fg="red")
            click.echo("Or use: autosre claude --auto-start")
            sys.exit(1)

    # PURGE all cloud credentials - enforce 100% local execution
    env = os.environ.copy()
    for key in [
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_BASE_URL",
        "ANTHROPIC_MODEL",
        "ANTHROPIC_SMALL_FAST_MODEL",
        "ANTHROPIC_LARGE_MODEL",
        "CLAUDE_CODE_ATTRIBUTION_HEADER",
        # Block OAuth/keychain fallback
        "CLAUDE_CODE_USE_OAUTH",
        "CLAUDE_CODE_API_KEY",
    ]:
        env.pop(key, None)

    # SET local-only credentials - ALL traffic goes to localhost proxy
    env.update(b.get_claude_env())
    env["ANTHROPIC_API_KEY"] = "local-vllm"

    # Seed ~/.claude.json so the session starts without the workspace-trust
    # dialog or first-run onboarding, for any launching user (the appliance
    # operator delladmin, not only a developer login).
    import uuid

    cwd = Path.cwd().resolve()
    _seed_claude_onboarding(cwd)

    model_arg = b.get_claude_model_arg(model_key)

    env["AUTOSRE_RUN_ID"] = env.get("AUTOSRE_RUN_ID") or str(uuid.uuid4())

    # Force ALL model usage to local - no cloud fallback for subagents/teams
    env["ANTHROPIC_MODEL"] = model_arg
    env["ANTHROPIC_DEFAULT_HAIKU_MODEL"] = model_arg
    env["ANTHROPIC_DEFAULT_SONNET_MODEL"] = model_arg
    env["ANTHROPIC_DEFAULT_OPUS_MODEL"] = model_arg
    env["CLAUDE_CODE_SUBAGENT_MODEL"] = model_arg
    # Deprecated but still checked by some code paths
    env["ANTHROPIC_SMALL_FAST_MODEL"] = model_arg

    # Truthful display name. Claude Code rejects non-registry model ids for
    # --model, so model_arg must stay a claude-* label and the /workflows tree
    # (+ /model picker, statusline) would otherwise show a misleading "Opus 4.6"
    # for every agent even though inference is local Qwen. The ANTHROPIC_DEFAULT_
    # *_MODEL_NAME vars set a friendly display name for each default model slot -
    # the slots our agents route through - so the UI reflects the real backend.
    model_display = f"{model_key} (local)"
    env["ANTHROPIC_DEFAULT_HAIKU_MODEL_NAME"] = model_display
    env["ANTHROPIC_DEFAULT_SONNET_MODEL_NAME"] = model_display
    env["ANTHROPIC_DEFAULT_OPUS_MODEL_NAME"] = model_display

    # Plan review stays 100% local in offline mode: force the plan-review-loop
    # plugin to the local qwen, with NO interactive picker and no cloud
    # backends. (The local qwen drives this session and can't reliably render
    # the picker's AskUserQuestion anyway, so a forced local chain is both the
    # correct "keep it local" behavior and the reliable one.) LOCAL_URL points
    # the plugin's local provider at the pinned coding-vLLM; CHAIN=local makes
    # the hook skip the picker and review against it directly.
    from autosre.config import K3S_VLLM_URL
    from autosre.models import OVERRIDE_IDS

    env["CLAUDE_PLAN_REVIEW_LOCAL_URL"] = K3S_VLLM_URL
    env["CLAUDE_PLAN_REVIEW_CHAIN"] = "local"

    if not shutil.which("claude"):
        click.secho("ERROR: 'claude' command not found", fg="red")
        click.echo("Install Claude Code: npm install -g @anthropic-ai/claude-code")
        sys.exit(1)

    try:
        require_claude_version()
    except RuntimeError as e:
        click.secho(f"ERROR: {e}", fg="red")
        sys.exit(1)

    click.echo()
    click.secho(
        f"─── Local LLM: {model_key} @ {env['ANTHROPIC_BASE_URL']} ───",
        fg="cyan",
        dim=True,
    )
    click.echo()

    # Wire up local MCP servers for web search/fetch.
    # Unique filenames per launch (keyed on AUTOSRE_RUN_ID) so concurrent
    # `autosre claude` sessions don't clobber each other's config files.
    import json as _json
    import tempfile

    launch_id = env["AUTOSRE_RUN_ID"]
    tmp_root = Path(tempfile.gettempdir())

    # execvpe replaces this process at the end, so we can never clean up our
    # own per-launch temp files. Best-effort GC of prior launches' leftovers
    # (older than a day) on the way in bounds the accumulation instead.
    _gc_stale_launch_files(tmp_root)

    # Resolve the autosre-mcp-* helper scripts to absolute paths next to the
    # running interpreter. They are console scripts installed alongside the
    # autosre entry point; a bare name only resolves if that bin dir is on the
    # launching user's PATH, which is true for a developer's mise shims but NOT for
    # the delladmin appliance operator (whose PATH carries only the
    # ~/.local/bin/autosre symlink, not the venv bin). Absolute paths make the
    # MCP servers launch for any user.
    _bin = Path(sys.executable).parent

    def _mcp_cmd(name: str) -> str:
        cand = _bin / name
        if cand.exists():
            return str(cand)
        return shutil.which(name) or name

    mcp_config = {
        "mcpServers": {
            "autosre-fetch": {"command": _mcp_cmd("autosre-mcp-fetch")},
            "autosre-search": {"command": _mcp_cmd("autosre-mcp-search")},
            "autosre-capabilities": {"command": _mcp_cmd("autosre-mcp-capabilities")},
            "autosre-browser": {"command": _mcp_cmd("autosre-mcp-browser")},
        },
    }
    mcp_file = tmp_root / f"autosre-mcp-{launch_id}.json"
    mcp_file.write_text(_json.dumps(mcp_config))

    # Build permissive settings for local sandbox (no permission prompts)
    # env block is inherited by teammates spawned via --settings
    local_settings: dict[str, object] = {
        "permissions": {
            "allow": [
                "Bash(*)",
                "Read",
                "Write",
                "Edit",
                "Glob",
                "Grep",
                "Agent",
                "SendMessage",
                "TaskCreate",
                "TaskUpdate",
                "TaskGet",
                "TaskList",
                "TaskStop",
                "mcp__autosre-search__web_search",
                "mcp__autosre-fetch__web_fetch",
                "mcp__autosre-capabilities__list_modules",
                "mcp__autosre-capabilities__search_commands",
                "mcp__autosre-capabilities__get_command",
                "mcp__autosre-browser__browser_render_markdown",
                "mcp__autosre-browser__browser_screenshot",
                "mcp__autosre-browser__browser_pdf",
                "mcp__autosre-browser__browser_search",
                "mcp__autosre-browser__browser_session_open",
                "mcp__autosre-browser__browser_snapshot",
                "mcp__autosre-browser__browser_act",
                "mcp__autosre-browser__browser_session_list_tabs",
                "mcp__autosre-browser__browser_session_close",
                "mcp__autosre-browser__browser_prune_recordings",
            ],
        },
        "model": model_arg,
        "modelOverrides": dict.fromkeys(OVERRIDE_IDS, model_arg),
        "availableModels": [model_arg],
        "env": {
            "ANTHROPIC_BASE_URL": b.get_claude_env()["ANTHROPIC_BASE_URL"],
            "ANTHROPIC_API_KEY": "local-vllm",
            "ANTHROPIC_MODEL": model_arg,
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": model_arg,
            "ANTHROPIC_DEFAULT_SONNET_MODEL": model_arg,
            "ANTHROPIC_DEFAULT_OPUS_MODEL": model_arg,
            "ANTHROPIC_DEFAULT_HAIKU_MODEL_NAME": model_display,
            "ANTHROPIC_DEFAULT_SONNET_MODEL_NAME": model_display,
            "ANTHROPIC_DEFAULT_OPUS_MODEL_NAME": model_display,
            "CLAUDE_CODE_SUBAGENT_MODEL": model_arg,
            # Plan-review-loop: 100% local. LOCAL_URL points the local provider
            # at the pinned coding-vLLM; CHAIN=local forces a qwen-only review
            # with no interactive picker (offline mode never reviews via cloud).
            "CLAUDE_PLAN_REVIEW_LOCAL_URL": K3S_VLLM_URL,
            "CLAUDE_PLAN_REVIEW_CHAIN": "local",
        },
    }

    # Offline mode runs an otherwise clean Claude Code session. Each
    # bradlay/claude-code-recipes plugin is set to ``False`` EXPLICITLY (not
    # just omitted) because the per-launch settings file merges by key with
    # ``~/.claude/settings.json`` and any project ``.claude/settings.json`` -
    # an absent key lets a lower-precedence ``true`` fall through and the
    # plugin runs anyway. The one EXCEPTION is plan-review-loop: we WANT plan
    # review on for autosre, defaulting to the local qwen (see the
    # CLAUDE_PLAN_REVIEW_* env above). Interactive sessions get the picker
    # (qwen default, cloud backends still selectable); headless forces the
    # local chain so an autonomous turn never blocks on an interactive prompt.
    # The empty ``hooks`` block below still wins for inline user/project hooks;
    # plugin-provided hooks load from the enabled plugin itself.
    local_settings["enabledPlugins"] = {
        "bash-guard@claude-code-recipes": False,
        "posttooluse-bash-audit@claude-code-recipes": False,
        "branch-warn@claude-code-recipes": False,
        "stop-session-check@claude-code-recipes": False,
        "precompact-context-keeper@claude-code-recipes": False,
        "subagent-context-injector@claude-code-recipes": False,
        "plan-review-loop@claude-code-recipes": True,
    }
    # NOT an empty hooks block. An isolated offline session would otherwise have
    # NO guard against hand-editing the LIVE /data/repos deployment: the monorepo
    # project path_guard does not load outside that project, and the bash-guard
    # plugin is disabled above. That gap let prod meeting-scribe + sddc-cli get
    # hand-patched in 2026-06 (source/deploy drift that froze deploys). Wire the
    # self-contained data_guard (shipped in this package, so no monorepo path is
    # needed) so even this near-clean session refuses Edit/Write/Bash writes into
    # /data/repos. Override with SDDC_DATA_GUARD_FAIL_OPEN=1 for a deliberate
    # deploy. Other guards stay off (this is the one invariant worth keeping).
    _data_guard = Path(__file__).resolve().parents[1] / "hooks" / "data_guard.py"
    local_settings["hooks"] = {
        "PreToolUse": [
            {
                "matcher": "Write|Edit|MultiEdit|NotebookEdit|Bash",
                "hooks": [{"type": "command", "command": f'"{sys.executable}" "{_data_guard}"'}],
            }
        ]
    }

    settings_file = tmp_root / f"autosre-settings-{launch_id}.json"
    settings_file.write_text(_json.dumps(local_settings))

    # System prompt for local LLM optimization
    system_prompt = (
        "You are running on a local vLLM server with continuous batching. "
        "Make parallel tool calls whenever possible for performance.\n\n"
        "CRITICAL: The codebase is in the CURRENT WORKING DIRECTORY. "
        "NEVER cd to any other directory. Use relative paths only.\n\n"
        "RULES:\n"
        "1. Make multiple tool calls in a SINGLE response when independent.\n"
        "2. Read multiple files at once, not one at a time.\n"
        "3. Run multiple Bash commands simultaneously when independent.\n"
        "4. When spawning agents, launch ALL in ONE message.\n"
        "5. Use RELATIVE paths only. NEVER use cd or absolute paths.\n"
        "6. NEVER use sleep. Messages from teammates arrive automatically.\n\n"
        "=== AGENT TOOL SCHEMAS ===\n\n"
        "There is a single implicit team. There is NO team-creation call: spawning an\n"
        "Agent with a name makes that agent addressable, and teammates can spawn their\n"
        "own teammates.\n\n"
        "Agent - spawn a teammate. Give it a name so you can message it:\n"
        "  PARAMETERS: {description: string, prompt: string, subagent_type: string,\n"
        "    name: string (teammate display name, also the SendMessage target),\n"
        "    run_in_background: boolean (agents run in the background by default)}\n"
        '  EXAMPLE: Agent({"description": "Review code", "prompt": "Review src/ for bugs",\n'
        '    "subagent_type": "general-purpose", "name": "reviewer"})\n\n'
        "SendMessage - communicate with teammates:\n"
        "  PARAMETERS: {to: string (REQUIRED), summary: string (REQUIRED), message: string (REQUIRED)}\n"
        "  ALL THREE fields are MANDATORY. Omitting any field causes an error.\n"
        '  The "to" field MUST be the bare Agent name like "reviewer".\n'
        '  NEVER use "@reviewer" or any prefix.\n'
        '  EXAMPLE: SendMessage({"to": "reviewer", "summary": "check progress",\n'
        '    "message": "What have you found so far?"})\n\n'
        "TaskStop - stop a spawned agent that is no longer needed.\n\n"
        "=== COMMON MISTAKES TO AVOID ===\n"
        '- SendMessage REQUIRES "summary" field - omitting it causes an error\n'
        '- SendMessage "to" must be the bare Agent name - no @ prefix, no team/ prefix\n'
        "- Do NOT use sleep to wait for teammates - messages arrive automatically\n"
        '- Do NOT broadcast to "*" before any named teammate is spawned\n'
    )

    cmd = [
        "claude",
        f"--settings={settings_file}",
        f"--model={model_arg}",
        f"--mcp-config={mcp_file}",
        f"--append-system-prompt={system_prompt}",
        "--dangerously-skip-permissions",
    ]
    # Headless: --print runs the turn to completion and EXITS; --verbose streams
    # each tool call so the tmux pane keeps full step-by-step visibility (the
    # interactive /workflows tree is TUI-only, but --verbose preserves the trace).
    if headless:
        cmd += ["--print", "--verbose"]
    if prompt:
        cmd.append(" ".join(prompt))

    # Execute claude (interactive TUI, or headless --print when --headless).
    os.execvpe("claude", cmd, env)
