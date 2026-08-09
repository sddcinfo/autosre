"""``autosre codex`` command."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import click

import autosre.cli as _cli
from autosre.backends import BackendType
from autosre.config import get_codex_url as _get_codex_url

_CODEX_MCP_CANDIDATES: tuple[tuple[str, str], ...] = (
    ("autosre-fetch", "autosre-mcp-fetch"),
    ("autosre-search", "autosre-mcp-search"),
    ("autosre-capabilities", "autosre-mcp-capabilities"),
    ("autosre-browser", "autosre-mcp-browser"),
)


def _build_codex_config_toml(
    *,
    model_id: str,
    base_url: str,
    mcp_servers: list[tuple[str, str]] | None = None,
) -> str:
    """Build the per-launch Codex ``config.toml`` content.

    Kept as a pure function so tests can assert the exact TOML output
    without invoking the launcher. The shape is deliberately minimal:
    no ``[projects.*]`` trust block (Codex prompts on first launch
    normally - see plan-review P0 from review iteration 1) and no
    ``[sandbox_workspace_write]`` network override.

    ``mcp_servers`` is a list of ``(name, command)`` tuples. Only servers
    whose command is on ``PATH`` should be passed in - Codex hard-fails
    its MCP startup when a configured server's executable is missing.
    ``features.hooks = false`` disables both user-level and project-level
    hook loading so the offline session stays clean even when running
    inside a repo that ships a ``.codex/hooks.json``.
    """
    servers = _CODEX_MCP_CANDIDATES if mcp_servers is None else tuple(mcp_servers)
    mcp_blocks = "\n".join(
        f'[mcp_servers.{name}]\ncommand = "{command}"\n' for name, command in servers
    )
    return f"""\
model = "{model_id}"
model_provider = "autosre_local"
approval_policy = "on-request"
sandbox_mode = "workspace-write"

[history]
persistence = "none"

[features]
hooks = false

[model_providers.autosre_local]
name = "autosre-vllm-local (via codex proxy)"
base_url = "{base_url}"
env_key = "OPENAI_API_KEY"
wire_api = "responses"

{mcp_blocks}"""


@click.command(context_settings={"ignore_unknown_options": True})
@click.option("--auto-start", is_flag=True, help="Auto-start server if not running")
@click.option("--model", "model_key_arg", default=None, help="Recipe key (default: active)")
@click.argument("codex_args", nargs=-1, type=click.UNPROCESSED)
def codex(
    auto_start: bool,
    model_key_arg: str | None,
    codex_args: tuple[str, ...],
) -> None:
    """Launch Codex CLI against the local vLLM via the Responses proxy.

    Mirrors ``autosre claude`` but for Codex CLI. Writes a per-launch
    isolated ``CODEX_HOME`` under ``/tmp`` and removes it on exit, so
    the user's real ``~/.codex/`` (typically configured for cloud
    models) is never touched.

    Extra positional args are forwarded to ``codex``.
    """
    import tempfile
    import uuid

    b = _cli.get_backend(BackendType.VLLM)
    from autosre.backends.vllm import VllmBackend

    if not isinstance(b, VllmBackend):
        click.secho("ERROR: backend resolution returned a non-vLLM instance", fg="red")
        sys.exit(1)

    if not b.is_healthy():
        if auto_start:
            from autosre import k3s_lifecycle as k3l

            click.echo("vLLM not running, starting...")
            ok, msg = k3l.ensure_vllm_up()
            if not ok:
                click.secho(f"ERROR: {msg}", fg="red")
                sys.exit(1)
        else:
            click.secho("ERROR: vLLM not running. Run 'autosre start' first.", fg="red")
            click.echo("Or use: autosre codex --auto-start")
            sys.exit(1)

    # The Codex Responses-API proxy is the autosre-codex-proxy k3s pod
    # (config.get_codex_url()); nothing to start on the host.
    model_key = model_key_arg or b.default_model
    model_id = b.get_model_id(model_key)

    if not shutil.which("codex"):
        click.secho("ERROR: 'codex' command not found", fg="red")
        click.echo("Install Codex CLI: npm install -g @openai/codex")
        sys.exit(1)

    # Isolated CODEX_HOME - never touches ~/.codex
    run_id = os.environ.get("AUTOSRE_RUN_ID") or str(uuid.uuid4())
    codex_home = Path(tempfile.gettempdir()) / f"autosre-codex-{run_id}"
    codex_home.mkdir(parents=True, exist_ok=True)

    base_url = f"{_get_codex_url(b.get_codex_proxy_port())}/v1"

    # Resolve the autosre-mcp-* console scripts to absolute paths next to the
    # running interpreter (a bare name only resolves on PATH, which the delladmin
    # appliance operator does not carry for the venv bin).
    _bin = Path(sys.executable).parent

    def _resolve(command: str) -> str | None:
        cand = _bin / command
        if cand.exists():
            return str(cand)
        return shutil.which(command)

    available_mcp = [
        (name, resolved)
        for name, command in _CODEX_MCP_CANDIDATES
        if (resolved := _resolve(command))
    ]
    if missing := [command for _, command in _CODEX_MCP_CANDIDATES if not _resolve(command)]:
        click.secho(
            f"  skipping unavailable MCP servers: {', '.join(missing)}",
            fg="yellow",
            dim=True,
        )
    (codex_home / "config.toml").write_text(
        _build_codex_config_toml(model_id=model_id, base_url=base_url, mcp_servers=available_mcp)
    )

    env = os.environ.copy()
    # Strip cloud OpenAI vars so that Codex can't drift to api.openai.com
    for k in ("OPENAI_BASE_URL", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID"):
        env.pop(k, None)
    env["CODEX_HOME"] = str(codex_home)
    env["OPENAI_API_KEY"] = "local-vllm"
    env["AUTOSRE_RUN_ID"] = run_id

    click.echo()
    click.secho(
        f"─── Local LLM: {model_id.split('/')[-1]} via codex proxy :{b.get_codex_proxy_port()} ───",
        fg="cyan",
        dim=True,
    )
    click.echo()

    cmd = ["codex", *codex_args]
    try:
        rc = subprocess.run(cmd, env=env, check=False).returncode
    finally:
        shutil.rmtree(codex_home, ignore_errors=True)
    sys.exit(rc)
