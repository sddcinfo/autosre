"""``autosre mcp`` commands."""

from __future__ import annotations

import shutil
import subprocess
import sys

import click


@click.group()
def mcp() -> None:
    """Manage MCP servers for web research."""
    pass


def _add_mcp_server(name: str, command: list[str], env: dict[str, str] | None = None) -> bool:
    """Add an MCP server via claude mcp add. Returns True on success."""
    cmd = ["claude", "mcp", "add", "-s", "user", name]
    if env:
        for key, value in env.items():
            cmd.extend(["-e", f"{key}={value}"])
    cmd.append("--")
    cmd.extend(command)

    result = subprocess.run(cmd, capture_output=True, text=True)
    return result.returncode == 0


def _remove_mcp_server(name: str) -> bool:
    """Remove an MCP server via claude mcp remove. Returns True on success."""
    result = subprocess.run(["claude", "mcp", "remove", name], capture_output=True, text=True)
    return result.returncode == 0


@mcp.command("setup")
@click.option("--brave-api-key", envvar="BRAVE_API_KEY", default=None, help="Also add Brave Search")
def mcp_setup(brave_api_key: str | None) -> None:
    """Set up local web research MCP servers for Claude Code.

    Installs local-only web fetch and search servers (no API keys needed).
    Uses curl_cffi for browser TLS fingerprint impersonation and DuckDuckGo
    for search. Optionally adds Brave Search if --brave-api-key is provided.
    """
    if not shutil.which("claude"):
        click.secho("ERROR: 'claude' CLI not found", fg="red")
        click.echo("Install: npm install -g @anthropic-ai/claude-code")
        sys.exit(1)

    for entry_point in ["autosre-mcp-fetch", "autosre-mcp-search", "autosre-mcp-browser"]:
        if not shutil.which(entry_point):
            click.secho(f"ERROR: '{entry_point}' not found on PATH", fg="red")
            click.echo("Reinstall: pip install -e '.[dev]' or pip install autosre")
            sys.exit(1)

    errors = []

    click.echo("Adding local web fetch MCP server...")
    if _add_mcp_server("autosre-fetch", ["autosre-mcp-fetch"]):
        click.secho("  autosre-fetch: added", fg="green")
    else:
        click.secho("  autosre-fetch: failed", fg="red")
        errors.append("autosre-fetch")

    click.echo("Adding local web search MCP server...")
    if _add_mcp_server("autosre-search", ["autosre-mcp-search"]):
        click.secho("  autosre-search: added", fg="green")
    else:
        click.secho("  autosre-search: failed", fg="red")
        errors.append("autosre-search")

    click.echo("Adding local browser MCP server...")
    if _add_mcp_server("autosre-browser", ["autosre-mcp-browser"]):
        click.secho("  autosre-browser: added", fg="green")
    else:
        click.secho("  autosre-browser: failed", fg="red")
        errors.append("autosre-browser")

    # Optional: add Brave Search alongside local servers
    if brave_api_key:
        if not shutil.which("npx"):
            click.secho("  brave-search: skipped (npx not found)", fg="yellow")
        else:
            click.echo("Adding Brave Search MCP server...")
            if _add_mcp_server(
                "brave-search",
                ["npx", "-y", "@anthropic-ai/mcp-server-brave-search"],
                env={"BRAVE_API_KEY": brave_api_key},
            ):
                click.secho("  brave-search: added", fg="green")
            else:
                click.secho("  brave-search: failed", fg="red")
                errors.append("brave-search")

    # Deny built-in web tools that don't work locally
    from autosre.mcp_servers.settings import (
        deny_builtin_web_tools,
        load_claude_settings,
        save_claude_settings,
    )

    settings = load_claude_settings()
    settings = deny_builtin_web_tools(settings)
    save_claude_settings(settings)
    click.echo("Denied built-in WebFetch/WebSearch (they require Anthropic cloud)")

    if errors:
        click.secho(f"\nFailed to add: {', '.join(errors)}", fg="red")
        sys.exit(1)

    click.echo()
    click.secho("MCP setup complete! Local web research ready.", fg="green")


@mcp.command("status")
def mcp_status() -> None:
    """Check MCP server status."""
    if not shutil.which("claude"):
        click.secho("ERROR: 'claude' CLI not found", fg="red")
        sys.exit(1)

    result = subprocess.run(["claude", "mcp", "list"], capture_output=True, text=True)
    if result.returncode != 0:
        click.echo("Could not list MCP servers")
        return

    output = result.stdout

    servers = {
        "autosre-fetch": "Local web fetch (curl_cffi + markdownify)",
        "autosre-search": "Local web search (DuckDuckGo)",
        "autosre-browser": "Local browser tools (browserless/chromium)",
        "brave-search": "Brave Search (API key required)",
    }
    for name, desc in servers.items():
        if name in output:
            click.secho(f"  {name}: configured - {desc}", fg="green")
        else:
            click.echo(f"  {name}: not configured")

    from autosre.mcp_servers.settings import load_claude_settings

    settings = load_claude_settings()
    permissions = settings.get("permissions", {})
    deny = permissions.get("deny", []) if isinstance(permissions, dict) else []
    if isinstance(deny, list) and "WebSearch" in deny and "WebFetch" in deny:
        click.secho("  Built-in WebFetch/WebSearch: denied (correct for local)", fg="green")
    else:
        click.secho(
            "  Built-in WebFetch/WebSearch: not denied (run 'autosre mcp setup')", fg="yellow"
        )

    if output.strip():
        click.echo()
        click.echo(output)


@mcp.command("remove")
def mcp_remove() -> None:
    """Remove local MCP servers and restore built-in web tools."""
    if not shutil.which("claude"):
        click.secho("ERROR: 'claude' CLI not found", fg="red")
        sys.exit(1)

    for name in ["autosre-fetch", "autosre-search", "autosre-browser"]:
        if _remove_mcp_server(name):
            click.secho(f"  {name}: removed", fg="green")
        else:
            click.echo(f"  {name}: not found or already removed")

    from autosre.mcp_servers.settings import (
        allow_builtin_web_tools,
        load_claude_settings,
        save_claude_settings,
    )

    settings = load_claude_settings()
    settings = allow_builtin_web_tools(settings)
    save_claude_settings(settings)
    click.echo("Restored built-in WebFetch/WebSearch in Claude Code settings")
    click.secho("\nMCP servers removed.", fg="green")
