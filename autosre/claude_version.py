"""Claude Code CLI version preflight.

Shared by ``autosre claude`` (``autosre/commands/claude.py``) and
``SwarmLauncher.launch`` (``autosre/swarm/launcher.py``). Lives in its own
module rather than in ``commands/claude.py`` because that module imports
``autosre.cli`` at module level, and ``autosre.swarm`` imports ``launcher``
at module level too - a launcher-side import of ``commands.claude`` would
round-trip back through ``cli.py``'s command registration.
"""

from __future__ import annotations

import re
import subprocess

MIN_CLAUDE_VERSION = (2, 1, 178)

_VERSION_RE = re.compile(r"(\d+)\.(\d+)\.(\d+)")


def require_claude_version(minimum: tuple[int, int, int] = MIN_CLAUDE_VERSION) -> None:
    """Raise ``RuntimeError`` if the installed Claude Code CLI predates
    implicit agent teams.

    Claude Code 2.1.178 removed TeamCreate/TeamDelete in favor of one
    implicit team per session, addressable via ``Agent(name=...)``. An older
    CLI rejects the tool names this launcher now injects, so this check
    fails at the door instead of confusingly deep inside a session.
    """
    try:
        result = subprocess.run(
            ["claude", "--version"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        msg = f"Could not run 'claude --version': {exc}"
        raise RuntimeError(msg) from exc

    output = f"{result.stdout}{result.stderr}"
    match = _VERSION_RE.search(output)
    if not match:
        msg = f"Could not parse Claude Code version from: {output.strip()!r}"
        raise RuntimeError(msg)

    found = (int(match.group(1)), int(match.group(2)), int(match.group(3)))
    if found < minimum:
        found_str = ".".join(str(part) for part in found)
        min_str = ".".join(str(part) for part in minimum)
        msg = f"Claude Code >= {min_str} required for implicit agent teams; found {found_str}"
        raise RuntimeError(msg)
