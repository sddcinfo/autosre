#!/usr/bin/env python3
"""PreToolUse guard: refuse direct edits to deployed code under ``/data/repos``.

``autosre claude`` runs a near-clean session: the bash-guard plugin is disabled
and the monorepo project hooks (which include the sddcinfo ``path_guard``) do not
load, because the session runs outside that project. That leaves an isolated
autosre session able to hand-edit the LIVE deployment under ``/data/repos`` via
either a file-edit tool OR a shell write, creating exactly the source/deploy
drift that froze prod (meeting-scribe + sddc-cli were found hand-patched in
2026-06). This guard is wired DIRECTLY into the per-launch settings
(``autosre/commands/claude.py``), so it loads even when nothing else does, and it
covers BOTH vectors:

* file-edit tools (Write / Edit / MultiEdit / NotebookEdit + cross-agent aliases)
  whose target path resolves inside ``/data/repos``;
* Bash commands that write into ``/data/repos`` (redirection, tee, sed -i, cp,
  mv, rsync, dd, install, truncate, chmod/chown, rm).

Reads and ``git``-based deploys are not touched. Edit the canonical checkout
(``~/sddcinfo/repos/<name>``), commit on dev, and deploy via the verb instead.

Fail-OPEN on a malformed payload or internal error (a bug here must never wedge
every tool call); only a clear ``/data/repos`` write match denies. Override the
whole guard with ``SDDC_DATA_GUARD_FAIL_OPEN=1``.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

_EDIT_TOOLS = {
    "Write",
    "Edit",
    "MultiEdit",
    "NotebookEdit",
    "apply_patch",
    "write_file",
    "replace",
    "create_file",
}
_PATH_KEYS = ("file_path", "notebook_path", "path", "filePath", "absolute_path")
_PROTECTED = "/data/repos"

# A Bash command writes into /data/repos when it names a path there together with
# a mutating construct. Conservative: reads (cat/grep/git/ls) are not matched.
_BASH_WRITE = re.compile(
    r"(>>?\s*/data/repos/"  # redirection into the tree
    r"|/data/repos/\S*\s*<"  # here-doc / read-into (rare, caught defensively)
    r"|\b(?:tee|dd|truncate|install)\b[^\n]*\s/data/repos/"
    r"|\bsed\b[^\n]*(?:-i|--in-place)[^\n]*\s/data/repos/"
    r"|\b(?:cp|mv|rsync|ln|chmod|chown|rm)\b[^\n]*\s/data/repos/)",
)


def _emit(decision: str, reason: str = "") -> int:
    out: dict[str, dict[str, str]] = {
        "hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": decision}
    }
    if reason:
        out["hookSpecificOutput"]["permissionDecisionReason"] = reason
    sys.stdout.write(json.dumps(out))
    return 0


def _deny(target: str) -> int:
    return _emit(
        "deny",
        f"Refusing to edit deployed code under {_PROTECTED}/ (target: {target}).\n\n"
        f"{_PROTECTED} is the LIVE running deployment; editing it directly creates "
        "source/deploy drift. Edit the canonical checkout instead "
        "(~/sddcinfo/repos/<name>/...), commit on dev, then deploy via the verb. "
        "Override only with a deliberate SDDC_DATA_GUARD_FAIL_OPEN=1.",
    )


def _resolve(target: str) -> str | None:
    try:
        return str(Path(target).resolve())
    except OSError:
        return None


def main() -> int:
    if os.environ.get("SDDC_DATA_GUARD_FAIL_OPEN", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }:
        return _emit("allow")
    raw_text = sys.stdin.read()
    try:
        raw = json.loads(raw_text) if raw_text else {}
    except json.JSONDecodeError:
        return _emit("allow")
    if not isinstance(raw, dict):
        return _emit("allow")

    tool = raw.get("tool_name") or raw.get("toolName")
    tin = raw.get("tool_input") or raw.get("toolInput") or {}
    if not isinstance(tin, dict):
        return _emit("allow")
    protected_real = str(Path(_PROTECTED).resolve())

    if tool in _EDIT_TOOLS:
        target = next((str(tin[k]) for k in _PATH_KEYS if isinstance(tin.get(k), str)), None)
        if target:
            resolved = _resolve(target)
            if resolved is not None:
                try:
                    Path(resolved).relative_to(protected_real)
                    return _deny(resolved)
                except ValueError:
                    pass
        return _emit("allow")

    if tool in {"Bash", "Shell", "run_shell_command", "shell"} or (
        tool and "shell" in tool.lower()
    ):
        cmd = tin.get("command") or tin.get("cmd") or tin.get("shell_command") or tin.get("script")
        if isinstance(cmd, str) and _BASH_WRITE.search(cmd):
            return _deny(f"shell write into {_PROTECTED}")
        return _emit("allow")

    return _emit("allow")


if __name__ == "__main__":
    sys.exit(main())
