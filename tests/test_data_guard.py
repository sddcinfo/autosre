"""The /data edit-protection guard wired into `autosre claude`'s isolated session.

It denies file-edit tools and shell writes targeting the LIVE /data/repos
deployment, while leaving reads and the canonical checkout alone.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

_GUARD = Path(__file__).resolve().parents[1] / "autosre" / "hooks" / "data_guard.py"


def _run(payload: dict, env_extra: dict | None = None) -> dict:
    import os

    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    proc = subprocess.run(
        [sys.executable, str(_GUARD)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        env=env,
    )
    return json.loads(proc.stdout)


def _decision(out: dict) -> str:
    return out.get("hookSpecificOutput", {}).get("permissionDecision", "")


def test_denies_edit_into_data_repos() -> None:
    out = _run(
        {"tool_name": "Edit", "tool_input": {"file_path": "/data/repos/meetingscribe/src/x.py"}}
    )
    assert _decision(out) == "deny"


def test_allows_edit_in_canonical_checkout() -> None:
    out = _run(
        {"tool_name": "Edit", "tool_input": {"file_path": "/home/user/sddcinfo/repos/x/y.py"}}
    )
    assert _decision(out) == "allow"


def test_denies_shell_write_into_data_repos() -> None:
    for cmd in (
        "sed -i s/a/b/ /data/repos/sddc-cli/src/x.py",
        "echo hi > /data/repos/meetingscribe/x.py",
        "cp /tmp/x.py /data/repos/sddc-cli/src/x.py",
        "tee /data/repos/x <<<hi",
    ):
        out = _run({"tool_name": "Bash", "tool_input": {"command": cmd}})
        assert _decision(out) == "deny", f"should deny: {cmd}"


def test_allows_shell_read_of_data_repos() -> None:
    for cmd in (
        "cat /data/repos/meetingscribe/src/x.py",
        "git -C /data/repos/sddc-cli status",
        "ls /data/repos",
    ):
        out = _run({"tool_name": "Bash", "tool_input": {"command": cmd}})
        assert _decision(out) == "allow", f"should allow read: {cmd}"


def test_fail_open_env_allows_data_edit() -> None:
    out = _run(
        {"tool_name": "Edit", "tool_input": {"file_path": "/data/repos/x/y.py"}},
        env_extra={"SDDC_DATA_GUARD_FAIL_OPEN": "1"},
    )
    assert _decision(out) == "allow"


def test_non_edit_non_bash_tool_allowed() -> None:
    out = _run({"tool_name": "Read", "tool_input": {"file_path": "/data/repos/x/y.py"}})
    assert _decision(out) == "allow"
