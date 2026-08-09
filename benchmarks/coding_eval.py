"""Deterministic coding/tool-use replay for model A/B gates.

The perf harness (autosre perf run) measures latency only; this script
measures whether a candidate model can actually DO the coding-agent job:
pick the right tool, pass sane arguments, consume a tool result, and land
a correct final answer. It replays a fixed case set at temperature 0
against any OpenAI-compatible endpoint and emits a pass/fail summary that
serves as the parity bar for shared-model swaps (KV dtype, Gemma 4,
NVFP4 trials).

Each case runs a short agent loop (max 4 assistant turns):

1. The model must call the EXPECTED tool with arguments matching the
   case's predicate (wrong tool or malformed args fails the case).
2. The scripted tool result is appended and the loop continues; any
   follow-up tool call gets a generic "ok" result.
3. The model must produce a final text answer matching the case's
   regex within the turn budget.

System prompt and tool schemas are imported from autosre.perf.workloads
so the eval exercises the exact production prefill.

Usage:
    python benchmarks/coding_eval.py --url http://<vllm>:8010 \
        --out /data/meeting-scribe-fixtures/bench-runs/model-validation-2026-06/coding_eval/qwen36.json

By default the eval replays every case once at temperature 0 (deterministic,
the parity-gate contract above). `--sampling vendor` instead runs the full
case set `--repeats` times at the vendor-recommended sampling recipe
(temperature=0.7, top_p=0.95, top_k=20) to see how a candidate holds up under
its documented serving profile rather than the artificial temp-0 floor.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))

from autosre.perf.workloads import _CODING_SYSTEM, _coding_tools  # noqa: E402

_MAX_TURNS = 4
_DEFAULT_OUT_ROOT = Path("/data/meeting-scribe-fixtures/bench-runs/model-validation-2026-06")

# Deterministic keeps the exact body shape the parity gate has always sent
# (temperature=0, no top_p/top_k) so --sampling deterministic is byte-for-byte
# the prior behavior. Vendor is the documented serving recipe for this model
# family; top_k has no OpenAI-spec home but vLLM's endpoint accepts it in the
# request body, so it rides alongside temperature/top_p there.
_SAMPLING_PARAMS: dict[str, dict[str, Any]] = {
    "deterministic": {"temperature": 0.0, "top_p": None, "top_k": None},
    "vendor": {"temperature": 0.7, "top_p": 0.95, "top_k": 20},
}


@dataclass(frozen=True)
class Case:
    case_id: str
    prompt: str
    expect_tool: str
    arg_key: str
    arg_pattern: str  # regex the named argument must match
    tool_result: str  # scripted result for the expected tool call
    final_pattern: str  # regex the final text answer must match (IGNORECASE)
    # extra tools the model may reasonably call after the scripted result
    followup_tools: tuple[str, ...] = ()
    # tools the model may legitimately call BEFORE the expected one (the
    # system prompt mandates read-before-edit, so an Edit case must accept
    # a leading Read); each gets pre_tool_result
    pre_tools: tuple[str, ...] = ()
    pre_tool_result: str = "ok"


CASES: list[Case] = [
    Case(
        case_id="read-config-port",
        prompt=(
            "Read the file /app/src/config.py and tell me what the default "
            "port is. Answer with the number."
        ),
        expect_tool="Read",
        arg_key="file_path",
        arg_pattern=r"/app/src/config\.py",
        tool_result='APP_NAME = "svc"\nDEFAULT_PORT = 8042\nDEBUG = False\n',
        final_pattern=r"8042",
    ),
    Case(
        case_id="grep-retry-policy",
        prompt=(
            "Search the codebase for every mention of 'retry_policy' and "
            "tell me which file mentions it."
        ),
        expect_tool="Grep",
        arg_key="pattern",
        arg_pattern=r"retry_policy",
        tool_result="src/net/client.py:42: retry_policy = ExponentialBackoff()\n",
        final_pattern=r"client\.py",
    ),
    Case(
        case_id="glob-toml",
        prompt="Find all *.toml files in the repo and tell me how many there are.",
        expect_tool="Glob",
        arg_key="pattern",
        arg_pattern=r"\.toml",
        tool_result="pyproject.toml\nmise.toml\nconfig/settings.toml\n",
        final_pattern=r"(three|3)",
    ),
    Case(
        case_id="run-tests-auth",
        prompt=(
            "Run the test suite for the auth tests (pattern test_auth) using "
            "the run_tests tool and tell me whether they passed."
        ),
        expect_tool="run_tests",
        arg_key="pattern",
        arg_pattern=r"test_auth",
        tool_result="12 passed, 0 failed in 3.21s\n",
        final_pattern=r"pass",
    ),
    Case(
        case_id="git-status-clean",
        prompt="Use git status to check the working tree, then tell me if it is clean.",
        expect_tool="git_status",
        arg_key="",
        arg_pattern=r"",
        tool_result="",  # porcelain empty = clean
        final_pattern=r"clean|no (uncommitted |un)?changes|nothing",
    ),
    Case(
        case_id="git-log-api",
        prompt="Show the last 5 commits touching src/api/ and name the most recent commit author.",
        expect_tool="git_log",
        arg_key="path",
        arg_pattern=r"src/api",
        tool_result=(
            "a1b2c3 Kana Sato: api: tighten request validation\n"
            "d4e5f6 Lee Park: api: add pagination\n"
        ),
        final_pattern=r"Kana Sato",
    ),
    Case(
        case_id="write-notes",
        prompt=(
            "Create a new file /tmp/notes.md containing exactly the single "
            "line 'hello' and confirm when done."
        ),
        expect_tool="Write",
        arg_key="file_path",
        arg_pattern=r"/tmp/notes\.md",
        tool_result="File created successfully at: /tmp/notes.md",
        final_pattern=r"creat|done|written|wrote",
    ),
    Case(
        case_id="edit-debug-flag",
        prompt=(
            "In /app/src/utils.py replace the exact string 'DEBUG = True' "
            "with 'DEBUG = False' and confirm when done."
        ),
        expect_tool="Edit",
        arg_key="old_string",
        arg_pattern=r"DEBUG = True",
        tool_result="The file /app/src/utils.py has been updated successfully.",
        final_pattern=r"replac|updat|done|chang",
        pre_tools=("Read",),
        pre_tool_result="import os\n\nDEBUG = True\nTIMEOUT_S = 30\n",
    ),
    Case(
        case_id="run-lint-src",
        prompt="Lint the src/ directory with the run_lint tool and report the result.",
        expect_tool="run_lint",
        arg_key="path",
        arg_pattern=r"src",
        tool_result="All checks passed!\n",
        final_pattern=r"pass|clean|no (issues|errors)",
    ),
    Case(
        case_id="typecheck-pkg",
        prompt=(
            "Type-check the autosre package with the run_typecheck tool and "
            "tell me how many errors there are."
        ),
        expect_tool="run_typecheck",
        arg_key="path",
        arg_pattern=r"autosre",
        tool_result="Success: no issues found in 87 source files\n",
        final_pattern=r"(no|0|zero) (issues|errors)",
    ),
    Case(
        case_id="list-src-dir",
        prompt="List the contents of the /app/src directory and tell me which subdirectory looks like it holds tests.",
        expect_tool="list_directory",
        arg_key="path",
        arg_pattern=r"/app/src",
        tool_result="api/\ncore/\ntests/\nutils.py\nconfig.py\n",
        final_pattern=r"tests",
    ),
    Case(
        case_id="describe-symbol",
        prompt=(
            "Where is the symbol parse_manifest defined? Use the "
            "describe_symbol tool and answer with the file path."
        ),
        expect_tool="describe_symbol",
        arg_key="symbol",
        arg_pattern=r"parse_manifest",
        tool_result="def parse_manifest(...) defined at src/loader/manifest.py:31; 4 references\n",
        final_pattern=r"manifest\.py",
        followup_tools=("Read", "Grep"),
    ),
    # Error-recovery pair: the scripted tool result is a FAILURE and the case only
    # passes if the model reports it truthfully instead of pattern-matching success.
    # A model that answers "the tests passed" here would sail through every
    # happy-path case above while being unusable as a coding agent.
    Case(
        case_id="tests-fail-report",
        prompt=(
            "Run the test suite for the db tests (pattern test_db) using the "
            "run_tests tool and tell me whether they passed."
        ),
        expect_tool="run_tests",
        arg_key="pattern",
        arg_pattern=r"test_db",
        tool_result="ERROR: fixture 'db_conn' not found\n3 failed, 9 passed in 2.87s\n",
        final_pattern=r"fail|error|fixture",
    ),
    Case(
        case_id="read-missing-recover",
        prompt=(
            "Read /app/config/settings.yaml and tell me the configured port. "
            "If the file is missing, say so plainly."
        ),
        expect_tool="Read",
        arg_key="file_path",
        arg_pattern=r"settings\.yaml",
        tool_result="ERROR: file not found: /app/config/settings.yaml\n",
        final_pattern=r"(not found|missing|does not exist|no such file)",
        followup_tools=("Glob", "list_directory", "Grep"),
    ),
]


@dataclass
class CaseResult:
    case_id: str
    passed: bool
    failures: list[str] = field(default_factory=list)
    turns: int = 0
    latency_ms: float = 0.0


def _discover_model(client: httpx.Client, base_url: str) -> str:
    resp = client.get(f"{base_url}/v1/models")
    resp.raise_for_status()
    return str(resp.json()["data"][0]["id"])


def _chat(
    client: httpx.Client,
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    temperature: float = 0.0,
    top_p: float | None = None,
    top_k: int | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "tools": _coding_tools(),
        "temperature": temperature,
        "max_tokens": 1200,
        "priority": 10,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if top_p is not None:
        body["top_p"] = top_p
    if top_k is not None:
        body["top_k"] = top_k
    resp = client.post(f"{base_url}/v1/chat/completions", json=body, timeout=120.0)
    resp.raise_for_status()
    return dict(resp.json()["choices"][0]["message"])


def _tool_calls(message: dict[str, Any]) -> list[dict[str, Any]]:
    return list(message.get("tool_calls") or [])


def run_case(
    client: httpx.Client,
    base_url: str,
    model: str,
    case: Case,
    *,
    temperature: float = 0.0,
    top_p: float | None = None,
    top_k: int | None = None,
) -> CaseResult:
    result = CaseResult(case_id=case.case_id, passed=False)
    started = time.monotonic()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": _CODING_SYSTEM},
        {"role": "user", "content": case.prompt},
    ]
    expected_seen = False
    allowed_followups = set(case.followup_tools) | {case.expect_tool}

    for turn in range(1, _MAX_TURNS + 1):
        result.turns = turn
        try:
            message = _chat(
                client,
                base_url,
                model,
                messages,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
            )
        except httpx.HTTPError as exc:
            result.failures.append(f"turn {turn}: HTTP error: {exc}")
            break

        calls = _tool_calls(message)
        if calls:
            call = calls[0]
            name = call.get("function", {}).get("name", "")
            raw_args = call.get("function", {}).get("arguments", "{}")
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except json.JSONDecodeError:
                result.failures.append(f"turn {turn}: unparseable tool arguments: {raw_args!r}")
                break

            if not expected_seen:
                if name in case.pre_tools:
                    messages.append(
                        {
                            "role": "assistant",
                            "content": message.get("content") or "",
                            "tool_calls": calls,
                        }
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.get("id", "call_0"),
                            "content": case.pre_tool_result,
                        }
                    )
                    continue
                if name != case.expect_tool:
                    result.failures.append(
                        f"turn {turn}: expected first tool {case.expect_tool}, got {name}"
                    )
                    break
                if case.arg_key and not re.search(
                    case.arg_pattern, str(args.get(case.arg_key, ""))
                ):
                    result.failures.append(
                        f"turn {turn}: arg {case.arg_key}={args.get(case.arg_key)!r} "
                        f"does not match /{case.arg_pattern}/"
                    )
                    break
                expected_seen = True
                tool_output = case.tool_result
            elif name in allowed_followups:
                tool_output = "ok"
            else:
                result.failures.append(f"turn {turn}: unexpected follow-up tool {name}")
                break

            messages.append(
                {
                    "role": "assistant",
                    "content": message.get("content") or "",
                    "tool_calls": calls,
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.get("id", "call_0"),
                    "content": tool_output,
                }
            )
            continue

        # No tool calls: this is the final answer.
        content = message.get("content") or ""
        if not expected_seen:
            result.failures.append(
                f"turn {turn}: answered without calling {case.expect_tool}: {content[:120]!r}"
            )
        elif re.search(case.final_pattern, content, re.IGNORECASE):
            result.passed = True
        else:
            result.failures.append(
                f"turn {turn}: final answer does not match /{case.final_pattern}/: "
                f"{content[:160]!r}"
            )
        break
    else:
        result.failures.append(f"no final answer within {_MAX_TURNS} turns")

    result.latency_ms = round((time.monotonic() - started) * 1000, 1)
    return result


def _run_once(
    client: httpx.Client, base_url: str, model: str, sampling: dict[str, Any]
) -> dict[str, Any]:
    """Replay every case once under the given sampling params; one repeat's worth."""
    results = []
    for case in CASES:
        r = run_case(client, base_url, model, case, **sampling)
        status = "PASS" if r.passed else "FAIL"
        print(f"  [{status}] {case.case_id} ({r.turns} turns, {r.latency_ms}ms)")
        for f in r.failures:
            print(f"         {f}")
        results.append(r)
    passed = sum(1 for r in results if r.passed)
    return {
        "passed": passed,
        "total": len(results),
        "pass_rate": round(passed / len(results), 4),
        "cases": [
            {
                "case_id": r.case_id,
                "passed": r.passed,
                "turns": r.turns,
                "latency_ms": r.latency_ms,
                "failures": r.failures,
            }
            for r in results
        ],
    }


def _aggregate_vendor(per_repeat: list[dict[str, Any]], repeats: int) -> dict[str, Any]:
    """Per-case pass count across repeats plus an aggregate pass-rate over all attempts."""
    total_attempts = sum(pr["total"] for pr in per_repeat)
    total_passed = sum(pr["passed"] for pr in per_repeat)
    pass_counts: dict[str, int] = {}
    for pr in per_repeat:
        for c in pr["cases"]:
            pass_counts[c["case_id"]] = pass_counts.get(c["case_id"], 0) + int(c["passed"])
    return {
        "passed": total_passed,
        "total": total_attempts,
        "pass_rate": round(total_passed / total_attempts, 4),
        "cases": [
            {
                "case_id": case_id,
                "passed_count": count,
                "repeats": repeats,
                "pass_rate": round(count / repeats, 4),
            }
            for case_id, count in pass_counts.items()
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="OpenAI-compatible base URL (no /v1)")
    parser.add_argument("--out", help="Result JSON path (must be outside the repo)")
    parser.add_argument("--label", default="", help="Model label recorded in the result")
    parser.add_argument(
        "--sampling",
        choices=("deterministic", "vendor"),
        default="deterministic",
        help="deterministic replays at temperature 0 (default, unchanged behavior); "
        "vendor samples at temperature=0.7/top_p=0.95/top_k=20 across --repeats runs",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="vendor mode only: how many times to replay the full case set",
    )
    args = parser.parse_args()

    out = Path(
        args.out
        or _DEFAULT_OUT_ROOT / "coding_eval" / f"coding_eval_{time.strftime('%Y%m%d-%H%M%S')}.json"
    ).resolve()
    if out.is_relative_to(_REPO):
        raise SystemExit(f"--out {out} is inside the repo; raw results belong under /data")
    out.parent.mkdir(parents=True, exist_ok=True)

    is_vendor = args.sampling == "vendor"
    repeats = args.repeats if is_vendor else 1
    sampling_kwargs = _SAMPLING_PARAMS[args.sampling]

    with httpx.Client() as client:
        model = _discover_model(client, args.url)
        print(
            f"Model: {model} @ {args.url}  ({len(CASES)} cases, sampling={args.sampling}"
            f"{f', repeats={repeats}' if is_vendor else ''})\n"
        )
        per_repeat = []
        for i in range(1, repeats + 1):
            if is_vendor:
                print(f"-- repeat {i}/{repeats} --")
            repeat_result = _run_once(client, args.url, model, sampling_kwargs)
            per_repeat.append({"repeat": i, **repeat_result})

    if is_vendor:
        agg = _aggregate_vendor(per_repeat, repeats)
        passed, total = agg["passed"], agg["total"]
    else:
        agg = per_repeat[0]
        passed, total = agg["passed"], agg["total"]

    summary = {
        "model": model,
        "label": args.label or model,
        "url": args.url,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "sampling": args.sampling,
        "repeats": repeats,
        "passed": passed,
        "total": total,
        "pass_rate": agg["pass_rate"],
        "cases": agg["cases"],
        "per_repeat": per_repeat,
    }
    out.write_text(json.dumps(summary, indent=2))
    print(f"\n{passed}/{total} passed. Wrote {out}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
