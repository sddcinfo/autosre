"""Pure vLLM serve-command, runtime-env, SM121-fix, and recipe-parity helpers.

These functions are deliberately free of any dependency on ``vllm.py`` and its
test-patched module globals (``SSHRunner``/``save_active_state``/``httpx``), so
they can be exercised and reasoned about in isolation. ``VllmBackend`` delegates
to them.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def build_vllm_serve_cmd(recipe: dict[str, Any], no_turboquant: bool, api_port: int) -> list[str]:
    """Build the vLLM serve command from a recipe."""
    model_id = recipe["model_id"]
    tp = recipe.get("tensor_parallel", 1)
    max_model_len = recipe.get("max_model_len", 131072)
    gpu_mem = recipe.get("gpu_memory_utilization", 0.90)

    kv_dtype = "fp8" if no_turboquant else recipe.get("kv_cache_dtype", "turboquant")

    cmd = [
        "vllm",
        "serve",
        model_id,
        f"--tensor-parallel-size={tp}",
        f"--max-model-len={max_model_len}",
        f"--gpu-memory-utilization={gpu_mem}",
        f"--kv-cache-dtype={kv_dtype}",
        "--host=0.0.0.0",
        f"--port={api_port}",
    ]

    max_seqs = recipe.get("max_num_seqs")
    if max_seqs:
        cmd.append(f"--max-num-seqs={max_seqs}")

    max_batched = recipe.get("max_num_batched_tokens")
    if max_batched:
        cmd.append(f"--max-num-batched-tokens={max_batched}")

    quantization = recipe.get("quantization")
    if quantization:
        cmd.append(f"--quantization={quantization}")

    moe_backend = recipe.get("moe_backend")
    if moe_backend:
        cmd.append(f"--moe-backend={moe_backend}")

    attention = recipe.get("attention_backend")
    if attention:
        cmd.append(f"--attention-backend={attention}")

    chat_template = recipe.get("chat_template")
    if chat_template:
        expanded = str(Path(chat_template).expanduser())
        cmd.append(f"--chat-template={expanded}")

    # Extra args from recipe
    cmd.extend(recipe.get("extra_args", []))

    return cmd


def build_runtime_env(recipe: dict[str, Any]) -> dict[str, str]:
    """Single source of truth for environment variables passed to
    the vLLM container. Both `_start_local` and `_start_solo`
    funnel through here so the customer-facing path (`_start_solo`,
    container `autosre-vllm-head`) can NEVER drift from the local
    dev path (`_start_local`, container `autosre-vllm-local`).

    Pre-2026-04-30, only `_start_local` set the offline + cache
    env vars; `_start_solo` only forwarded `recipe.get("env", {})`.
    That meant the customer GB10 was running without
    `HF_HUB_OFFLINE=1` (containers could hang on cold-boot DNS
    races), without `HF_HUB_CACHE` (models had to be at
    `~/.cache/huggingface/hub`, not `/data/huggingface/hub`),
    AND without `NVIDIA_DISABLE_REQUIRE=1` (driver enforcement
    could refuse to start the container on a host whose driver
    version landed outside vLLM's strict NVIDIA_REQUIRE_CUDA
    envelope). Codifying all of this here closes the gaps and
    keeps the two paths bit-for-bit identical."""
    env: dict[str, str] = {
        # Run fully offline so vLLM never races systemd-resolved
        # at cold boot (otherwise: "Temporary failure in name
        # resolution" until DNS comes up, blowing the boot budget).
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        # Direct the HF library at /data/huggingface - that's where
        # `pull-models` places weights on customer + dev hosts.
        # Without this the library silently defaults to
        # /root/.cache/huggingface/hub and a fresh container
        # crash-loops with `LocalEntryNotFoundError` if the user
        # cache doesn't already have the model.
        "HF_HUB_CACHE": "/data/huggingface/hub",
        # NVIDIA driver-version requirement check - the upstream
        # vllm/vllm-openai image bakes a strict NVIDIA_REQUIRE_CUDA
        # envelope into the container that some legitimate driver
        # versions on GB10 fall outside of. Disabling the check
        # avoids "Container exec failed: NVIDIA driver doesn't
        # match" on hosts that are functionally compatible.
        "NVIDIA_DISABLE_REQUIRE": "1",
    }
    hf_token = os.environ.get("HF_TOKEN", "")
    if hf_token:
        env["HF_TOKEN"] = hf_token
    # Recipe env wins over the defaults so an operator can override
    # any of these per-model if needed.
    env.update(recipe.get("env", {}))
    return env


def _ps_lines_for_node(head_node: Any) -> tuple[list[str], str | None]:
    """Return (`ps -eo cmd` lines, error). Runs ps on ``head_node`` over SSH
    when given, else locally. On failure the error string is non-None and the
    line list is empty."""
    import subprocess

    if head_node is not None:
        from autosre.infra.ssh import SSHRunner

        try:
            result = SSHRunner(head_node).run(["ps", "-eo", "cmd"], timeout=10, check=False)
        except (subprocess.TimeoutExpired, OSError) as exc:
            return [], f"could not run remote `ps` on {head_node.ip}: {exc!s}"
        if result.returncode != 0:
            return [], f"remote `ps` on {head_node.ip} exited {result.returncode}"
        return result.stdout.splitlines(), None

    try:
        ps = subprocess.run(
            ["ps", "-eo", "cmd"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        return [], f"could not run `ps` to inspect live vllm: {exc!s}"
    return ps.stdout.splitlines(), None


def assert_running_vllm_matches_recipe(
    recipe: dict[str, Any],
    api_port: int = 8010,
    head_node: Any = None,
) -> list[str]:
    """Compare the live `vllm serve ...` cmdline to what the recipe
    would have generated. Returns a list of human-readable mismatch
    descriptions (empty if aligned).

    Called from `autosre start` after the vLLM is up so that a
    host running stale flags (older recipe state, manual override)
    emits a WARNING per drift point. Same-shape protection as
    meeting-scribe's `infra.compose.warn_on_recipe_source_drift`.

    ``head_node`` (a ``GB10Node``) routes the ``ps`` probe to the node that
    actually runs vLLM. The solo/cluster start paths launch the container on
    a remote head node over SSH, so a local ``ps`` would inspect the operator
    machine and silently find nothing (returning [] under "vllm may not be up
    yet") - exactly the 2026-04-30 customer-GB10 path this sentinel exists to
    cover. Pass the head node there so the probe runs on the right host;
    ``None`` keeps the local-docker path unchanged.

    Concrete past failure (2026-04-30): customer GB10 was missing
    `--attention-backend=flashinfer` + the cuBLAS hardening env
    vars because they were never in the recipe yaml - only present
    on the local autosre process via uncodified manual overrides.
    Recipe was updated in commit 0bbe204; this check ensures any
    subsequent drift between recipe + live process surfaces in
    logs immediately."""
    import shlex

    mismatches: list[str] = []

    # Find the live vllm serve process for this api_port (on the head node
    # over SSH when remote, else locally).
    ps_lines, ps_err = _ps_lines_for_node(head_node)
    if ps_err is not None:
        return [ps_err]

    live_cmd: list[str] | None = None
    for line in ps_lines:
        if (
            "vllm" in line
            and "serve" in line
            and recipe.get("model_id", "") in line
            and (f"--port={api_port}" in line or f"--port {api_port}" in line)
        ):
            live_cmd = shlex.split(line)
            break
    if live_cmd is None:
        # Not an error - vllm may not be up yet on this codepath.
        return []

    live: dict[str, str] = {}
    i = 0
    while i < len(live_cmd):
        tok = live_cmd[i]
        if tok.startswith("--"):
            name = tok.lstrip("-")
            if "=" in name:
                key, _, val = name.partition("=")
                live[key] = val
                i += 1
                continue
            if i + 1 < len(live_cmd) and not live_cmd[i + 1].startswith("--"):
                live[name] = live_cmd[i + 1]
                i += 2
                continue
            live[name] = ""
        i += 1

    check_pairs: list[tuple[str, str, object]] = [
        ("max-model-len", str(recipe.get("max_model_len", "")), recipe.get("max_model_len")),
        (
            "gpu-memory-utilization",
            str(recipe.get("gpu_memory_utilization", "")),
            recipe.get("gpu_memory_utilization"),
        ),
        ("max-num-seqs", str(recipe.get("max_num_seqs", "")), recipe.get("max_num_seqs")),
        (
            "max-num-batched-tokens",
            str(recipe.get("max_num_batched_tokens", "")),
            recipe.get("max_num_batched_tokens"),
        ),
        ("quantization", str(recipe.get("quantization", "")), recipe.get("quantization")),
        (
            "attention-backend",
            str(recipe.get("attention_backend", "")),
            recipe.get("attention_backend"),
        ),
    ]
    for live_key, expected_str, expected_val in check_pairs:
        # Absent OR empty means "recipe does not specify this flag", matching
        # build_vllm_serve_cmd which only emits a flag for a truthy value. An
        # empty quantization (NVFP4 auto-detect) is aligned with a live pod that
        # has no --quantization flag, not a drift.
        if expected_val is None or expected_val == "":
            continue
        actual = live.get(live_key)
        if actual is None:
            mismatches.append(
                f"missing live flag --{live_key}={expected_str} (recipe specifies it)"
            )
            continue
        try:
            if float(actual) != float(expected_str):
                mismatches.append(f"--{live_key}: live={actual} recipe={expected_str}")
        except TypeError, ValueError:
            if actual != expected_str:
                mismatches.append(f"--{live_key}: live={actual} recipe={expected_str}")

    # Extra args - every flag in extra_args must appear on the cmdline.
    for arg in recipe.get("extra_args", []) or []:
        arg_name = arg.split("=", 1)[0].lstrip("-")
        if arg_name not in live:
            mismatches.append(f"missing live extra_arg {arg}")

    return mismatches
