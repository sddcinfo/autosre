"""Claude model labels autosre advertises to Claude Code.

Single source of truth for the ``claude-*`` id strings autosre uses. Bump a
value here when Anthropic ships a new model and every call site follows.

Inference always runs locally (Qwen on the box). These strings are only the
labels Claude Code validates ``--model`` against, plus the ids the offline
``autosre claude`` session pins to the local backend in its override map.
"""

from __future__ import annotations

# Sonnet-tier label the anthropic proxy advertises. Operator directive
# 2026-05-23: advertise Sonnet, not Opus. Bumped 4.6 -> 5 on 2026-07-01.
SONNET = "claude-sonnet-5"

# Opus-tier default for swarm launches, the eval judge, and the
# ``--anthropic-model`` CLI defaults. ``[1m]`` selects the 1M-context variant.
# Bumped 4.6 -> 4.8 on 2026-07-01 (always track the latest Opus).
OPUS = "claude-opus-4-8"
OPUS_1M = f"{OPUS}[1m]"

# Every Claude id the offline session pins to the local backend. Claude Code
# may resolve a model slot to any of these depending on its build, so keep
# prior-generation ids here alongside the current ones.
OVERRIDE_IDS: tuple[str, ...] = (
    OPUS,
    SONNET,
    # prior-generation ids still recognized by older Claude Code builds
    "claude-opus-4-7",
    "claude-opus-4-6",
    "claude-sonnet-4-6",
    "claude-haiku-4-5-20251001",
    "claude-sonnet-4-5-20241022",
)
