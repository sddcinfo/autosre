"""Tiny lenient-JSON cleaner used as fallback A in findings extraction.

This is intentionally NOT a JSON5 parser. It is a small amount of
surgical string work that handles the three common failure modes we see
when agents emit "almost-valid" JSON:

1. Markdown code fences around the document (```json ... ```).
2. ``//`` line comments and ``/* ... */`` block comments.
3. Trailing commas before ``}`` / ``]``.

Valid documents are never cleaned: ``loads``/``try_loads`` attempt a
strict ``json.loads`` first, so string values containing ``//``, ``/*``
or ``,}`` survive untouched. The repair passes themselves are
string-literal-aware, so they never mutate content inside a quoted JSON
string either. Anything else is left alone and the standard
``json.loads`` pass decides. No new runtime dependency.
"""

from __future__ import annotations

import json
import re
from typing import Any

_FENCE_OPEN = re.compile(r"^\s*```(?:json|json5|jsonc)?\s*\n", re.IGNORECASE)
_FENCE_CLOSE = re.compile(r"\n\s*```\s*$")


def _skip_string(text: str, i: int, out: list[str]) -> int:
    """Copy the string literal starting at ``text[i]`` (a ``\"``) to ``out``.

    Returns the index just past the closing quote (or end of text).
    Backslash escapes are honored so an escaped quote does not end the
    literal.
    """
    n = len(text)
    out.append(text[i])
    i += 1
    while i < n:
        c = text[i]
        out.append(c)
        if c == "\\" and i + 1 < n:
            out.append(text[i + 1])
            i += 2
            continue
        i += 1
        if c == '"':
            break
    return i


def _strip_comments(text: str) -> str:
    """Remove ``//`` and ``/* ... */`` comments OUTSIDE string literals."""
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == '"':
            i = _skip_string(text, i, out)
            continue
        if c == "/" and text[i + 1 : i + 2] == "/":
            while i < n and text[i] != "\n":
                i += 1
            continue
        if c == "/" and text[i + 1 : i + 2] == "*":
            end = text.find("*/", i + 2)
            i = n if end == -1 else end + 2
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _strip_trailing_commas(text: str) -> str:
    """Remove commas directly before ``}``/``]``, OUTSIDE string literals."""
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == '"':
            i = _skip_string(text, i, out)
            continue
        if c == ",":
            j = i + 1
            while j < n and text[j] in " \t\r\n":
                j += 1
            if j < n and text[j] in "}]":
                i += 1
                continue
        out.append(c)
        i += 1
    return "".join(out)


def clean(text: str) -> str:
    """Return a cleaned-up version of ``text`` more likely to parse as JSON."""
    text = text.strip()
    text = _FENCE_OPEN.sub("", text)
    text = _FENCE_CLOSE.sub("", text)
    text = _strip_comments(text)
    text = _strip_trailing_commas(text)
    return text.strip()


def loads(text: str) -> Any:
    """Parse ``text``, applying the cleaner only when strict parsing fails.

    A document that already parses is returned as-is - the repair passes
    never get the chance to corrupt valid string values. Raises
    ``json.JSONDecodeError`` on failure, same as ``json.loads``, so
    callers can catch the standard exception.
    """
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return json.loads(clean(text))


def try_loads(text: str) -> Any | None:
    """Same as :func:`loads` but returns ``None`` on failure instead of raising."""
    try:
        return loads(text)
    except json.JSONDecodeError:
        return None
