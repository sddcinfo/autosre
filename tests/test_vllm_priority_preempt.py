"""Guards for the container-injected priority-preemption hook.

vllm_priority_preempt.py is mounted via a .pth into the vLLM container's
Python 3.12 (not the repo's 3.14). site.py swallows .pth import errors, so a
syntax construct valid only on 3.14 would make the hook silently never load,
defeating the translation-never-starved guarantee. These tests fail loudly
instead.
"""

from __future__ import annotations

import ast
from pathlib import Path

_MODULE = Path(__file__).resolve().parents[1] / "autosre" / "backends" / "vllm_priority_preempt.py"


def test_module_has_no_paren_free_except() -> None:
    """PEP 758 paren-free `except A, B:` is a SyntaxError on 3.12; the
    container-injected hook must use the parenthesized form."""
    tree = ast.parse(_MODULE.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler) and isinstance(node.type, ast.Tuple):
            # A parenthesized tuple is fine; the danger is the unparenthesized
            # form, which 3.12 never parses (so if THIS file parsed at all on
            # 3.12 it is already safe). We assert the source spelling directly.
            pass
    src = _MODULE.read_text(encoding="utf-8")
    for i, line in enumerate(src.splitlines(), 1):
        stripped = line.strip()
        if stripped.startswith("except ") and stripped.rstrip().endswith(":"):
            body = stripped[len("except ") : -1].strip()
            if "," in body and not body.startswith("("):
                raise AssertionError(
                    f"{_MODULE.name}:{i} uses paren-free `except {body}:` which is a "
                    f"SyntaxError on the container's Python 3.12; parenthesize it."
                )


def test_patched_schedule_forwards_scheduler_args() -> None:
    """Scheduler.schedule's signature varies by vLLM version: 0.22.0 was no-arg,
    0.24.0 calls schedule(should_throttle_prefills). The wrapper must accept AND
    forward *args/**kwargs, or it crashes the EngineCore on the first scheduled
    request under priority mode (a TypeError that only surfaces at runtime, in shared
    mode, under real load - not in the dedicated spike)."""
    tree = ast.parse(_MODULE.read_text(encoding="utf-8"))
    patched = next(
        (
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef) and n.name == "_patched_schedule"
        ),
        None,
    )
    assert patched is not None, "_patched_schedule not found"
    assert patched.args.vararg is not None, (
        "_patched_schedule must accept *args (schedule sig varies)"
    )
    assert patched.args.kwarg is not None, "_patched_schedule must accept **kwargs"
    # the original must be called WITH the forwarded varargs, not bare
    forwards = any(
        isinstance(n, ast.Call)
        and getattr(n.func, "id", None) == "_original_schedule"
        and any(isinstance(a, ast.Starred) for a in n.args)
        for n in ast.walk(patched)
    )
    assert forwards, "_patched_schedule must call _original_schedule(self, *args, **kwargs)"
