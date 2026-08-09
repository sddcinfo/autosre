"""Surface-invariant guard for safe file break-downs.

Captures a deep snapshot of a package's externally observable surface so a
refactor that only moves code can be proven to change nothing:

- public symbols importable from each module path (kind, signature, qualname,
  constant values, and the public attribute/method surface of classes);
- the full Click command tree with each command's structured parameter metadata
  and the group ``context_settings`` that affect parsing;
- a normalized ``--help`` rendering kept as a human-review artifact only (it is
  brittle across Click / Python / terminal width and is never a pass/fail gate).

The structured snapshot is the hard gate. ``diff`` returns the list of structural
deltas; an empty list means the surface is unchanged. ``tests/test_breakdown_surface.py``
drives ``snapshot``/``diff`` against a committed baseline so the check runs in the
repo's own venv and CI.

``TARGETS`` is the only repo-specific part; vendoring this file into another repo
means editing that dict.
"""

from __future__ import annotations

import importlib
import inspect
import io
import json
from typing import Any

# Repo-specific surface to lock. Edit this when vendoring into another repo.
TARGETS: dict[str, Any] = {
    "modules": ["autosre.cli", "autosre.backends.vllm", "autosre.tui"],
    "click_groups": [("autosre.cli", "cli")],
}

_SIMPLE = (str, int, float, bool, type(None))


def _stable_value(obj: Any) -> Any:
    """A deterministic, JSON-safe rendering of a constant's value."""
    if isinstance(obj, _SIMPLE):
        return obj
    if isinstance(obj, (list, tuple)):
        return [_stable_value(x) for x in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted(repr(x) for x in obj)
    if isinstance(obj, dict):
        return {str(k): _stable_value(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    return f"<repr:{type(obj).__name__}:{repr(obj)[:120]}>"


def _kind(obj: Any) -> str:
    if inspect.isclass(obj):
        return "class"
    # Click objects expose a name and are callable; record them distinctly.
    cls = type(obj).__name__
    if cls in ("Group", "Command"):
        return f"click.{cls}"
    if inspect.isfunction(obj) or inspect.isbuiltin(obj) or inspect.ismethod(obj):
        return "callable"
    if callable(obj):
        return "callable"
    return "constant"


def _signature(obj: Any) -> str | None:
    try:
        return str(inspect.signature(obj))
    except TypeError, ValueError:
        return None


def _class_surface(cls: type) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in sorted(n for n in dir(cls) if not n.startswith("_")):
        try:
            attr = inspect.getattr_static(cls, name)
        except AttributeError:
            continue
        if isinstance(attr, (staticmethod, classmethod)):
            out[name] = {"kind": "method", "signature": _signature(getattr(cls, name))}
        elif callable(attr):
            out[name] = {"kind": "method", "signature": _signature(attr)}
        elif isinstance(attr, (property,)):
            out[name] = {"kind": "property"}
        elif isinstance(attr, _SIMPLE + (tuple, frozenset, list, dict)):
            out[name] = {"kind": "classvar", "value": _stable_value(attr)}
        else:
            out[name] = {"kind": "classvar", "value": f"<{type(attr).__name__}>"}
    return out


def _module_symbols(modname: str) -> dict[str, Any]:
    mod = importlib.import_module(modname)
    explicit = getattr(mod, "__all__", None)
    pkg_root = modname.split(".")[0]
    names = explicit or [n for n in dir(mod) if not n.startswith("_")]
    out: dict[str, Any] = {}
    for name in sorted(set(names)):
        try:
            obj = getattr(mod, name)
        except AttributeError:
            continue
        if inspect.ismodule(obj):
            continue  # imported modules are not part of this module's API
        kind = _kind(obj)
        # Without an explicit __all__, dir() also returns re-exported stdlib /
        # third-party symbols. Their introspected surface drifts across Python
        # versions (e.g. Path.copy/move, new in 3.14) and would make the baseline
        # version-fragile, so exclude foreign-defined CLASSES and FUNCTIONS
        # (whose surface/signature we introspect). Do NOT apply this to instances:
        # getattr(instance, "__module__") resolves through the instance's CLASS,
        # so a package-defined constant that happens to be a click Command,
        # pathlib.Path, or compiled regex would report a foreign module and be
        # wrongly dropped. Instances are captured by value (constant) or
        # structurally (click), both version-stable, so keep them. An explicit
        # __all__ is an intentional public surface and is honored verbatim.
        if explicit is None and kind in ("class", "callable"):
            owner = getattr(obj, "__module__", None)
            if owner is not None and owner != pkg_root and not owner.startswith(pkg_root + "."):
                continue
        entry: dict[str, Any] = {"kind": kind, "qualname": getattr(obj, "__qualname__", None)}
        if kind == "class":
            entry["attrs"] = _class_surface(obj)
        elif kind == "constant":
            entry["value"] = _stable_value(obj)
        else:  # callable / click object
            entry["signature"] = _signature(obj)
        out[name] = entry
    return out


def _param_meta(param: Any) -> dict[str, Any]:
    import click

    meta: dict[str, Any] = {
        "name": param.name,
        "param_kind": param.param_type_name,  # "option" | "argument"
        "type": getattr(param.type, "name", type(param.type).__name__),
        "required": bool(param.required),
        "nargs": param.nargs,
        "default": repr(param.default),
    }
    if isinstance(param, click.Option):
        meta["opts"] = list(param.opts)
        meta["secondary_opts"] = list(param.secondary_opts)
        meta["is_flag"] = bool(param.is_flag)
        meta["multiple"] = bool(param.multiple)
        meta["envvar"] = param.envvar
    return meta


def _ctx_settings(cmd: Any) -> dict[str, Any]:
    cs = cmd.context_settings or {}
    keys = (
        "ignore_unknown_options",
        "allow_extra_args",
        "allow_interspersed_args",
        "help_option_names",
    )
    return {k: cs[k] for k in keys if k in cs}


def _click_node(cmd: Any) -> dict[str, Any]:
    import click

    node: dict[str, Any] = {
        "type": type(cmd).__name__,
        "params": [_param_meta(p) for p in cmd.params],
        "context_settings": _ctx_settings(cmd),
    }
    if isinstance(cmd, click.Group):
        node["commands"] = {name: _click_node(sub) for name, sub in sorted(cmd.commands.items())}
    return node


def _normalized_help(cmd: Any, prog: str) -> str:
    import click

    ctx = click.Context(cmd, info_name=prog, terminal_width=80, max_content_width=80)
    return cmd.get_help(ctx)


def _help_artifacts(modname: str, attr: str) -> dict[str, str]:
    import click

    root = getattr(importlib.import_module(modname), attr)
    out: dict[str, str] = {}

    def walk(cmd: Any, path: list[str]) -> None:
        prog = " ".join(path) or attr
        out[prog] = _normalized_help(cmd, prog)
        if isinstance(cmd, click.Group):
            for name, sub in sorted(cmd.commands.items()):
                walk(sub, [*path, name])

    walk(root, [attr])
    return out


def snapshot() -> dict[str, Any]:
    """Capture the full structured surface plus review-only help artifacts."""
    snap: dict[str, Any] = {"modules": {}, "click": {}, "help": {}}
    for modname in TARGETS["modules"]:
        snap["modules"][modname] = _module_symbols(modname)
    for modname, attr in TARGETS["click_groups"]:
        key = f"{modname}:{attr}"
        snap["click"][key] = _click_node(getattr(importlib.import_module(modname), attr))
        snap["help"][key] = _help_artifacts(modname, attr)
    return snap


def _walk_diff(path: str, a: Any, b: Any, out: list[str]) -> None:
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a:
                out.append(f"+ {path}.{k}")
            elif k not in b:
                out.append(f"- {path}.{k}")
            else:
                _walk_diff(f"{path}.{k}", a[k], b[k], out)
    elif isinstance(a, list) and isinstance(b, list):
        if a != b:
            out.append(f"~ {path} (list {a!r} != {b!r})")
    elif a != b:
        out.append(f"~ {path} ({a!r} != {b!r})")


def diff(baseline: dict[str, Any], current: dict[str, Any]) -> list[str]:
    """Structural deltas over the HARD gate (modules + click). Help is excluded."""
    out: list[str] = []
    _walk_diff("modules", baseline.get("modules", {}), current.get("modules", {}), out)
    _walk_diff("click", baseline.get("click", {}), current.get("click", {}), out)
    return out


def help_diff(baseline: dict[str, Any], current: dict[str, Any]) -> list[str]:
    """Review-only: which command help blocks changed (never a pass/fail gate)."""
    out: list[str] = []
    b, c = baseline.get("help", {}), current.get("help", {})
    for key in sorted(set(b) | set(c)):
        for prog in sorted(set(b.get(key, {})) | set(c.get(key, {}))):
            if b.get(key, {}).get(prog) != c.get(key, {}).get(prog):
                out.append(f"{key} :: {prog}")
    return out


def dumps(snap: dict[str, Any]) -> str:
    buf = io.StringIO()
    json.dump(snap, buf, indent=2, sort_keys=True)
    return buf.getvalue() + "\n"
