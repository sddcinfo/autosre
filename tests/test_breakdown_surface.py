"""Surface-invariant gate for the file break-down refactor.

`test_surface_unchanged` proves the public symbol + Click metadata surface of the
modules being split is identical to the committed baseline. The patch-liveness
tests prove the module-global patch points the suite relies on still intercept
after callbacks move into submodules. Regenerate the baseline intentionally with
`UPDATE_BREAKDOWN_BASELINE=1`.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import breakdown_guard

BASELINE = Path(__file__).parent / "fixtures" / "breakdown" / "autosre.json"


def test_surface_unchanged() -> None:
    current = breakdown_guard.snapshot()
    if os.environ.get("UPDATE_BREAKDOWN_BASELINE") == "1":
        BASELINE.parent.mkdir(parents=True, exist_ok=True)
        BASELINE.write_text(breakdown_guard.dumps(current))
        pytest.skip("breakdown baseline regenerated")
    assert BASELINE.exists(), (
        "seed the baseline first: UPDATE_BREAKDOWN_BASELINE=1 pytest tests/test_breakdown_surface.py"
    )
    baseline = json.loads(BASELINE.read_text())
    deltas = breakdown_guard.diff(baseline, current)
    assert deltas == [], "break-down changed the locked surface:\n" + "\n".join(deltas)


def test_module_symbols_keeps_foreign_class_instance_constants() -> None:
    """A package-defined constant that is an instance of a FOREIGN class
    (click Command, pathlib.Path, compiled regex) must be captured, not dropped.
    getattr(instance, "__module__") resolves through the class, so the old
    foreign-module filter wrongly excluded these."""
    import re
    import types as _types
    from pathlib import Path as _Path

    import click

    pkg_name = "fakepkg_breakdown_test"
    mod = _types.ModuleType(pkg_name)
    mod.__package__ = pkg_name  # pkg_root resolves to "fakepkg_breakdown_test"
    # Foreign-class INSTANCE constants defined by this module (no __all__).
    mod.MY_REGEX = re.compile(r"\d+")  # __module__ == "re"
    mod.MY_PATH = _Path("/tmp/x")  # __module__ == "pathlib"

    @click.command()
    def my_cmd() -> None:  # a click.Command instance, __module__ == this test
        pass

    mod.MY_CMD = my_cmd
    # A genuinely re-exported FOREIGN class/function must still be excluded.
    mod.OrderedDict = __import__("collections").OrderedDict

    sys.modules[pkg_name] = mod
    try:
        symbols = breakdown_guard._module_symbols(pkg_name)
    finally:
        del sys.modules[pkg_name]

    assert "MY_REGEX" in symbols, "compiled-regex constant was dropped"
    assert "MY_PATH" in symbols, "pathlib.Path constant was dropped"
    assert symbols["MY_CMD"]["kind"] == "click.Command"
    # Re-exported foreign CLASS is still excluded (version-fragile surface).
    assert "OrderedDict" not in symbols


def _invoke(argv: list[str]) -> None:
    import autosre.cli as cli_mod

    CliRunner().invoke(cli_mod.cli, argv)


def test_patch_liveness_get_backend() -> None:
    with patch("autosre.cli.get_backend") as gb:
        gb.return_value = MagicMock()
        _invoke(["status"])
    assert gb.called, "patch('autosre.cli.get_backend') no longer intercepts `status`"


def test_patch_liveness_detect_platform() -> None:
    from autosre.backends import BackendType

    with patch("autosre.cli.detect_platform") as dp:
        dp.return_value = BackendType.VLLM
        _invoke(["backends"])
    assert dp.called, "patch('autosre.cli.detect_platform') no longer intercepts `backends`"


def test_patch_liveness_subprocess() -> None:
    # `mcp status` gates on `shutil.which("claude")` before it runs subprocess,
    # so stub that out: the liveness check must hold whether or not the claude
    # CLI is on PATH (it is not, on a clean CI runner).
    with (
        patch("autosre.commands.mcp.subprocess.run") as run,
        patch("autosre.commands.mcp.shutil.which", return_value="/usr/bin/claude"),
    ):
        run.return_value = MagicMock(returncode=0, stdout="", stderr="")
        _invoke(["mcp", "status"])
    assert run.called, (
        "patch('autosre.commands.mcp.subprocess.run') no longer intercepts mcp status"
    )
