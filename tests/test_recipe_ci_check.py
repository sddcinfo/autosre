"""Tests for the CI recipe perf gate (autosre.hooks_backend.recipe_ci_check).

The gate runs git in the current working directory, so each test builds a real
throwaway repo, commits a base state, mutates HEAD, then invokes ``main()`` with
the cwd pointed at that repo.
"""

from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING

import pytest

from autosre.hooks_backend import recipe_ci_check, recipe_guard

if TYPE_CHECKING:
    from pathlib import Path

RECIPE_REL = "backends/recipes/test-model.yaml"


def _git(cwd: Path, *args: str) -> str:
    r = subprocess.run(
        ["git", "-C", str(cwd), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return r.stdout.strip()


def _init_repo(root: Path) -> None:
    _git(root, "init", "-q", "-b", "main")
    _git(root, "config", "user.email", "t@t.t")
    _git(root, "config", "user.name", "t")


def _write_recipe(root: Path, gpu_util: str) -> None:
    p = root / RECIPE_REL
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(f"model_id: test\ngpu_memory_utilization: {gpu_util}\n")


def _run_gate(repo: Path, base_ref: str, monkeypatch: pytest.MonkeyPatch) -> int:
    monkeypatch.chdir(repo)
    monkeypatch.setattr("sys.argv", ["recipe_ci_check", "--base-ref", base_ref])
    return recipe_ci_check.main()


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    _init_repo(root)
    _write_recipe(root, "0.70")
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "base recipe")
    return root


class TestRecipeDeletion:
    def test_deleted_recipe_passes_gate(self, repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Retiring (deleting) a protected recipe must pass, not fail forever:
        no baseline can record content_hash('') for a gone file."""
        base = _git(repo, "rev-parse", "HEAD")
        (repo / RECIPE_REL).unlink()
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "-m", "retire recipe")
        assert _run_gate(repo, base, monkeypatch) == 0


class TestPerfSensitiveChange:
    def test_perf_change_without_baseline_fails(
        self, repo: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        base = _git(repo, "rev-parse", "HEAD")
        _write_recipe(repo, "0.92")  # perf-sensitive change, no baseline
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "-m", "bump gpu util")
        assert _run_gate(repo, base, monkeypatch) == 1

    def test_non_perf_change_passes(self, repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        base = _git(repo, "rev-parse", "HEAD")
        # Add a non-perf-sensitive key only.
        p = repo / RECIPE_REL
        p.write_text(p.read_text() + "short_name: tester\n")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "-m", "add short_name")
        assert _run_gate(repo, base, monkeypatch) == 0

    def test_perf_change_with_matching_baseline_passes(
        self, repo: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import json

        base = _git(repo, "rev-parse", "HEAD")
        _write_recipe(repo, "0.92")
        head_hash = recipe_guard.content_hash((repo / RECIPE_REL).read_text())
        baseline = repo / "benchmarks" / "baselines" / "test.json"
        baseline.parent.mkdir(parents=True, exist_ok=True)
        baseline.write_text(json.dumps({"environment": {"recipe_hashes": {RECIPE_REL: head_hash}}}))
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "-m", "bump gpu util + baseline")
        assert _run_gate(repo, base, monkeypatch) == 0


class TestFailClosed:
    def test_unresolvable_base_ref_fails_closed(
        self, repo: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A git diff that cannot be computed (dangling base SHA) must FAIL
        the gate, not silently self-disable it."""
        # A 40-hex SHA that does not exist in the repo makes git diff exit nonzero.
        bogus = "0" * 40
        assert _run_gate(repo, bogus, monkeypatch) == 1
