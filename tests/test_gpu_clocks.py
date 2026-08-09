"""Unit tests for GPU clock-lock plumbing (autosre.perf.gpu_clocks) and the
perf-gate clock-condition warn.

All pure-Python / no hardware: nvidia-smi and the privileged wrapper are
monkeypatched. Covers the invariants the plan/review called out:

- Privileged writes go ONLY through the wrapper - never a direct `sudo nvidia-smi`.
- reset is a no-op unless this run applied the lock.
- The persisted run environment reflects the actual lock outcome.
- compare() warns on a clock-condition mismatch in either direction, and that
  warn never masks a metric fail (CLI exit stays 2).
"""

from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING, Any

from autosre.perf import gpu_clocks
from autosre.perf.baseline import Baseline, compare, save_baseline
from autosre.perf.gpu_clocks import (
    LockResult,
    PriorClockState,
    gpu_clock_state,
    lock_gpu_clocks,
    max_graphics_clock_mhz,
    reset_gpu_clocks,
)
from autosre.perf.harness import PhaseResult, RunResult, SchedulerCounters

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    import pytest

# Representative `nvidia-smi -q -d CLOCK` output (GB10: Max Clocks last).
_CLOCK_Q = """
    Clocks
        Graphics                          : 2411 MHz
        SM                                : 2411 MHz
        Memory                            : N/A
    Applications Clocks
        Graphics                          : 2418 MHz
    Default Applications Clocks
        Graphics                          : 2418 MHz
    Max Clocks
        Graphics                          : 3003 MHz
        SM                                : 3003 MHz
"""


# ── parsing + queries ───────────────────────────────────────────


class TestClockParsing:
    def test_parse_sections_picks_correct_graphics_per_section(self) -> None:
        sections = gpu_clocks._parse_clock_sections(_CLOCK_Q)
        assert sections["Max Clocks"] == 3003
        assert sections["Applications Clocks"] == 2418
        assert sections["Clocks"] == 2411

    def test_max_graphics_clock(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(gpu_clocks, "_query", lambda _args: _CLOCK_Q)
        assert max_graphics_clock_mhz() == 3003

    def test_max_graphics_clock_none_when_query_fails(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(gpu_clocks, "_query", lambda _args: None)
        assert max_graphics_clock_mhz() is None

    def test_gpu_clock_state_parses_actual_and_throttle(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(gpu_clocks, "_query", lambda _args: "2411, 0x0000000000000000\n")
        state = gpu_clock_state()
        assert state == {"gpu_clock_actual_mhz": 2411, "gpu_throttle_reasons": "0x0000000000000000"}

    def test_gpu_clock_state_none_when_unavailable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(gpu_clocks, "_query", lambda _args: None)
        assert gpu_clock_state() == {"gpu_clock_actual_mhz": None, "gpu_throttle_reasons": None}


# ── lock / reset ────────────────────────────────────────────────


def _prior(max_mhz: int | None) -> PriorClockState:
    return PriorClockState(max_graphics_mhz=max_mhz)


def _recording_write(calls: list[list[str]]) -> Callable[[list[str]], tuple[bool, str | None]]:
    """A _wrapper_write stand-in that records subcommands and reports success."""

    def _write(subcmd: list[str]) -> tuple[bool, str | None]:
        calls.append(subcmd)
        return True, None

    return _write


class TestLockGpuClocks:
    def test_lock_success_uses_max_and_records_applied(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[list[str]] = []
        monkeypatch.setattr(gpu_clocks, "_capture_prior", lambda _gid: _prior(3003))

        def fake_write(subcmd: list[str]) -> tuple[bool, str | None]:
            calls.append(subcmd)
            return True, None

        monkeypatch.setattr(gpu_clocks, "_wrapper_write", fake_write)
        result = lock_gpu_clocks(None)
        assert result.locked
        assert result.we_applied_lock
        assert result.mhz == 3003
        assert ["persist"] in calls
        assert ["lock", "3003"] in calls

    def test_explicit_mhz_overrides_max(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: list[list[str]] = []
        monkeypatch.setattr(gpu_clocks, "_capture_prior", lambda _gid: _prior(3003))
        monkeypatch.setattr(gpu_clocks, "_wrapper_write", _recording_write(calls))
        result = lock_gpu_clocks(2500)
        assert result.mhz == 2500
        assert ["lock", "2500"] in calls

    def test_wrapper_absent_records_unlocked(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(gpu_clocks, "_capture_prior", lambda _gid: _prior(3003))
        monkeypatch.setattr(
            gpu_clocks, "_wrapper_write", lambda _s: (False, "wrapper not installed")
        )
        result = lock_gpu_clocks(None)
        assert not result.locked
        assert not result.we_applied_lock
        assert result.error == "wrapper not installed"

    def test_unsupported_gpu_makes_no_privileged_call(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[list[str]] = []
        monkeypatch.setattr(gpu_clocks, "_capture_prior", lambda _gid: _prior(None))
        monkeypatch.setattr(gpu_clocks, "_wrapper_write", _recording_write(calls))
        result = lock_gpu_clocks(None)
        assert not result.locked
        assert result.error is not None
        assert "unsupported" in result.error
        assert calls == []  # never touched the wrapper

    def test_rejected_max_records_unlocked(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(gpu_clocks, "_capture_prior", lambda _gid: _prior(3003))

        def fake_write(subcmd: list[str]) -> tuple[bool, str | None]:
            if subcmd[0] == "persist":
                return True, None
            return False, "clocks rejected"

        monkeypatch.setattr(gpu_clocks, "_wrapper_write", fake_write)
        result = lock_gpu_clocks(None)
        assert not result.locked
        assert not result.we_applied_lock
        assert result.mhz == 3003
        assert result.error == "clocks rejected"


class TestResetGpuClocks:
    def test_reset_noop_when_not_applied(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: list[list[str]] = []
        monkeypatch.setattr(gpu_clocks, "_wrapper_write", _recording_write(calls))
        reset_gpu_clocks(LockResult(requested=True, locked=False, we_applied_lock=False))
        assert calls == []

    def test_reset_calls_wrapper_when_applied(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: list[list[str]] = []
        monkeypatch.setattr(gpu_clocks, "_wrapper_write", _recording_write(calls))
        reset_gpu_clocks(LockResult(requested=True, locked=True, we_applied_lock=True))
        assert ["reset"] in calls


class TestNoDirectPrivilegedNvidiaSmi:
    """Every privileged write must route through the wrapper via `sudo -n`;
    nvidia-smi is only ever invoked read-only and without sudo."""

    def test_writes_go_through_wrapper_only(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        wrapper = tmp_path / "autosre-gpu-clock"
        wrapper.write_text("#!/bin/sh\n")
        wrapper.chmod(0o755)
        monkeypatch.setenv("AUTOSRE_GPU_CLOCK_WRAPPER", str(wrapper))

        recorded: list[list[str]] = []

        def fake_run(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
            recorded.append(cmd)
            stdout = _CLOCK_Q if ("-q" in cmd and "CLOCK" in cmd) else "enabled\n"
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=stdout, stderr="")

        monkeypatch.setattr("autosre.perf.gpu_clocks.subprocess.run", fake_run)

        result = lock_gpu_clocks(None)
        reset_gpu_clocks(result)

        sudo_cmds = [c for c in recorded if c and c[0] == "sudo"]
        assert sudo_cmds, "expected privileged calls via sudo"
        for cmd in sudo_cmds:
            assert cmd[:2] == ["sudo", "-n"]
            assert cmd[2] == str(wrapper)
            assert "nvidia-smi" not in cmd
        # nvidia-smi appears only as a direct, read-only, sudo-less query.
        for cmd in recorded:
            if "nvidia-smi" in cmd:
                assert cmd[0] == "nvidia-smi"
                assert not ({"-pm", "-lgc", "-rgc"} & set(cmd))


# ── compare(): clock-condition warn ─────────────────────────────


def _phase(workload: str, phase: str, ttft_p50: float = 800.0) -> PhaseResult:
    return PhaseResult(
        workload=workload,
        phase=phase,
        samples=50,
        ttft_p50_ms=ttft_p50,
        ttft_p95_ms=ttft_p50 * 1.5,
        ttft_p99_ms=ttft_p50 * 1.7,
        tps_p50=30.0,
        tps_p95=27.0,
        tps_agg=30.0,
        errors=0,
        wall_seconds=60.0,
    )


def _phases(coding_iso_ttft: float = 800.0) -> list[PhaseResult]:
    return [
        _phase("translation", "isolated", 200.0),
        _phase("coding", "isolated", coding_iso_ttft),
        _phase("translation", "contention", 250.0),
        _phase("coding", "contention", 1100.0),
    ]


def _run(env: dict[str, Any], coding_iso_ttft: float = 800.0) -> RunResult:
    return RunResult(
        timestamp="20260701T000000",
        config={},
        environment=env,
        phases=_phases(coding_iso_ttft),
        scheduler=SchedulerCounters(preemptions_delta=0, requests_running_peak=0.0),
        proxy_sanity=None,
    )


def _baseline(env: dict[str, Any]) -> Baseline:
    return Baseline(name="fx", timestamp="20260701T000000", environment=env, phases=_phases())


_LOCKED = {"gpu_clock_locked": True, "gpu_clock_mhz_locked": 3003}
_UNLOCKED = {"gpu_clock_locked": False, "gpu_clock_mhz_locked": None}


def _clock_warns(violations: list[Any]) -> list[Any]:
    return [v for v in violations if v.metric == "clock_lock_conditions"]


class TestClockConditionCompare:
    def test_locked_baseline_unlocked_run_warns(self) -> None:
        warns = _clock_warns(compare(_run(_UNLOCKED), _baseline(_LOCKED)))
        assert len(warns) == 1
        assert warns[0].severity == "warn"

    def test_unlocked_baseline_locked_run_warns(self) -> None:
        # Both directions must warn (not just locked->unlocked).
        warns = _clock_warns(compare(_run(_LOCKED), _baseline(_UNLOCKED)))
        assert len(warns) == 1

    def test_mhz_mismatch_warns(self) -> None:
        run_env = {"gpu_clock_locked": True, "gpu_clock_mhz_locked": 2500}
        warns = _clock_warns(compare(_run(run_env), _baseline(_LOCKED)))
        assert len(warns) == 1

    def test_matched_lock_no_warn(self) -> None:
        assert _clock_warns(compare(_run(_LOCKED), _baseline(_LOCKED))) == []

    def test_matched_unlocked_no_warn(self) -> None:
        assert _clock_warns(compare(_run(_UNLOCKED), _baseline(_UNLOCKED))) == []

    def test_clock_warn_does_not_mask_metric_fail(self) -> None:
        # A regressed phase (fail) plus a clock mismatch (warn): the fail must
        # still be present so the CLI exits 2.
        violations = compare(_run(_UNLOCKED, coding_iso_ttft=2400.0), _baseline(_LOCKED))
        assert any(v.severity == "fail" for v in violations)
        assert _clock_warns(violations)


# ── perf run exit-code matrix ───────────────────────────────────


class TestPerfRunClockExitCodes:
    """warn-only -> 1, fail-only -> 2, warn+fail -> 2 (warn never masks fail)."""

    @staticmethod
    def _invoke(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        *,
        baseline_env: dict[str, Any],
        run_env: dict[str, Any],
        coding_iso_ttft: float,
    ) -> int:
        from click.testing import CliRunner

        from autosre.cli import cli

        monkeypatch.setattr("autosre.perf.baseline.baselines_dir", lambda: tmp_path)
        save_baseline("clockfx", _run(baseline_env))

        run = _run(run_env, coding_iso_ttft=coding_iso_ttft)

        async def fake_harness(_cfg: Any) -> RunResult:
            return run

        monkeypatch.setattr("autosre.commands.perf._check_gpu_contention", lambda _a: None)
        monkeypatch.setattr("autosre.perf.harness.run", fake_harness)
        monkeypatch.setattr("autosre.perf.report.render_stdout", lambda *_a, **_k: None)

        result = CliRunner().invoke(
            cli,
            ["perf", "run", "-b", "clockfx", "--no-save", "--model", "test-model"],
        )
        return result.exit_code

    def test_warn_only_exits_1(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        code = self._invoke(
            tmp_path,
            monkeypatch,
            baseline_env=_LOCKED,
            run_env=_UNLOCKED,  # lock mismatch -> warn
            coding_iso_ttft=800.0,  # phases clean
        )
        assert code == 1

    def test_fail_only_exits_2(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        code = self._invoke(
            tmp_path,
            monkeypatch,
            baseline_env=_LOCKED,
            run_env=_LOCKED,  # matched -> no clock warn
            coding_iso_ttft=2400.0,  # regressed -> fail
        )
        assert code == 2

    def test_warn_plus_fail_exits_2(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        code = self._invoke(
            tmp_path,
            monkeypatch,
            baseline_env=_LOCKED,
            run_env=_UNLOCKED,  # lock mismatch -> warn
            coding_iso_ttft=2400.0,  # regressed -> fail
        )
        assert code == 2

    def test_clean_matched_exits_0(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        code = self._invoke(
            tmp_path,
            monkeypatch,
            baseline_env=_LOCKED,
            run_env=_LOCKED,
            coding_iso_ttft=800.0,
        )
        assert code == 0
