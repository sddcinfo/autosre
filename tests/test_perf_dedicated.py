"""Unit tests for the dedicated perf-harness profile.

Pure-Python / no network: ingest workload payload shape (the audit-client
mirror), input-token accounting, the dedicated phase set, dedicated tolerance
selection, and the fail-closed CLI baseline handling.
"""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING, Any

import pytest
from click.testing import CliRunner

from autosre.perf import workloads
from autosre.perf.baseline import (
    _DEDICATED_TOLERANCES,
    _DEFAULT_TOLERANCES,
    Baseline,
    compare,
    load_baseline,
    save_baseline,
)
from autosre.perf.harness import (
    PhaseResult,
    RunConfig,
    RunResult,
    Sample,
    SchedulerCounters,
    run,
    summarize,
)

if TYPE_CHECKING:
    from pathlib import Path

# ── Ingest workload payload shape ───────────────────────────────


class TestIngestPayloads:
    def test_batch_payload_mirrors_audit_client(self) -> None:
        payload, label = next(workloads._ingest_cycle())
        assert label.startswith("ingest_batch:")
        assert payload["priority"] == 10
        assert payload["temperature"] == 0.1
        assert payload["max_tokens"] == 8000
        assert payload["chat_template_kwargs"] == {"enable_thinking": False}
        assert payload["stream_options"] == {"include_usage": True}
        (msg,) = payload["messages"]
        assert msg["role"] == "user"
        assert msg["content"].startswith(workloads._INGEST_HEADER)
        assert msg["content"].count("### FILE:") == workloads._INGEST_BATCH_FILES

    def test_cycle_interleaves_long_single_files(self) -> None:
        cycle = workloads._ingest_cycle()
        seen = [next(cycle) for _ in range(workloads._INGEST_LONG_EVERY)]
        long_payload, long_label = seen[-1]
        assert long_label.startswith("ingest_long:")
        (msg,) = long_payload["messages"]
        assert msg["content"].count("### FILE:") == 1
        assert len(msg["content"]) >= workloads._INGEST_LONG_BYTES
        for _payload, label in seen[:-1]:
            assert label.startswith("ingest_batch:")

    def test_cycle_is_deterministic(self) -> None:
        first = next(workloads._ingest_cycle())
        again = next(workloads._ingest_cycle())
        assert first == again

    def test_xlong_is_one_huge_file(self) -> None:
        payload, label = next(workloads._ingest_xlong_cycle())
        assert label.startswith("ingest_xlong:")
        (msg,) = payload["messages"]
        assert msg["content"].count("### FILE:") == 1
        assert len(msg["content"]) >= workloads._INGEST_XLONG_BYTES


# ── Input-token accounting ──────────────────────────────────────


class TestInputTokenAccounting:
    def test_summarize_computes_input_rate_and_output_lengths(self) -> None:
        samples = [
            Sample("ingest", 500.0, 2000.0, 120, 60.0, input_tokens=4000),
            Sample("ingest", 700.0, 2500.0, 180, 72.0, input_tokens=32000),
        ]
        r = summarize("ingest", "isolated", samples, wall=10.0)
        assert r.input_tps_agg == 3600.0  # 36000 input tokens / 10s
        assert r.output_tokens_p50 == 150.0
        assert r.output_tokens_p95 == pytest.approx(177.0)

    def test_errored_samples_do_not_count_input_tokens(self) -> None:
        samples = [
            Sample("ingest", 500.0, 2000.0, 120, 60.0, input_tokens=4000),
            Sample("ingest", 0.0, 0.0, 0, 0.0, error="ReadTimeout", input_tokens=32000),
        ]
        r = summarize("ingest", "isolated", samples, wall=10.0)
        assert r.input_tps_agg == 400.0
        assert r.errors == 1


# ── Dedicated phase set ─────────────────────────────────────────


def _stub_sample(workload_name: str) -> Sample:
    return Sample(workload_name, 100.0, 1000.0, 50, 50.0, input_tokens=1000)


@pytest.fixture
def _instant_harness(monkeypatch: pytest.MonkeyPatch) -> None:
    from autosre.perf import harness

    async def fake_stream_one(client: Any, url: str, model_id: str, workload: Any) -> Sample:
        return _stub_sample(workload.name)

    monkeypatch.setattr(harness, "stream_one", fake_stream_one)
    monkeypatch.setattr(harness, "vllm_metrics", lambda _url: {})
    monkeypatch.setattr(harness, "environment_fingerprint", lambda _cfg: {"hostname": "test"})


def _phase_keys(result: RunResult) -> set[tuple[str, str]]:
    return {(p.workload, p.phase) for p in result.phases}


class TestPhaseSets:
    def test_dedicated_runs_no_translation(self, _instant_harness: None) -> None:
        cfg = RunConfig(
            duration_seconds=0,
            warmup_seconds=0,
            profile="dedicated",
            run_proxy_check=False,
            lock_clocks=False,
            vllm_url="http://test:1",
            proxy_url="http://test:2",
        )
        result = asyncio.run(run(cfg))
        keys = _phase_keys(result)
        assert keys == {
            ("coding", "isolated"),
            ("ingest", "isolated"),
            ("ingest_xlong", "isolated"),
            ("coding", "contention"),
            ("ingest", "contention"),
        }
        assert not any(w == "translation" for w, _ in keys)
        # The xlong worst case runs exactly once regardless of duration.
        (xlong,) = [p for p in result.phases if p.workload == "ingest_xlong"]
        assert xlong.samples == 1

    def test_dedicated_ignores_saturate_slots(self, _instant_harness: None) -> None:
        cfg = RunConfig(
            duration_seconds=0,
            warmup_seconds=0,
            profile="dedicated",
            saturate_slots=True,
            run_proxy_check=False,
            lock_clocks=False,
            vllm_url="http://test:1",
            proxy_url="http://test:2",
        )
        result = asyncio.run(run(cfg))
        assert not any(p.phase == "saturation" for p in result.phases)

    def test_shared_phase_set_unchanged(self, _instant_harness: None) -> None:
        cfg = RunConfig(
            duration_seconds=0,
            warmup_seconds=0,
            run_proxy_check=False,
            lock_clocks=False,
            vllm_url="http://test:1",
            proxy_url="http://test:2",
        )
        result = asyncio.run(run(cfg))
        assert _phase_keys(result) == {
            ("translation", "isolated"),
            ("coding", "isolated"),
            ("translation", "contention"),
            ("coding", "contention"),
        }


# ── Dedicated tolerances + compare ──────────────────────────────


def _phase(
    workload: str,
    phase: str,
    *,
    ttft_p50: float = 800.0,
    ttft_p95: float = 1500.0,
    tps_p50: float = 30.0,
    input_tps: float = 0.0,
    errors: int = 0,
) -> PhaseResult:
    return PhaseResult(
        workload=workload,
        phase=phase,
        samples=50,
        ttft_p50_ms=ttft_p50,
        ttft_p95_ms=ttft_p95,
        ttft_p99_ms=ttft_p95 * 1.1,
        tps_p50=tps_p50,
        tps_p95=tps_p50 * 0.9,
        tps_agg=tps_p50,
        errors=errors,
        wall_seconds=60.0,
        input_tps_agg=input_tps,
    )


def _dedicated_phases(**overrides: PhaseResult) -> list[PhaseResult]:
    phases = {
        "cd_iso": _phase("coding", "isolated"),
        "ing_iso": _phase("ingest", "isolated", input_tps=5000.0),
        "xlong": _phase("ingest_xlong", "isolated"),
        "cd_con": _phase("coding", "contention", ttft_p50=1200.0, ttft_p95=2500.0, tps_p50=20.0),
        "ing_con": _phase("ingest", "contention", input_tps=3500.0),
    }
    phases.update(overrides)
    return list(phases.values())


def _dedicated_run(phases: list[PhaseResult]) -> RunResult:
    return RunResult(
        timestamp="20260702T000000",
        config={"duration_seconds": 60, "profile": "dedicated"},
        environment={"hostname": "test", "model_id": "test-model"},
        phases=phases,
        scheduler=SchedulerCounters(),
    )


@pytest.fixture
def dedicated_baseline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Baseline:
    monkeypatch.setattr("autosre.perf.baseline.baselines_dir", lambda: tmp_path)
    save_baseline("ded", _dedicated_run(_dedicated_phases()))
    return load_baseline("ded")


class TestDedicatedTolerances:
    def test_save_baseline_picks_dedicated_tolerances(self, dedicated_baseline: Baseline) -> None:
        assert dedicated_baseline.tolerances == _DEDICATED_TOLERANCES
        assert "translation" not in dedicated_baseline.tolerances["isolated"]

    def test_save_baseline_defaults_to_shared_tolerances(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("autosre.perf.baseline.baselines_dir", lambda: tmp_path)
        run_result = _dedicated_run(_dedicated_phases())
        run_result.config = {"duration_seconds": 60}
        save_baseline("shared", run_result)
        assert load_baseline("shared").tolerances == _DEFAULT_TOLERANCES

    def test_clean_dedicated_run(self, dedicated_baseline: Baseline) -> None:
        assert compare(_dedicated_run(_dedicated_phases()), dedicated_baseline) == []

    def test_ingest_input_rate_collapse_fails(self, dedicated_baseline: Baseline) -> None:
        bad = _dedicated_phases(
            ing_iso=_phase("ingest", "isolated", input_tps=1000.0),
        )
        violations = compare(_dedicated_run(bad), dedicated_baseline)
        assert any(
            v.metric == "input_tps_agg" and v.workload == "ingest" and v.severity == "fail"
            for v in violations
        )

    def test_ingest_input_rate_mild_dip_warns(self, dedicated_baseline: Baseline) -> None:
        bad = _dedicated_phases(
            ing_iso=_phase("ingest", "isolated", input_tps=3800.0),
        )
        violations = compare(_dedicated_run(bad), dedicated_baseline)
        assert any(v.metric == "input_tps_agg" and v.severity == "warn" for v in violations)

    def test_coding_absolute_ttft_ratio_gates_interactivity(
        self, dedicated_baseline: Baseline
    ) -> None:
        bad = _dedicated_phases(
            cd_con=_phase("coding", "contention", ttft_p50=4000.0, ttft_p95=6000.0, tps_p50=20.0),
        )
        violations = compare(_dedicated_run(bad), dedicated_baseline)
        assert any(v.metric == "ttft_p95_contention_over_isolated" for v in violations)

    def test_shared_baseline_has_no_coding_absolute_ttft_gate(self) -> None:
        # 6000/1500 = 4x would trip the dedicated 3.0 gate; the shared tolerance
        # set does not carry the key, so nothing may fire there.
        phases = [
            _phase("translation", "isolated", ttft_p50=200.0, ttft_p95=300.0, tps_p50=40.0),
            _phase("coding", "isolated"),
            _phase("translation", "contention", ttft_p50=250.0, ttft_p95=420.0, tps_p50=35.0),
            _phase("coding", "contention", ttft_p50=1200.0, ttft_p95=6000.0, tps_p50=20.0),
        ]
        base = Baseline(
            name="sh",
            timestamp="20260702T000000",
            environment={},
            phases=[
                _phase("translation", "isolated", ttft_p50=200.0, ttft_p95=300.0, tps_p50=40.0),
                _phase("coding", "isolated"),
                _phase("translation", "contention", ttft_p50=250.0, ttft_p95=420.0, tps_p50=35.0),
                _phase("coding", "contention", ttft_p50=1200.0, ttft_p95=6000.0, tps_p50=20.0),
            ],
        )
        run_result = RunResult(
            timestamp="20260702T000000",
            config={"duration_seconds": 60},
            environment={},
            phases=phases,
            scheduler=SchedulerCounters(),
        )
        violations = compare(run_result, base)
        assert not any(v.metric == "ttft_p95_contention_over_isolated" for v in violations)

    def test_xlong_error_fails_the_run(self, dedicated_baseline: Baseline) -> None:
        bad = _dedicated_phases(
            xlong=_phase("ingest_xlong", "isolated", errors=1),
        )
        violations = compare(_dedicated_run(bad), dedicated_baseline)
        assert any(
            v.metric == "errors" and v.workload == "ingest_xlong" and v.severity == "fail"
            for v in violations
        )

    def test_dedicated_tolerances_roundtrip_json(self, dedicated_baseline: Baseline) -> None:
        assert json.loads(json.dumps(dedicated_baseline.tolerances)) == _DEDICATED_TOLERANCES


# ── CLI fail-closed baseline handling ───────────────────────────


class TestCliDedicatedBaseline:
    def test_dedicated_without_baseline_fails_closed(self) -> None:
        from autosre.commands.perf import perf_run

        result = CliRunner().invoke(perf_run, ["--profile", "dedicated"])
        assert result.exit_code == 2
        assert "No dedicated baseline" in result.output

    def test_dedicated_with_explicit_baseline_passes_gate(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The gate must not trip when a baseline is named; stop the command at
        # the GPU-contention preflight so the test needs no network.
        from autosre.commands import perf as perf_module

        def boom(_allow: bool) -> None:
            raise SystemExit(3)

        monkeypatch.setattr(perf_module, "_check_gpu_contention", boom)
        result = CliRunner().invoke(
            perf_module.perf_run, ["--profile", "dedicated", "--baseline", "x"]
        )
        assert result.exit_code == 3
