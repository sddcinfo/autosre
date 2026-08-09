"""Unit tests for the spike campaign harness (benchmarks/spike_nvfp4_mtp): build_spec
override_args replacement, the boot-log backend parse, the backend-assertion decision,
and the idempotent reap no-op. No live cluster: staging teardown and the latch are
stubbed via monkeypatch.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from autosre import dedicated

_SPIKE_DIR = Path(__file__).resolve().parents[1] / "benchmarks" / "spike_nvfp4_mtp"
sys.path.insert(0, str(_SPIKE_DIR))

import run_spike  # noqa: E402
import staging  # noqa: E402


@pytest.fixture(autouse=True)
def _isolate_latch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dedicated, "_latch_path", lambda: tmp_path / "dedicated-mode.json")
    monkeypatch.setattr(dedicated, "_proxy_url", lambda: "http://fake:8011")
    monkeypatch.setattr(dedicated, "_autoswe_chart_dir", lambda: None)


# -- build_spec override_args (deterministic parser swap) ------------------


def test_apply_overrides_joined_form() -> None:
    args = ["--enable-auto-tool-choice", "--tool-call-parser=qwen3_coder", "--x=1"]
    out = run_spike._apply_overrides(args, {"--tool-call-parser": "poolside_v1"})
    assert "--tool-call-parser=poolside_v1" in out
    assert "--tool-call-parser=qwen3_coder" not in out
    assert "--x=1" in out  # untouched


def test_apply_overrides_split_pair_form() -> None:
    args = ["--tool-call-parser", "qwen3_coder", "--reasoning-parser", "qwen3"]
    out = run_spike._apply_overrides(
        args, {"--tool-call-parser": "poolside_v1", "--reasoning-parser": "poolside_v1"}
    )
    # value token in each pair is replaced in place, flag token kept
    assert out[out.index("--tool-call-parser") + 1] == "poolside_v1"
    assert out[out.index("--reasoning-parser") + 1] == "poolside_v1"
    assert "qwen3_coder" not in out and "qwen3" not in out


def test_apply_overrides_appends_when_absent() -> None:
    out = run_spike._apply_overrides(["--foo=1"], {"--bar": "baz"})
    assert "--bar=baz" in out and "--foo=1" in out


def test_build_spec_laguna_swaps_parsers_to_poolside() -> None:
    spec = run_spike.build_spec("laguna_nvfp4_0.25_marlin", None)
    assert "--tool-call-parser=poolside_v1" in spec.args
    assert "--reasoning-parser=poolside_v1" in spec.args
    # the base_args qwen3 parsers are gone, not merely shadowed
    assert "--tool-call-parser=qwen3_coder" not in spec.args
    assert "--reasoning-parser=qwen3" not in spec.args
    # accepted backend + forced MoE backend are carried on the config/args
    assert run_spike.config_meta("laguna_nvfp4_0.25_marlin")["accepted_moe_backend"] == "marlin"
    assert "marlin" in spec.args


# -- parse_backends + the backend-assertion decision -----------------------

_MATCH_LOG = """
INFO 07-22 model_runner.py:1 Starting to load model ...
INFO 07-22 fused_moe.py:9 Using FlashInfer MoE backend for FusedMoE (per-tensor scales)
INFO 07-22 layer.py:3 Using CompressedTensorsWNA16 linear method
INFO 07-22 attention/selector.py:2 Using FlashInfer backend.
"""

_FALLBACK_LOG = """
INFO 07-22 fused_moe.py:9 flashinfer FP4 unavailable on sm_121, falling back to Marlin MoE backend
INFO 07-22 layer.py:3 Using ModelOptNvFp4 quant method for the experts
"""


def test_parse_backends_selects_and_keeps_evidence() -> None:
    parsed = staging.parse_backends(_MATCH_LOG)
    assert parsed["moe_backend"] == "flashinfer"
    ev = parsed["evidence"]
    assert any("FlashInfer MoE backend" in line for line in ev)
    # linear/quant kernel lines are kept as raw evidence too
    assert any("linear method" in line for line in ev)


def test_backend_assertion_passes_on_match() -> None:
    accepted = "flashinfer"
    parsed = staging.parse_backends(_MATCH_LOG)
    # the campaign gate: accepted and parsed must agree
    assert parsed["moe_backend"] == accepted


def test_backend_assertion_aborts_on_silent_fallback() -> None:
    accepted = "flashinfer"
    parsed = staging.parse_backends(_FALLBACK_LOG)
    # the requested backend fell back to marlin -> the A/B is invalid -> abort
    assert parsed["moe_backend"] == "marlin"
    assert parsed["moe_backend"] != accepted
    assert any("falling back to Marlin" in line for line in parsed["evidence"])


def test_parse_backends_empty_when_no_evidence() -> None:
    parsed = staging.parse_backends("INFO nothing interesting here\n")
    assert parsed["moe_backend"] is None
    assert parsed["evidence"] == []


# -- reap is a safe no-op in shared mode with no staging -------------------


class _RecordingRunner:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def kubectl(self, *args: str) -> tuple[int, str]:
        self.calls.append(("kubectl", *args))
        return 0, ""

    def helm(self, *args: str) -> tuple[int, str]:
        self.calls.append(("helm", *args))
        return 0, ""

    def systemctl(self, *args: str) -> tuple[int, str]:
        self.calls.append(("systemctl", *args))
        return 0, ""

    def http_ok(self, url: str) -> bool:
        self.calls.append(("http", url))
        return True


def test_reap_shared_no_staging_is_noop(monkeypatch: pytest.MonkeyPatch) -> None:
    dedicated.write_latch(dedicated.Latch(mode="shared", phase="done"))
    teardowns: list[bool] = []
    monkeypatch.setattr(staging, "teardown", lambda *a, **k: teardowns.append(True) or True)
    r = _RecordingRunner()
    res = run_spike._do_reap(r)
    # down() no-ops in shared mode (no helm restore, no cluster mutation)
    assert res["down"].get("noop") is True
    assert not any(c[0] == "helm" for c in r.calls)
    # staging teardown is still attempted (deletes nothing when absent)
    assert teardowns == [True]
    assert dedicated.read_latch().mode == "shared"
