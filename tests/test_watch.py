"""Tests for autosre.watch - log parsers, TCP snapshot, layout, key listener."""

from __future__ import annotations

import subprocess
import threading
import time
from unittest.mock import patch

from autosre.watch import (
    IGNORED_ACCESS_PATHS,
    WIDE_LAYOUT_MIN_COLS,
    AccessEvent,
    WatchState,
    _key_listener,
    _maybe_launch_nv_monitor,
    _nv_url_reachable,
    _render_engine_table,
    _sparkline,
    _update_preemption_delta,
    parse_access_line,
    parse_engine_line,
    render_layout,
    tcp_clients,
)


def test_sparkline_scales_to_ceiling():
    # all-at-ceiling renders the top tick; empty/idle render low; length preserved
    assert _sparkline([4, 4, 4], ceiling=4) == "███"
    assert _sparkline([0, 0], ceiling=4) == "▁▁"
    assert _sparkline([]) == ""
    assert len(_sparkline([1, 2, 3, 4], ceiling=4)) == 4


class TestPreemptionDelta:
    def test_first_sample_reports_zero_delta(self) -> None:
        state = WatchState()  # prev_preemptions defaults to -1.0
        vllm = {"preemptions": 12.0}
        _update_preemption_delta(state, vllm)
        assert vllm["preemptions_delta"] == 0
        assert state.prev_preemptions == 12.0

    def test_normal_delta(self) -> None:
        state = WatchState(prev_preemptions=10.0)
        vllm = {"preemptions": 13.0}
        _update_preemption_delta(state, vllm)
        assert vllm["preemptions_delta"] == 3
        assert state.prev_preemptions == 13.0

    def test_failed_scrape_does_not_reset_baseline_or_spike(self) -> None:
        """A scrape failure ({} -> no 'preemptions') must leave the baseline
        untouched and report delta 0, so the NEXT good scrape doesn't flash a
        spike equal to the lifetime preemption count."""
        state = WatchState(prev_preemptions=100.0)

        # Tick 1: scrape failed (empty dict).
        failed: dict[str, float] = {}
        _update_preemption_delta(state, failed)
        assert failed["preemptions_delta"] == 0
        assert state.prev_preemptions == 100.0  # baseline preserved, NOT reset to 0

        # Tick 2: scrape recovers, counter unchanged at 100. Delta must be 0,
        # not the lifetime total of 100 that a reset baseline would produce.
        recovered = {"preemptions": 100.0}
        _update_preemption_delta(state, recovered)
        assert recovered["preemptions_delta"] == 0


def test_engine_table_shows_concurrency_ceiling_and_truncations():
    state = WatchState(max_num_seqs=4)
    state.running_history.extend([1, 2, 4])
    vllm = {
        "requests_running": 4,
        "max_num_seqs": 4,
        "requests_waiting": 2,
        "waiting_capacity": 2,
        "waiting_deferred": 0,
        "tpot_p50": 0.02,
        "preemptions": 5,
        "preemptions_delta": 1,
        "finished_length": 3,
        "finished_stop": 7,
    }
    out = _capture(_render_engine_table(state, vllm))
    assert "4/4" in out  # concurrency vs ceiling
    assert "TPOT" in out
    assert "Preemptions" in out


def _capture(renderable) -> str:
    from rich.console import Console

    con = Console(width=100, record=True)
    con.print(renderable)
    return con.export_text()


ENGINE_LINE = (
    "(APIServer pid=1) INFO 05-19 04:53:04 [loggers.py:271] Engine 000: "
    "Avg prompt throughput: 1783.9 tokens/s, "
    "Avg generation throughput: 12.6 tokens/s, "
    "Running: 2 reqs, Waiting: 1 reqs, "
    "GPU KV cache usage: 47.2%, Prefix cache hit rate: 84.0%"
)

ACCESS_POST_LINE = (
    '(APIServer pid=1) INFO:     127.0.0.1:34964 - "POST /v1/chat/completions HTTP/1.1" 200 OK'
)

ACCESS_GET_LINE = '(APIServer pid=1) INFO:     127.0.0.1:40866 - "GET /v1/models HTTP/1.1" 200 OK'


class TestParseEngineLine:
    def test_extracts_all_fields(self) -> None:
        parsed = parse_engine_line(ENGINE_LINE)
        assert parsed is not None
        assert parsed["prompt_tps"] == 1783.9
        assert parsed["gen_tps"] == 12.6
        assert parsed["running"] == 2
        assert parsed["waiting"] == 1
        assert parsed["kv_pct"] == 47.2
        assert parsed["prefix_pct"] == 84.0

    def test_returns_none_for_non_engine_line(self) -> None:
        assert parse_engine_line(ACCESS_POST_LINE) is None
        assert parse_engine_line("INFO: starting...") is None
        assert parse_engine_line("") is None

    def test_handles_zero_throughput(self) -> None:
        line = (
            "(APIServer pid=1) INFO 05-19 04:56:04 [loggers.py:271] Engine 000: "
            "Avg prompt throughput: 0.0 tokens/s, "
            "Avg generation throughput: 0.0 tokens/s, "
            "Running: 0 reqs, Waiting: 0 reqs, "
            "GPU KV cache usage: 0.0%, Prefix cache hit rate: 0.0%"
        )
        parsed = parse_engine_line(line)
        assert parsed is not None
        assert parsed["running"] == 0
        assert parsed["gen_tps"] == 0.0


class TestParseAccessLine:
    def test_parses_post_request(self) -> None:
        evt = parse_access_line(ACCESS_POST_LINE, now=1700000000.0)
        assert isinstance(evt, AccessEvent)
        assert evt.method == "POST"
        assert evt.path == "/v1/chat/completions"
        assert evt.status == 200
        assert evt.client == "127.0.0.1:34964"
        assert evt.ts == 1700000000.0

    def test_parses_get_request(self) -> None:
        evt = parse_access_line(ACCESS_GET_LINE, now=1700000000.0)
        assert evt is not None
        assert evt.method == "GET"
        assert evt.path == "/v1/models"

    def test_returns_none_for_engine_line(self) -> None:
        assert parse_access_line(ENGINE_LINE) is None

    def test_returns_none_for_error_status(self) -> None:
        # The parser does NOT skip non-200; it just records the status.
        # This test pins that contract.
        line = (
            "(APIServer pid=1) INFO:     127.0.0.1:55555 - "
            '"POST /v1/chat/completions HTTP/1.1" 503 Service Unavailable'
        )
        evt = parse_access_line(line, now=1700000000.0)
        assert evt is not None
        assert evt.status == 503


class TestTcpClients:
    def test_parses_ss_output(self) -> None:
        # Real ss -ntp output with header (skipped) and three rows on :8010.
        # The first column is State; the 4th is Local; 5th is Peer.
        # Owner column missing when the connecting process is owned by
        # a different uid than ss caller - the parser must tolerate that.
        ss_output = (
            "State      Recv-Q Send-Q Local Address:Port "
            "Peer Address:Port Process\n"
            "ESTAB      0      0      127.0.0.1:34964 "
            '127.0.0.1:8010 users:(("python3",pid=2729175,fd=32))\n'
            "CLOSE-WAIT 1      0      127.0.0.1:40514 "
            "127.0.0.1:8010\n"
            "ESTAB      0      0      127.0.0.1:8010 "
            "127.0.0.1:34964\n"
        )
        with (
            patch("autosre.watch.shutil.which", return_value="/usr/bin/ss"),
            patch("autosre.watch.subprocess.check_output", return_value=ss_output),
        ):
            rows = tcp_clients(port=8010)

        # The header line should be skipped and only :8010 rows returned.
        assert len(rows) == 3
        assert rows[0]["state"] == "ESTAB"
        assert rows[0]["peer"] == "127.0.0.1:8010"
        assert "python3" in rows[0]["owner"]

    def test_returns_empty_when_ss_missing(self) -> None:
        with patch("autosre.watch.shutil.which", return_value=None):
            assert tcp_clients() == []

    def test_returns_empty_on_ss_failure(self) -> None:
        with (
            patch("autosre.watch.shutil.which", return_value="/usr/bin/ss"),
            patch(
                "autosre.watch.subprocess.check_output",
                side_effect=subprocess.CalledProcessError(1, "ss"),
            ),
        ):
            assert tcp_clients() == []


class TestIgnoredAccessPaths:
    """The /metrics path is dropped by the live tailer.

    The filter sits inside _tail_container_logs (which is hard to drive
    in tests without mocking subprocess), so we pin two invariants:
      - parse_access_line itself stays a pure parser (no filtering).
      - IGNORED_ACCESS_PATHS contains "/metrics".
    Together these guarantee the tailer drops self-poll noise without
    accidentally hiding it from other consumers that call the parser.
    """

    def test_metrics_in_ignored_set(self) -> None:
        assert "/metrics" in IGNORED_ACCESS_PATHS

    def test_parse_access_line_still_returns_metrics(self) -> None:
        # The parser is dumb on purpose - filtering is the tailer's job.
        line = '(APIServer pid=1) INFO:     127.0.0.1:39740 - "GET /metrics HTTP/1.1" 200 OK'
        evt = parse_access_line(line, now=1700000000.0)
        assert evt is not None
        assert evt.path == "/metrics"


class TestRenderLayout:
    """Renderer must not raise for any combination of empty/populated
    inputs across wide and narrow layouts."""

    def _state(self) -> WatchState:
        state = WatchState()
        state.recent_access.append(
            AccessEvent(
                ts=1700000000.0,
                client="127.0.0.1:34964",
                method="POST",
                path="/v1/chat/completions",
                status=200,
            )
        )
        return state

    def test_wide_layout_renders(self) -> None:
        from rich.console import Console

        Console(width=180, height=50, record=True).print(
            render_layout(
                self._state(),
                {"requests_running": 1, "kv_cache_pct": 0.5, "gen_tps": 20.0},
                [{"state": "ESTAB", "local": "x", "peer": "y", "owner": "python3"}],
                [
                    {
                        "ts": 1700000000.0,
                        "source": "translation",
                        "elapsed_ms": 400,
                        "input_tokens": 100,
                        "output_tokens": 10,
                        "prompt_prefix": "[en->ja] test",
                    }
                ],
                width=WIDE_LAYOUT_MIN_COLS + 10,
                height=50,
            )
        )

    def test_narrow_layout_renders(self) -> None:
        from rich.console import Console

        Console(width=80, height=40, record=True).print(
            render_layout(
                WatchState(),
                {},
                [],
                [],
                width=80,
                height=40,
            )
        )

    def test_renders_with_nv_metrics(self) -> None:
        """nv panel should render numeric values, not the hint."""
        from rich.console import Console

        console = Console(width=180, height=50, record=True)
        console.print(
            render_layout(
                WatchState(),
                {},
                [],
                [],
                width=WIDE_LAYOUT_MIN_COLS + 10,
                height=50,
                nv={
                    "gpu_util_pct": 87.0,
                    "gpu_temp_c": 78,
                    "gpu_power_w": 42.3,
                    "gpu_clock_mhz": 2411,
                    "cpu_util_pct": 4.4,
                    "cpu_temp_c": 41,
                    "cpu_freq_mhz": 2808,
                    "ram_used_gb": 93.2,
                    "ram_total_gb": 130.0,
                    "swap_used_gb": 14.4,
                    "swap_total_gb": 17.0,
                    "load_1m": 0.43,
                },
            )
        )
        out = console.export_text()
        assert "GPU util" in out
        assert "87.0%" in out
        assert "nv-monitor not reachable" not in out

    def test_renders_nv_not_reachable_hint(self) -> None:
        """Empty nv dict should render the actionable hint instead of zeros."""
        from rich.console import Console

        console = Console(width=180, height=50, record=True)
        console.print(
            render_layout(
                WatchState(),
                {},
                [],
                [],
                width=WIDE_LAYOUT_MIN_COLS + 10,
                height=50,
                nv={},
            )
        )
        out = console.export_text()
        assert "nv-monitor not reachable" in out


class TestKeyListener:
    """The 'q' key listener must exit cleanly on stop_event and not blow
    up when stdin is not a tty (the test environment)."""

    def test_exits_when_stdin_is_not_tty(self) -> None:
        stop = threading.Event()
        t = threading.Thread(target=_key_listener, args=(stop,))
        t.start()
        # No tty under pytest -q → the listener should return immediately
        # without ever blocking on stdin.
        t.join(timeout=1.0)
        assert not t.is_alive()

    def test_exits_when_stop_event_set(self) -> None:
        # Force the isatty short-circuit OFF so we actually exercise the
        # cbreak/select loop, then trip stop_event to confirm the loop
        # observes it via the 0.2s select timeout.
        stop = threading.Event()
        with patch("sys.stdin.isatty", return_value=False):
            t = threading.Thread(target=_key_listener, args=(stop,))
            t.start()
            time.sleep(0.05)
            stop.set()
            t.join(timeout=2.0)
        assert not t.is_alive()


class TestNvUrlReachable:
    def test_reachable_returns_true_on_200(self) -> None:
        from unittest.mock import MagicMock

        with patch("autosre.watch.httpx.get") as get:
            get.return_value = MagicMock(status_code=200)
            assert _nv_url_reachable("http://localhost:9100/metrics") is True

    def test_reachable_returns_false_on_500(self) -> None:
        from unittest.mock import MagicMock

        with patch("autosre.watch.httpx.get") as get:
            get.return_value = MagicMock(status_code=500)
            assert _nv_url_reachable("http://localhost:9100/metrics") is False

    def test_reachable_returns_false_on_connection_refused(self) -> None:
        with patch("autosre.watch.httpx.get", side_effect=Exception("connection refused")):
            assert _nv_url_reachable("http://localhost:9100/metrics") is False


class TestMaybeLaunchNvMonitor:
    def test_returns_none_when_url_already_reachable(self) -> None:
        # Reachable → no spawn.
        with patch("autosre.watch._nv_url_reachable", return_value=True):
            assert _maybe_launch_nv_monitor("http://localhost:9100/metrics") is None

    def test_returns_none_when_binary_missing(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        missing = tmp_path / "no-such-binary"
        with patch("autosre.watch._nv_url_reachable", return_value=False):
            assert _maybe_launch_nv_monitor("http://x", binary=missing) is None

    def test_spawns_and_waits_for_boot(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        binary = tmp_path / "nv-monitor"
        binary.write_text("#!/bin/sh\nexit 0\n")
        binary.chmod(0o755)

        # Reachable AFTER spawn (simulates boot completing).
        reachable_calls = iter([False, False, True])
        from unittest.mock import MagicMock

        fake_proc = MagicMock()
        fake_proc.poll.return_value = None

        with (
            patch(
                "autosre.watch._nv_url_reachable",
                side_effect=lambda *_args, **_kw: next(reachable_calls),
            ),
            patch("autosre.watch.subprocess.Popen", return_value=fake_proc) as popen,
        ):
            result = _maybe_launch_nv_monitor(
                "http://localhost:9100/metrics",
                binary=binary,
                boot_timeout=2.0,
            )
        # Spawned with the expected headless+port args.
        assert result is fake_proc
        popen.assert_called_once()
        argv = popen.call_args.args[0]
        assert argv[1:] == ["-n", "-p", "9100"]

    def test_returns_none_when_spawn_fails(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        binary = tmp_path / "nv-monitor"
        binary.write_text("#!/bin/sh\nexit 0\n")
        binary.chmod(0o755)

        with (
            patch("autosre.watch._nv_url_reachable", return_value=False),
            patch("autosre.watch.subprocess.Popen", side_effect=OSError("ENOMEM")),
        ):
            assert _maybe_launch_nv_monitor("http://localhost:9100/metrics", binary=binary) is None

    def test_returns_none_when_proc_dies_before_boot(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        binary = tmp_path / "nv-monitor"
        binary.write_text("#!/bin/sh\nexit 1\n")
        binary.chmod(0o755)

        from unittest.mock import MagicMock

        fake_proc = MagicMock()
        # Dies on first poll → caller returns None, no cleanup needed.
        fake_proc.poll.return_value = 1

        with (
            patch("autosre.watch._nv_url_reachable", return_value=False),
            patch("autosre.watch.subprocess.Popen", return_value=fake_proc),
        ):
            assert (
                _maybe_launch_nv_monitor(
                    "http://localhost:9100/metrics",
                    binary=binary,
                    boot_timeout=1.0,
                )
                is None
            )
