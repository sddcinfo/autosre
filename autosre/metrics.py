"""vLLM metrics scraper and proxy request analytics.

Scrapes vLLM's Prometheus /metrics endpoint directly (no prometheus_client
library needed). Reads the proxy request JSONL log for historical analytics.

All data is computed on-the-fly from HTTP scrapes and log file reads -
no external time-series database required.
"""

from __future__ import annotations

import contextlib
import json
import os
import time
from pathlib import Path
from typing import Any

import httpx

from autosre.config import get_vllm_url as _get_vllm_url

# ── Request logs ─────────────────────────────────────────────────
# Two sources:
# 1. Anthropic proxy (Claude Code requests) - proxy-requests.jsonl
# 2. Meeting-scribe translation backend (direct vLLM) - scribe-translations.jsonl
# Both have the same schema and are merged by timestamp.


def _resolve_proxy_log_path() -> Path:
    """Resolve the proxy request-log path across the docker->k3s migration.

    Order: ``AUTOSRE_PROXY_LOG_PATH`` env (set by the k3s proxy pod) > the
    shared k3s hostPath (``/data/autosre``) when in k3s mode > the host
    default. Lets the in-pod proxy (writer) and host-side ``autosre watch``
    (reader) agree on one file - without it, the proxy pod writes inside the
    container and the host TUI sees a stale log.
    """
    env = os.environ.get("AUTOSRE_PROXY_LOG_PATH")
    if env:
        return Path(env)
    from autosre.config import is_k3s_mode

    if is_k3s_mode():
        return Path("/data/autosre/proxy-requests.jsonl")
    return Path.home() / ".local" / "share" / "autosre" / "proxy-requests.jsonl"


PROXY_LOG_PATH = _resolve_proxy_log_path()
SCRIBE_TRANSLATION_LOG_PATH = (
    Path.home() / ".local" / "share" / "autosre" / "scribe-translations.jsonl"
)


def _read_jsonl_tail(path: Path, n: int) -> list[dict[str, Any]]:
    """Read last n valid JSON entries from a JSONL file."""
    if not path.exists():
        return []
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            file_size = f.tell()
            if file_size == 0:
                return []
            # The last chunk suffices: a generous 10KB per entry
            chunk_size = min(file_size, n * 10240)
            f.seek(file_size - chunk_size)
            data = f.read().decode("utf-8", errors="replace")
        lines = [line for line in data.strip().splitlines() if line.strip()]
        entries = []
        for line in lines[-n:]:
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return entries
    except OSError, ValueError:
        return []


def read_recent_requests(n: int = 20) -> list[dict[str, Any]]:
    """Read last n entries from BOTH request logs, merged by timestamp.

    Combines proxy-requests.jsonl (Claude Code) and scribe-translations.jsonl
    (meeting-scribe direct-to-vLLM translations) into a single chronological feed.
    """
    # Read 2n from each so after merge + trim we still have n
    proxy_entries = _read_jsonl_tail(PROXY_LOG_PATH, n * 2)
    scribe_entries = _read_jsonl_tail(SCRIBE_TRANSLATION_LOG_PATH, n * 2)

    merged = proxy_entries + scribe_entries
    merged.sort(key=lambda r: r.get("ts", 0))
    return merged[-n:] if len(merged) > n else merged


def request_analytics(requests: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Compute analytics from proxy request log.

    Returns rolling averages by source, token breakdown, req/min rate.
    """
    if requests is None:
        requests = read_recent_requests(100)
    if not requests:
        return {}

    translation = [r for r in requests if r.get("source") == "translation"]
    coding = [r for r in requests if r.get("source") == "coding"]

    def _avg(items: list[dict[str, Any]], key: str) -> float:
        vals = [r[key] for r in items if key in r]
        return sum(vals) / len(vals) if vals else 0

    # Time range for req/min
    timestamps = [r.get("ts", 0) for r in requests if r.get("ts")]
    duration_min = (max(timestamps) - min(timestamps)) / 60 if len(timestamps) > 1 else 1

    return {
        "translation_avg_ms": _avg(translation, "elapsed_ms"),
        "translation_count": len(translation),
        "translation_tokens": sum(r.get("output_tokens", 0) for r in translation),
        "coding_avg_ms": _avg(coding, "elapsed_ms"),
        "coding_count": len(coding),
        "coding_tokens": sum(r.get("output_tokens", 0) for r in coding),
        "total_count": len(requests),
        "requests_per_min": len(requests) / max(duration_min, 0.01),
    }


# ── vLLM Prometheus metrics scraper ─────────────────────────────

# Module-level state for rate computation (two-sample delta)
_prev: dict[str, float] = {}
_prev_ts: float = 0.0


def vllm_metrics(url: str | None = None) -> dict[str, Any]:
    """Scrape vLLM /metrics and return parsed metrics dict.

    Returns keys: ttft_p50, ttft_p99, tpot_p50, tpot_p99,
    requests_running, requests_waiting, waiting_capacity, waiting_deferred,
    kv_cache_pct, prefix_cache_hit_pct, prompt_tps, gen_tps, total_requests,
    finished_stop, finished_length, finished_abort, queue_time_avg, preemptions.
    """
    global _prev, _prev_ts

    if url is None:
        url = f"{_get_vllm_url()}/metrics"
    try:
        resp = httpx.get(url, timeout=2)
        lines = resp.text.splitlines()
    except Exception:
        return {}

    now = time.monotonic()
    result: dict[str, float] = {}

    # Simple gauge/counter metrics
    gauges = {
        "vllm:num_requests_running": "requests_running",
        "vllm:num_requests_waiting": "requests_waiting",
        "vllm:kv_cache_usage_perc": "kv_cache_pct",
    }
    counters = {
        "vllm:prompt_tokens_total": "prompt_tokens_total",
        "vllm:generation_tokens_total": "gen_tokens_total",
        "vllm:request_success_total": "request_success",
        "vllm:prefix_cache_queries_total": "prefix_cache_queries",
        "vllm:prefix_cache_hits_total": "prefix_cache_hits",
        "vllm:num_preemptions_total": "preemptions",
    }

    # Histogram buckets for TTFT and TPOT
    ttft_buckets: list[tuple[float, float]] = []
    tpot_buckets: list[tuple[float, float]] = []
    queue_sum = 0.0
    queue_count = 0.0

    for line in lines:
        if line.startswith("#"):
            continue

        # Gauges. Require a metric-name boundary (`{labels}` or a bare space) so a
        # name that is a prefix of another (num_requests_waiting vs
        # num_requests_waiting_by_reason) does not cross-contaminate.
        for prefix, key in gauges.items():
            if line.startswith((prefix + "{", prefix + " ")):
                with contextlib.suppress(ValueError, IndexError):
                    result[key] = float(line.rsplit(None, 1)[-1])
                break

        # Counters (may have labels - take last match)
        for prefix, key in counters.items():
            if line.startswith((prefix + "{", prefix + " ")):
                try:
                    val = float(line.rsplit(None, 1)[-1])
                    result[key] = result.get(key, 0) + val
                except ValueError, IndexError:
                    pass
                break

        # Waiting split by reason (capacity vs the priority-10 deferred lane) -
        # distinguishes "GPU is full" from "we politely yielded".
        if line.startswith("vllm:num_requests_waiting_by_reason{"):
            for reason in ("capacity", "deferred"):
                if f'reason="{reason}"' in line:
                    with contextlib.suppress(ValueError, IndexError):
                        result[f"waiting_{reason}"] = float(line.rsplit(None, 1)[-1])
                    break

        # Successful requests by finished_reason - `length` means the answer was
        # truncated at max_tokens (a real signal of oversized batches / retries).
        if line.startswith("vllm:request_success_total{"):
            for reason in ("stop", "length", "abort", "error"):
                if f'finished_reason="{reason}"' in line:
                    with contextlib.suppress(ValueError, IndexError):
                        result[f"finished_{reason}"] = result.get(f"finished_{reason}", 0) + float(
                            line.rsplit(None, 1)[-1]
                        )
                    break

        # TTFT histogram buckets
        if line.startswith("vllm:time_to_first_token_seconds_bucket{"):
            bucket = _parse_bucket(line)
            if bucket:
                ttft_buckets.append(bucket)

        # TPOT histogram buckets
        if line.startswith("vllm:inter_token_latency_seconds_bucket{"):
            bucket = _parse_bucket(line)
            if bucket:
                tpot_buckets.append(bucket)

        # Queue time (sum/count for average)
        if line.startswith("vllm:request_queue_time_seconds_sum"):
            with contextlib.suppress(ValueError, IndexError):
                queue_sum = float(line.rsplit(None, 1)[-1])
        if line.startswith("vllm:request_queue_time_seconds_count"):
            with contextlib.suppress(ValueError, IndexError):
                queue_count = float(line.rsplit(None, 1)[-1])

    # Compute TTFT/TPOT percentiles from histogram buckets
    if ttft_buckets:
        result["ttft_p50"] = _percentile(ttft_buckets, 0.5)
        result["ttft_p99"] = _percentile(ttft_buckets, 0.99)

    if tpot_buckets:
        result["tpot_p50"] = _percentile(tpot_buckets, 0.5)
        result["tpot_p99"] = _percentile(tpot_buckets, 0.99)

    # Average queue time
    if queue_count > 0:
        result["queue_time_avg"] = queue_sum / queue_count

    # Prefix cache hit rate
    queries = result.get("prefix_cache_queries", 0)
    hits = result.get("prefix_cache_hits", 0)
    result["prefix_cache_hit_pct"] = (hits / queries * 100) if queries > 0 else 0

    # Token rates (delta from previous scrape)
    if _prev_ts > 0:
        dt = now - _prev_ts
        if dt > 0.5:
            for counter_key, rate_key in [
                ("prompt_tokens_total", "prompt_tps"),
                ("gen_tokens_total", "gen_tps"),
            ]:
                cur = result.get(counter_key, 0)
                prev = _prev.get(counter_key, cur)
                result[rate_key] = max(0, (cur - prev) / dt)

    _prev = {k: v for k, v in result.items() if k.endswith("_total")}
    _prev_ts = now

    # Total successful requests
    result["total_requests"] = int(result.get("request_success", 0))

    return result


# ── nv-monitor Prometheus scraper ────────────────────────────────
#
# nv-monitor (https://github.com/wentbackward/nv-monitor) is a single-file
# C TUI for GB10 / DGX Spark. `autosre start` launches it headless with
# `-n -p 9100` (see cli.py:153), so the default scrape URL matches that
# port. Metrics surface GB10-specific signals - unified-memory swap
# pressure, X725/X925 big.LITTLE CPU usage, GPU util/temp/power -
# none of which vLLM's /metrics exposes.


def nv_monitor_metrics(url: str = "http://localhost:9100/metrics") -> dict[str, float]:
    """Scrape nv-monitor /metrics and return the GB10 system snapshot.

    Returns keys (all floats):
      gpu_util_pct, gpu_temp_c, gpu_power_w, gpu_clock_mhz,
      cpu_util_pct, cpu_temp_c, cpu_freq_mhz,
      ram_used_gb, ram_total_gb, swap_used_gb, swap_total_gb,
      load_1m

    Returns {} on any scrape failure so the caller can render a
    "not-running" hint without raising. Same contract as vllm_metrics()
    above.
    """
    try:
        resp = httpx.get(url, timeout=2)
        lines = resp.text.splitlines()
    except Exception:
        return {}

    out: dict[str, float] = {}
    bytes_to_gb = 1 / (1024**3)

    # Map of (prefix, label_filter, output_key, scale). label_filter is
    # a substring required in the metric labels block; None means no
    # filter. scale is multiplied into the value before storing.
    handlers: list[tuple[str, str | None, str, float]] = [
        ("nv_gpu_utilization_percent", None, "gpu_util_pct", 1.0),
        ("nv_gpu_temperature_celsius", None, "gpu_temp_c", 1.0),
        ("nv_gpu_power_watts", None, "gpu_power_w", 1.0),
        ("nv_gpu_clock_mhz", 'type="graphics"', "gpu_clock_mhz", 1.0),
        ("nv_cpu_usage_percent", 'cpu="overall"', "cpu_util_pct", 1.0),
        ("nv_cpu_temperature_celsius", None, "cpu_temp_c", 1.0),
        ("nv_cpu_frequency_mhz", None, "cpu_freq_mhz", 1.0),
        ("nv_memory_used_bytes", None, "ram_used_gb", bytes_to_gb),
        ("nv_memory_total_bytes", None, "ram_total_gb", bytes_to_gb),
        ("nv_swap_used_bytes", None, "swap_used_gb", bytes_to_gb),
        ("nv_swap_total_bytes", None, "swap_total_gb", bytes_to_gb),
        ("nv_load_average", 'interval="1m"', "load_1m", 1.0),
    ]

    for line in lines:
        if line.startswith("#") or not line.strip():
            continue
        for prefix, label_filter, key, scale in handlers:
            if not line.startswith(prefix):
                continue
            if label_filter and label_filter not in line:
                continue
            try:
                out[key] = float(line.rsplit(None, 1)[-1]) * scale
            except ValueError, IndexError:
                pass
            break

    return out


def _parse_bucket(line: str) -> tuple[float, float] | None:
    """Parse a Prometheus histogram bucket line → (le, count)."""
    try:
        le_start = line.index('le="') + 4
        le_end = line.index('"', le_start)
        le_str = line[le_start:le_end]
        le = float("inf") if le_str == "+Inf" else float(le_str)
        count = float(line.rsplit(None, 1)[-1])
        return (le, count)
    except ValueError, IndexError:
        return None


def _percentile(buckets: list[tuple[float, float]], p: float) -> float:
    """Estimate percentile from histogram buckets via linear interpolation."""
    if not buckets:
        return 0.0

    buckets = sorted(buckets, key=lambda x: x[0])

    # Total count is the +Inf bucket (or last bucket)
    total = buckets[-1][1]
    if total == 0:
        return 0.0

    target = total * p
    prev_le = 0.0
    prev_count = 0.0

    for le, count in buckets:
        if count >= target:
            # Interpolate within this bucket
            if count == prev_count:
                return le
            fraction = (target - prev_count) / (count - prev_count)
            return prev_le + fraction * (le - prev_le)
        prev_le = le
        prev_count = count

    # Fallback: return the last finite bucket boundary
    for le, _ in reversed(buckets):
        if le != float("inf"):
            return le
    return 0.0
