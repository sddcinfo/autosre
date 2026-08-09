#!/usr/bin/env python3
"""Orchestrator for the NVFP4 + MTP dedicated-mode spike (see plan bright-shimmying-hippo).

One config per invocation so each boot runs under active watch and a single attempt.
Safety:
  * vacate/restore go through the DURABLE dedicated latch (autosre.dedicated.up_spike /
    down / promote_spike) so a crash or reboot never strands the box at 0 replicas.
  * a background memory/load watchdog tears the challenger down on unified-memory / swap /
    load breach (the MTP host-OOM guard) rather than racing a host hang.
  * loopback is never used for measured runs; the harness hits the dynamic ClusterIP.

Subcommands:
  status                       latch + pods + GPU procs + host mem
  vacate                       scale scribe+vLLM to 0, wait-for-delete (latched)
  run --config <id> [--util U] boot one challenger, measure, tear down, write a report
  campaign --config <id>       full lifecycle in one process: vacate, apply, gate,
                               capture, then HOLD the challenger up for external evals
  campaign-unit --config <id>  print the systemd-run line for a transient campaign unit
  reap                         idempotent cleanup: delete staging, restore shared baseline
  restore                      restore shared FP8 (reject path)
  promote --tag --model --util promote the winning shared-production NVFP4 variant
  score --ref F --cand F       offline first-token cosine (generation already saved)
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import shlex
import signal
import subprocess
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import spike_quality  # noqa: E402
import staging  # noqa: E402
import yaml  # noqa: E402

from autosre import dedicated  # noqa: E402

REGISTRY = HERE / "configs.yaml"
# Default target for `promote` (overridable via --model / --tag).
NVFP4_MODEL = "nvidia/Qwen3.6-35B-A3B-NVFP4"
PROMOTE_TAG = "v0.24.0-aarch64-cu129-ubuntu2404"


def _load_registry() -> dict:
    return yaml.safe_load(REGISTRY.read_text())


def config_keys() -> list[str]:
    return list(_load_registry().get("configs", {}))


def config_meta(config: str) -> dict:
    """The raw registry entry for a config (for campaign-only knobs the StagingSpec does
    not carry, e.g. accepted_moe_backend)."""
    return _load_registry().get("configs", {}).get(config, {})


def _apply_overrides(args: list[str], overrides: dict[str, str]) -> list[str]:
    """REPLACE a matching ``--flag=value`` or ``(--flag, value)`` pair in ``args`` with
    the override value, for every flag in ``overrides``. Used to swap a base_args flag per
    config (e.g. the qwen3 tool-call/reasoning parsers to poolside_v1) deterministically,
    instead of appending a duplicate and trusting argparse last-wins (unreliable across
    vLLM versions). An override for a flag not already present is appended in
    ``--flag=value`` form."""
    out = list(args)
    for flag, value in overrides.items():
        matched = False
        i = 0
        while i < len(out):
            tok = out[i]
            if tok == flag and i + 1 < len(out):
                out[i + 1] = value
                matched = True
                i += 2
                continue
            if tok.startswith(f"{flag}="):
                out[i] = f"{flag}={value}"
                matched = True
            i += 1
        if not matched:
            out.append(f"{flag}={value}")
    return out


def build_spec(config: str, util_override: str | None) -> staging.StagingSpec:
    """Build a challenger spec from the data-driven registry (configs.yaml).

    The next spike adds an entry there, not code here. Args mirror the dedicated
    single-tenant overlay (no --scheduling-policy=priority, no preempt patch)."""
    reg = _load_registry()
    d = reg["defaults"]
    configs = reg["configs"]
    if config not in configs:
        raise SystemExit(f"unknown config {config}; known: {list(configs)}")
    c = configs[config]
    util = util_override or c.get("util") or d["util"]
    args = [
        "--tensor-parallel-size", "1",
        "--max-model-len", str(c.get("max_model_len", d["max_model_len"])),
        "--gpu-memory-utilization", str(util),
        "--kv-cache-dtype", str(c.get("kv_cache_dtype", d["kv_cache_dtype"])),
        "--max-num-seqs", str(c.get("max_num_seqs", d["max_num_seqs"])),
        "--max-num-batched-tokens", str(c.get("max_num_batched_tokens", d["max_num_batched_tokens"])),
        "--attention-backend", str(c.get("attention_backend", d["attention_backend"])),
    ]
    quant = c.get("quantization", "")
    if quant:  # empty => omit (NVFP4 auto-detect)
        args += ["--quantization", str(quant)]
    args += [str(a) for a in d.get("base_args", [])]
    args += [str(a) for a in c.get("extra_args", [])]
    overrides = c.get("override_args") or {}
    if overrides:
        args = _apply_overrides(args, {str(k): str(v) for k, v in overrides.items()})
    env = dict(d.get("env", {}))
    env.update(c.get("env", {}))
    return staging.StagingSpec(
        label=config,
        image=d["images"][c["image"]],
        model_id=d["models"][c["model"]],
        args=args,
        env=env,
        mem_limit=str(c.get("mem_limit", d["mem_limit"])),
    )


# ── host telemetry + watchdog ──────────────────────────────────────────────


def _meminfo() -> dict[str, int]:
    out: dict[str, int] = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].endswith(":"):
            out[parts[0][:-1]] = int(parts[1])  # kB
    return out


def _load1() -> float:
    return float(Path("/proc/loadavg").read_text().split()[0])


def host_state() -> dict[str, float]:
    mi = _meminfo()
    swap_used = mi.get("SwapTotal", 0) - mi.get("SwapFree", 0)
    return {
        "mem_available_gb": round(mi.get("MemAvailable", 0) / 1024 / 1024, 2),
        "swap_used_gb": round(swap_used / 1024 / 1024, 2),
        "load1": _load1(),
    }


class Watchdog(threading.Thread):
    """Tear the challenger down on unified-memory / swap / load breach. The MTP host-OOM
    guard: we avoid the crash path (eager, capped) AND still watch, tearing down before a
    hang rather than after."""

    def __init__(self, abort_mem_gb: float, abort_swap_growth_gb: float, abort_load: float):
        super().__init__(daemon=True)
        self.abort_mem_gb = abort_mem_gb
        self.abort_swap_growth_gb = abort_swap_growth_gb
        self.abort_load = abort_load
        self._stop = threading.Event()
        self.tripped = False
        self.reason = ""
        self.base_swap = host_state()["swap_used_gb"]

    def run(self) -> None:
        while not self._stop.wait(3.0):
            s = host_state()
            breach = None
            if s["mem_available_gb"] < self.abort_mem_gb:
                breach = f"MemAvailable {s['mem_available_gb']}GB < {self.abort_mem_gb}GB"
            elif s["swap_used_gb"] - self.base_swap > self.abort_swap_growth_gb:
                breach = f"swap grew {s['swap_used_gb'] - self.base_swap:.1f}GB"
            elif s["load1"] > self.abort_load:
                breach = f"load1 {s['load1']} > {self.abort_load}"
            if breach:
                self.tripped = True
                self.reason = breach
                print(f"\n[WATCHDOG] BREACH: {breach} -> tearing down challenger", flush=True)
                staging.teardown(timeout=120)
                self._stop.set()

    def stop(self) -> None:
        self._stop.set()


# ── subcommands ─────────────────────────────────────────────────────────────


def _runner() -> dedicated.LiveRunner:
    return dedicated.LiveRunner()


def cmd_status(_args: argparse.Namespace) -> int:
    latch = dedicated.read_latch()
    print(f"latch: mode={latch.mode} phase={latch.phase} snapshot_keys={list(latch.snapshot)}")
    print(f"host: {json.dumps(host_state())}")
    print(f"staging pod: {staging.pod_name() or '(none)'}  svc: {staging.base_url() or '(none)'}")
    return 0


def cmd_vacate(_args: argparse.Namespace) -> int:
    print("vacating GPU (scribe -> 0, vLLM -> 0, wait-for-delete)...")
    res = dedicated.up_spike(_runner())
    print(json.dumps(res, indent=2))
    return 0 if res.get("ok") else 1


def cmd_restore(_args: argparse.Namespace) -> int:
    print("restoring shared FP8 (dedicated down)...")
    res = dedicated.down(_runner())
    print(json.dumps(res, indent=2))
    return 0 if res.get("ok") else 1


# Env the NVFP4 shared variant needs on the stock 0.24.0 image (validated in the spike).
PROMOTE_ENV = {"VLLM_USE_DEEP_GEMM": "0"}


def cmd_promote(args: argparse.Namespace) -> int:
    print(f"promoting shared NVFP4 variant: tag={args.tag} model={args.model} util={args.util}")
    print(f"  keeping base controls (priority + preempt); extra env={PROMOTE_ENV}")
    res = dedicated.promote_spike(
        _runner(), image_tag=args.tag, model_id=args.model, gpu_mem_util=args.util,
        quantization=args.quantization, extra_env=PROMOTE_ENV,
    )
    print(json.dumps(res, indent=2))
    return 0 if res.get("ok") else 1


def _served_model_id(base_url: str) -> str | None:
    import urllib.request
    try:
        with urllib.request.urlopen(f"{base_url}/v1/models", timeout=10) as r:  # noqa: S310
            data = json.loads(r.read())
        served = data.get("data", [])
        return served[0]["id"] if served else None
    except Exception:
        return None


def _run_perf(base_url: str, model_id: str, duration: int) -> dict:
    from autosre.perf.harness import RunConfig
    from autosre.perf.harness import run as run_harness

    cfg = RunConfig(
        duration_seconds=duration,
        vllm_url=base_url,
        run_proxy_check=False,
        model_id=model_id,
        lock_clocks=True,
    )
    result = asyncio.run(run_harness(cfg))
    return result.to_json()


def _run_translation_gen(base_url: str, out_path: Path) -> bool:
    """Generate EN<->JA translations (no scoring) for offline BLEU/COMET after teardown.

    dump_runs auto-detects the served model id from /v1/models, so no --model needed."""
    corpus = HERE / "corpus" / "en_ja_meeting_v2.jsonl"
    cmd = [
        sys.executable, str(HERE / "translation_benchmark.py"),
        "--no-score",
        "--url", base_url,
        "--corpus", str(corpus),
        "--output", str(out_path),
    ]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=900, check=False)
        if p.returncode != 0:
            print(f"[warn] translation gen rc={p.returncode}: {(p.stderr or p.stdout)[-400:]}")
        return p.returncode == 0
    except Exception as e:
        print(f"[warn] translation gen failed: {e}")
        return False


def cmd_run(args: argparse.Namespace) -> int:
    latch = dedicated.read_latch()
    if latch.mode != "spike":
        print(f"refusing: latch mode={latch.mode} (run `vacate` first).", file=sys.stderr)
        return 2
    if staging.pod_name():
        print("refusing: a staging pod already exists; run teardown/restore first.",
              file=sys.stderr)
        return 2

    spec = build_spec(args.config, args.util)
    report: dict = {
        "config": args.config, "util": args.util or "(default)", "image": spec.image,
        "model_id": spec.model_id, "args": spec.args, "pre_host": host_state(),
    }
    print(f"=== run {args.config}: {spec.image} / {spec.model_id} (util {args.util or 'default'})")

    wd = Watchdog(args.abort_mem_gb, args.abort_swap_growth_gb, args.abort_load)
    wd.start()
    try:
        ok, msg = staging.apply(spec)
        if not ok:
            report["error"] = f"apply failed: {msg[:300]}"
            return _finish(report, args, failed=True)
        print(f"applied; waiting for /health (timeout {args.boot_timeout}s)...")
        ready, url = staging.wait_ready(timeout=args.boot_timeout)
        report["cluster_ip"] = staging.cluster_ip()
        report["ready"] = ready
        boot_log = staging.logs()
        report["memory"] = staging.parse_memory(boot_log)
        report["fp4_nan"] = staging.log_has_fp4_nan(boot_log)
        report["lm_head_ok"] = ("lm_head" not in boot_log) or (
            "no module or parameter named 'lm_head" not in boot_log
        )
        report["log_tail"] = boot_log[-2500:]
        if wd.tripped:
            report["error"] = f"watchdog abort: {wd.reason}"
            return _finish(report, args, failed=True)
        if not ready:
            report["error"] = "did not become ready"
            return _finish(report, args, failed=True)

        report["steady_host"] = host_state()
        model_id = _served_model_id(url) or spec.model_id
        report["served_model_id"] = model_id

        print("running perf harness (clock-locked)...")
        report["perf"] = _run_perf(url, model_id, args.duration)

        print("capturing first-token logprobs...")
        ft = spike_quality.capture_first_token(url, model_id)
        (HERE / "outputs" / f"{args.config}.firsttoken.json").write_text(json.dumps(ft, indent=2))

        print("generating translations for offline BLEU...")
        _run_translation_gen(url, HERE / "outputs" / f"{args.config}.translate.jsonl")

        return _finish(report, args, failed=False)
    finally:
        wd.stop()
        print("tearing down challenger...")
        staging.teardown()


def _write_report(report: dict, args: argparse.Namespace, *, ok: bool) -> None:
    report["ok"] = ok
    report["finished_host"] = host_state()
    out = HERE / "reports" / f"{args.config}.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"wrote {out}  (ok={ok})")
    if report.get("memory"):
        print(f"memory: {json.dumps(report['memory'])}")


def _finish(report: dict, args: argparse.Namespace, *, failed: bool) -> int:
    _write_report(report, args, ok=not failed)
    return 1 if failed else 0


# ── campaign lifecycle (hold-open + reap) ────────────────────────────────────

# Set by SIGTERM (systemctl stop of a transient campaign unit) so the HOLD loop wakes
# and releases, letting the campaign's finally reap cleanly. A SIGKILL cannot run the
# finally at all; the transient unit's ExecStopPost=reap (see cmd_campaign_unit) is the
# backstop for that path.
_HOLD_STOP = threading.Event()


def _on_sigterm(_signum: int, _frame: object) -> None:
    _HOLD_STOP.set()


def _do_reap(runner: dedicated.Runner) -> dict:
    """Idempotent cleanup for a spike/campaign: delete the throwaway staging (recorded
    targets, else the well-known names) and wait for its pod to drain, then restore the
    shared baseline via the latch (dedicated.down()). A safe no-op when the latch is
    already shared and no staging exists."""
    latch = dedicated.read_latch()
    staging.teardown()
    res = dedicated.down(runner)
    return {"prev_mode": latch.mode, "down": res}


def cmd_reap(_args: argparse.Namespace) -> int:
    res = _do_reap(_runner())
    print(json.dumps(res, indent=2))
    return 0


def _hold(wd: Watchdog, args: argparse.Namespace, report: dict) -> int:
    """Keep the challenger up for external evals until SIGTERM or the stop-file appears.
    The watchdog stays active; a breach ends the hold with a nonzero exit immediately.
    Teardown+restore is the caller's finally (the reap path), so ANY exit cleans up."""
    stop_file = Path(args.stop_file)
    print(
        f"HOLD: challenger live at {report.get('cluster_ip')}:{staging.PORT} for external "
        f"evals.\n  release with: touch {stop_file}   (or SIGTERM / stop the unit)"
    )
    while True:
        if wd.tripped:
            report["error"] = f"watchdog abort during hold: {wd.reason}"
            _write_report(report, args, ok=False)
            return 1
        if _HOLD_STOP.is_set() or stop_file.exists():
            with contextlib.suppress(OSError):
                stop_file.unlink()
            print("hold released; reaping.")
            return 0
        _HOLD_STOP.wait(5.0)


def cmd_campaign(args: argparse.Namespace) -> int:
    """Own the COMPLETE challenger lifecycle in one process: vacate (up_spike) -> record
    staging in the latch -> apply + wait ready -> readiness + backend-assertion gates ->
    captures -> HOLD open for external evals -> reap on exit (finally, same path as
    `reap`). Perf is skipped by default (driven externally); pass --no-skip-perf to run
    it in-process."""
    accepted = config_meta(args.config).get("accepted_moe_backend")
    if staging.pod_name():
        print("refusing: a staging pod already exists; run `reap` first.", file=sys.stderr)
        return 2

    spec = build_spec(args.config, args.util)
    report: dict = {
        "config": args.config, "util": args.util or "(default)", "image": spec.image,
        "model_id": spec.model_id, "args": spec.args, "pre_host": host_state(),
        "accepted_moe_backend": accepted, "campaign": True,
    }
    print(f"=== campaign {args.config}: {spec.image} / {spec.model_id}")

    print("vacating GPU (scribe -> 0, vLLM -> 0, wait-for-delete)...")
    vac = dedicated.up_spike(_runner())
    if not vac.get("ok"):
        report["error"] = f"vacate failed: {json.dumps(vac)[:300]}"
        return _finish(report, args, failed=True)
    # Record the staging targets in the latch BEFORE creating them: a crash or reboot
    # between apply and teardown then still reaps (down() deletes them first).
    dedicated.record_spike_staging(staging.staging_targets())

    signal.signal(signal.SIGTERM, _on_sigterm)
    wd = Watchdog(args.abort_mem_gb, args.abort_swap_growth_gb, args.abort_load)
    wd.start()
    try:
        ok, msg = staging.apply(spec)
        if not ok:
            report["error"] = f"apply failed: {msg[:300]}"
            return _finish(report, args, failed=True)
        print(f"applied; waiting for /health (timeout {args.boot_timeout}s)...")
        ready, url = staging.wait_ready(timeout=args.boot_timeout)
        report["cluster_ip"] = staging.cluster_ip()
        report["ready"] = ready
        boot_log = staging.logs()
        report["memory"] = staging.parse_memory(boot_log)
        report["fp4_nan"] = staging.log_has_fp4_nan(boot_log)
        report["lm_head_ok"] = ("lm_head" not in boot_log) or (
            "no module or parameter named 'lm_head" not in boot_log
        )
        backends = staging.parse_backends(boot_log)
        report["backends"] = backends
        report["log_tail"] = boot_log[-2500:]
        if wd.tripped:
            report["error"] = f"watchdog abort: {wd.reason}"
            return _finish(report, args, failed=True)
        if not ready:
            report["error"] = "did not become ready"
            return _finish(report, args, failed=True)
        # A config that declares an accepted MoE backend must actually run it: a silent
        # fallback (e.g. flashinfer -> marlin on a build without sm_121 tensor cores)
        # invalidates the A/B, so abort with the evidence lines already in the report.
        if accepted and backends.get("moe_backend") != accepted:
            report["error"] = (
                f"backend mismatch: accepted {accepted!r}, parsed {backends.get('moe_backend')!r}"
            )
            return _finish(report, args, failed=True)

        report["steady_host"] = host_state()
        model_id = _served_model_id(url) or spec.model_id
        report["served_model_id"] = model_id

        print("capturing first-token logprobs...")
        ft = spike_quality.capture_first_token(url, model_id)
        (HERE / "outputs" / f"{args.config}.firsttoken.json").write_text(json.dumps(ft, indent=2))

        print("generating translations for offline BLEU...")
        _run_translation_gen(url, HERE / "outputs" / f"{args.config}.translate.jsonl")

        if not args.skip_perf:
            print("running perf harness (clock-locked)...")
            report["perf"] = _run_perf(url, model_id, args.duration)

        _write_report(report, args, ok=True)
        return _hold(wd, args, report)
    finally:
        wd.stop()
        print("reaping (teardown challenger + restore shared baseline)...")
        _do_reap(_runner())


def cmd_campaign_unit(args: argparse.Namespace) -> int:
    """Print (do not run) the systemd-run line that launches a campaign as a transient
    unit whose ExecStopPost=reap fires cleanup on ANY exit, including SIGKILL (where the
    campaign's own finally cannot run). Absolute paths only."""
    py = sys.executable
    script = str(HERE / "run_spike.py")
    unit = f"spike-campaign-{args.config}"
    campaign_cmd = [py, script, "campaign", "--config", args.config]
    if args.util:
        campaign_cmd += ["--util", args.util]
    line = [
        "systemd-run", "--user", f"--unit={unit}", "--collect",
        # The stop path runs the reap's full helm restore (minutes); the 90s
        # DefaultTimeoutStopSec would SIGKILL ExecStopPost mid-restore.
        "--property", "TimeoutStopSec=1200",
        "--property", f"ExecStopPost={py} {script} reap",
        *campaign_cmd,
    ]
    print(" ".join(shlex.quote(tok) for tok in line))
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    ref = json.loads(Path(args.ref).read_text())
    cand = json.loads(Path(args.cand).read_text())
    summary, per = spike_quality.compare_first_token(ref, cand)
    print(json.dumps({"summary": summary}, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps({"summary": summary, "per_prompt": per}, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="NVFP4 + MTP dedicated-mode spike orchestrator")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status").set_defaults(fn=cmd_status)
    sub.add_parser("vacate").set_defaults(fn=cmd_vacate)
    sub.add_parser("restore").set_defaults(fn=cmd_restore)

    pr = sub.add_parser("run")
    pr.add_argument("--config", required=True, choices=config_keys())
    pr.add_argument("--util", default=None, help="override gpu_memory_utilization")
    pr.add_argument("--duration", type=int, default=45, help="seconds per measured phase")
    pr.add_argument("--boot-timeout", type=int, default=420)
    pr.add_argument("--abort-mem-gb", type=float, default=12.0)
    pr.add_argument("--abort-swap-growth-gb", type=float, default=2.0)
    pr.add_argument("--abort-load", type=float, default=150.0)
    pr.set_defaults(fn=cmd_run)

    pc = sub.add_parser(
        "campaign",
        help=(
            "full lifecycle in one process: vacate, apply, gate (readiness + backend "
            "assertion), capture, then HOLD the challenger up until SIGTERM or the "
            "stop-file; teardown+restore always runs on exit"
        ),
    )
    pc.add_argument("--config", required=True, choices=config_keys())
    pc.add_argument("--util", default=None, help="override gpu_memory_utilization")
    pc.add_argument(
        "--skip-perf",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="skip the perf harness (default: skipped; perf is driven externally). "
        "pass --no-skip-perf to run it in-process before the hold.",
    )
    pc.add_argument("--duration", type=int, default=45, help="seconds per measured perf phase")
    pc.add_argument("--boot-timeout", type=int, default=420)
    pc.add_argument(
        "--stop-file",
        default=str(HERE / "outputs" / "campaign.stop"),
        help="touch this file to release the HOLD and reap (default shown)",
    )
    pc.add_argument("--abort-mem-gb", type=float, default=12.0)
    pc.add_argument("--abort-swap-growth-gb", type=float, default=2.0)
    pc.add_argument("--abort-load", type=float, default=150.0)
    pc.set_defaults(fn=cmd_campaign)

    pcu = sub.add_parser(
        "campaign-unit",
        help="print the systemd-run line for a transient campaign unit (ExecStopPost=reap)",
    )
    pcu.add_argument("--config", required=True, choices=config_keys())
    pcu.add_argument("--util", default=None, help="override gpu_memory_utilization")
    pcu.set_defaults(fn=cmd_campaign_unit)

    sub.add_parser("reap", help="idempotent cleanup: delete staging, restore shared").set_defaults(
        fn=cmd_reap
    )

    pp = sub.add_parser("promote")
    pp.add_argument("--tag", default=PROMOTE_TAG)
    pp.add_argument("--model", default=NVFP4_MODEL)
    pp.add_argument("--util", required=True)
    pp.add_argument("--quantization", default="")
    pp.set_defaults(fn=cmd_promote)

    ps = sub.add_parser("score")
    ps.add_argument("--ref", required=True)
    ps.add_argument("--cand", required=True)
    ps.add_argument("--out", default=None)
    ps.set_defaults(fn=cmd_score)

    args = ap.parse_args()
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
