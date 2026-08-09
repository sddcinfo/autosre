"""Best-effort GPU application-clock locking for the perf harness.

The FFAI-vs-vLLM GB10 benchmark showed that a trustworthy regression gate needs
the GPU pinned to a fixed clock (floor == ceiling) so boost/thermal drift does
not inflate run-to-run spread. This module locks the graphics clock around the
measured phases and restores it afterward.

Everything here is best-effort and never raises into the harness. If the box
does not support application-clock locking, or the privileged wrapper is not
installed, the run proceeds unlocked and records ``locked=False`` so the
baseline is self-describing.

Privileged writes (persistence / lock / reset) go through a single root-owned
wrapper (``deploy/example/autosre-gpu-clock``) invoked via ``sudo -n``. There is
no direct ``sudo nvidia-smi`` write path, so the only privileged surface is that
one validated wrapper. Read-only queries call ``nvidia-smi`` directly with no
sudo.

GB10 note: ``nvidia-smi --query-supported-clocks=graphics`` and
``-q -d SUPPORTED_CLOCKS`` both return ``N/A`` on the Grace-Blackwell part, so
the lock target is taken from the "Max Clocks / Graphics" line of
``nvidia-smi -q -d CLOCK`` rather than a discrete supported-clocks list.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

_NVIDIA_SMI = "nvidia-smi"
_WRAPPER_NAME = "autosre-gpu-clock"
# Fixed install locations checked when the wrapper is not on PATH.
_WRAPPER_FALLBACKS = ("/usr/local/sbin/autosre-gpu-clock", "/usr/local/bin/autosre-gpu-clock")
_QUERY_TIMEOUT = 5
_WRITE_TIMEOUT = 15

# "Max Clocks" / "Applications Clocks" etc. section headers in `-q -d CLOCK`.
_CLOCK_SECTIONS = frozenset(
    {
        "Clocks",
        "Applications Clocks",
        "Default Applications Clocks",
        "Max Clocks",
        "Deferred Clocks",
    }
)
_GRAPHICS_MHZ_RE = re.compile(r"^Graphics\s*:\s*(\d+)\s*MHz$")


@dataclass
class PriorClockState:
    """Snapshot of clock policy captured before we touch anything."""

    max_graphics_mhz: int | None = None
    applications_graphics_mhz: int | None = None
    persistence: bool | None = None


@dataclass
class LockResult:
    """Outcome of a lock attempt, merged into the run environment fingerprint."""

    requested: bool
    locked: bool = False
    mhz: int | None = None
    persistence: bool = False
    we_applied_lock: bool = False
    error: str | None = None


def _query(args: list[str]) -> str | None:
    """Run a read-only nvidia-smi query, returning stdout or None on any failure."""
    try:
        proc = subprocess.run(
            [_NVIDIA_SMI, *args],
            capture_output=True,
            text=True,
            timeout=_QUERY_TIMEOUT,
            check=False,
        )
    except subprocess.SubprocessError, OSError:
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout


def _parse_clock_sections(raw: str) -> dict[str, int]:
    """Map each clock section header to its Graphics MHz value.

    ``nvidia-smi -q -d CLOCK`` repeats a ``Graphics : NNNN MHz`` line under
    several section headers (Clocks, Applications Clocks, Max Clocks, ...); this
    keys the value by the section it appeared under so callers can pick the one
    they want without positional guessing.
    """
    sections: dict[str, int] = {}
    current: str | None = None
    for line in raw.splitlines():
        stripped = line.strip()
        if stripped in _CLOCK_SECTIONS:
            current = stripped
            continue
        match = _GRAPHICS_MHZ_RE.match(stripped)
        if match and current is not None:
            sections[current] = int(match.group(1))
    return sections


def _persistence_enabled(gpu_id: int) -> bool | None:
    out = _query([f"--id={gpu_id}", "--query-gpu=persistence_mode", "--format=csv,noheader"])
    if out is None:
        return None
    value = out.strip().lower()
    if value == "enabled":
        return True
    if value == "disabled":
        return False
    return None


def max_graphics_clock_mhz(gpu_id: int = 0) -> int | None:
    """Highest lockable graphics clock, parsed from the "Max Clocks" section.

    Returns None when the GPU does not report it (e.g. app-clock locking is
    unsupported), which callers treat as "record-only, do not lock".
    """
    raw = _query([f"--id={gpu_id}", "-q", "-d", "CLOCK"])
    if raw is None:
        return None
    return _parse_clock_sections(raw).get("Max Clocks")


def _capture_prior(gpu_id: int) -> PriorClockState:
    raw = _query([f"--id={gpu_id}", "-q", "-d", "CLOCK"])
    sections = _parse_clock_sections(raw) if raw else {}
    return PriorClockState(
        max_graphics_mhz=sections.get("Max Clocks"),
        applications_graphics_mhz=sections.get("Applications Clocks"),
        persistence=_persistence_enabled(gpu_id),
    )


def gpu_clock_state(gpu_id: int = 0) -> dict[str, object]:
    """Passive fingerprint data: the live graphics clock and throttle reasons.

    Read-only; safe to call regardless of whether a lock was applied. Values are
    None when nvidia-smi cannot report them (e.g. under emulation).
    """
    out = _query(
        [
            f"--id={gpu_id}",
            "--query-gpu=clocks.current.graphics,clocks_throttle_reasons.active",
            "--format=csv,noheader,nounits",
        ]
    )
    if out is None:
        return {"gpu_clock_actual_mhz": None, "gpu_throttle_reasons": None}
    parts = [p.strip() for p in out.strip().splitlines()[0].split(",")] if out.strip() else []
    actual_mhz: int | None = None
    if parts and parts[0].isdigit():
        actual_mhz = int(parts[0])
    throttle = parts[1] if len(parts) > 1 else None
    return {"gpu_clock_actual_mhz": actual_mhz, "gpu_throttle_reasons": throttle}


def _wrapper_path() -> str | None:
    """Resolve the privileged clock wrapper, or None when it is not installed."""
    override = os.environ.get("AUTOSRE_GPU_CLOCK_WRAPPER")
    if override:
        return override if Path(override).is_file() else None
    found = shutil.which(_WRAPPER_NAME)
    if found:
        return found
    for candidate in _WRAPPER_FALLBACKS:
        if Path(candidate).is_file():
            return candidate
    return None


def _wrapper_write(subcmd: list[str]) -> tuple[bool, str | None]:
    """Invoke `sudo -n <wrapper> <subcmd>`; the ONLY privileged path here."""
    wrapper = _wrapper_path()
    if wrapper is None:
        return False, "clock wrapper not installed (see deploy/example/autosre-gpu-clock)"
    try:
        proc = subprocess.run(
            ["sudo", "-n", wrapper, *subcmd],
            capture_output=True,
            text=True,
            timeout=_WRITE_TIMEOUT,
            check=False,
        )
    except (subprocess.SubprocessError, OSError) as exc:
        return False, str(exc)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
        return False, detail
    return True, None


def lock_gpu_clocks(mhz: int | None, gpu_id: int = 0) -> LockResult:
    """Pin the graphics clock to a fixed value for the duration of a perf run.

    ``mhz=None`` auto-selects the GPU's max graphics clock. All writes go through
    the wrapper; on any failure (wrapper absent, no passwordless sudo, driver
    rejects the clock, GPU cannot report a max) this returns ``locked=False``
    with a reason and the run proceeds unlocked. ``we_applied_lock`` is True only
    when the lock write actually succeeded, so :func:`reset_gpu_clocks` never
    touches a lock this run did not set.
    """
    prior = _capture_prior(gpu_id)
    target = mhz if mhz is not None else prior.max_graphics_mhz
    if target is None:
        return LockResult(
            requested=True,
            error="GPU does not report a max graphics clock; app-clock locking unsupported",
        )

    # Persistence keeps the driver resident so the lock is not dropped between
    # requests. Best-effort: a persistence failure does not abort the lock.
    persist_ok, _ = _wrapper_write(["persist"])

    locked_ok, err = _wrapper_write(["lock", str(target)])
    if not locked_ok:
        # A rejected max means record-only for this run; do not silently retry a
        # lower clock (that would produce a baseline nobody chose).
        return LockResult(requested=True, mhz=target, persistence=persist_ok, error=err)

    return LockResult(
        requested=True,
        locked=True,
        mhz=target,
        persistence=persist_ok,
        we_applied_lock=True,
    )


def reset_gpu_clocks(result: LockResult) -> None:
    """Restore the default dynamic-clock policy, but only for a lock we applied.

    Guarded by ``we_applied_lock`` so a pre-existing lock set by another operator
    or service is never cleared. The wrapper maps ``reset`` to
    ``nvidia-smi --id=0 -rgc`` (back to default boost behaviour, which is the
    prior state in the normal single-owner case). Best-effort and never raises.
    """
    if not result.we_applied_lock:
        return
    _wrapper_write(["reset"])
