"""Unit tests for the dedicated-mode switch orchestration (autosre/dedicated.py),
using a FakeRunner so no live cluster is touched. Covers the transaction phases,
idempotency, the readiness gate, failure-atomicity, and snapshot-based restore.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from autosre import dedicated

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(autouse=True)
def _isolate_latch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dedicated, "_latch_path", lambda: tmp_path / "dedicated-mode.json")
    monkeypatch.setattr(dedicated, "_proxy_url", lambda: "http://fake:8011")
    # Keep these vLLM-transaction tests hermetic: a real /data autoswe chart on the
    # dev box would otherwise route the orchestrator reconcile down the helm path
    # (adding helm calls these assertions don't expect). The reconcile then uses the
    # label-scoped kubectl-scale fallback. The helm path has its own tests.
    monkeypatch.setattr(dedicated, "_autoswe_chart_dir", lambda: None)


class FakeRunner:
    def __init__(
        self,
        *,
        helm_rc: int = 0,
        http: bool = True,
        rollout_rc: int = 0,
        scribe: dict[str, int] | None = None,
        image: str = "vllm@sha256:dead",
        kubectl_fail_substr: str | None = None,
    ) -> None:
        self.calls: list[tuple] = []
        self.helm_rc = helm_rc
        self.http = http
        self.rollout_rc = rollout_rc
        self.scribe = (
            scribe
            if scribe is not None
            else {"meeting-scribe-tts": 1, "meeting-scribe-pyannote": 1}
        )
        self.image = image
        self.kubectl_fail_substr = kubectl_fail_substr

    def kubectl(self, *args: str) -> tuple[int, str]:
        self.calls.append(("kubectl", *args))
        a = " ".join(args)
        if self.kubectl_fail_substr and self.kubectl_fail_substr in a:
            return 1, "simulated kubectl failure"
        if "rollout" in a and "status" in a:
            return self.rollout_rc, ("" if self.rollout_rc == 0 else "timed out")
        if "meeting-scribe" in a and "jsonpath" in a and "metadata.name" in a:
            return 0, "\n".join(f"{k}={v}" for k, v in self.scribe.items())
        if _img_query(a):
            return 0, self.image
        return 0, ""

    def helm(self, *args: str) -> tuple[int, str]:
        self.calls.append(("helm", *args))
        return self.helm_rc, ("" if self.helm_rc == 0 else "helm failed")

    def systemctl(self, *args: str) -> tuple[int, str]:
        self.calls.append(("systemctl", *args))
        return 0, ""

    def http_ok(self, url: str) -> bool:
        self.calls.append(("http", url))
        return self.http


def _img_query(a: str) -> bool:
    return "autosre-vllm-local" in a and "containers[0].image" in a


def _verbs(runner: FakeRunner) -> list[str]:
    return [c[0] for c in runner.calls]


# ── up ──────────────────────────────────────────────────────────────────


def test_up_happy_path() -> None:
    r = FakeRunner()
    res = dedicated.up(r)
    assert res["ok"] and res["mode"] == "dedicated"
    # scribe scaled, helm coding upgrade, rollout + /v1/models gate, then latch flips
    assert any(c[0] == "kubectl" and "scale" in c and "--replicas=0" in c for c in r.calls)
    assert any(
        c[0] == "helm" and "upgrade" in c and any("values-coding" in str(x) for x in c)
        for c in r.calls
    )
    assert ("http", "http://fake:8011/v1/models") in r.calls
    latch = dedicated.read_latch()
    assert latch.mode == "dedicated" and latch.phase == "done"
    assert latch.snapshot["scribe_replicas"] == {
        "meeting-scribe-tts": 1,
        "meeting-scribe-pyannote": 1,
    }


def test_up_idempotent_noop() -> None:
    dedicated.write_latch(dedicated.Latch(mode="dedicated", phase="done"))
    r = FakeRunner()
    res = dedicated.up(r)
    assert res.get("noop") and res["mode"] == "dedicated"
    assert r.calls == []  # no cluster mutation


def test_up_readiness_failure_does_not_flip_latch() -> None:
    r = FakeRunner(http=False)  # /v1/models never returns 200
    res = dedicated.up(r)
    assert not res["ok"] and res["phase"] == "readiness"
    latch = dedicated.read_latch()
    assert latch.mode != "dedicated"  # stays recoverable
    assert latch.phase == "up:upgraded"


def test_up_helm_failure_atomic() -> None:
    r = FakeRunner(helm_rc=1)
    res = dedicated.up(r)
    assert not res["ok"] and res["phase"] == "helm_upgrade_coding"
    # txn record left at the prior completed phase (scribe already scaled)
    assert dedicated.read_latch().phase == "up:scribe_down"


def test_up_resume_reuses_snapshot_not_rescaled_scribe() -> None:
    # A prior up crashed mid-flight with scribe already at 0; the latch holds the
    # GOOD snapshot (scribe was 1). Re-running up must REUSE that snapshot, not
    # re-snapshot the now-zero scribe (else down would never restore scribe).
    dedicated.write_latch(
        dedicated.Latch(
            mode="shared",
            phase="up:scribe_down",
            snapshot={"scribe_replicas": {"meeting-scribe-tts": 3}, "vllm_image": "x"},
        )
    )
    r = FakeRunner(scribe={"meeting-scribe-tts": 0})  # live scribe now 0
    res = dedicated.up(r)
    assert res["ok"] and res["mode"] == "dedicated"
    # final latch keeps the RESUMED snapshot (tts:3), not the re-read tts:0
    assert dedicated.read_latch().snapshot["scribe_replicas"] == {"meeting-scribe-tts": 3}


def test_up_refuses_from_imagegen_baseline() -> None:
    # up() must enforce the same shared-baseline precondition as up_imagegen():
    # snapshotting from an imagegen latch would record scribe at 0 replicas as
    # the restore target and destroy the only faithful imagegen snapshot.
    dedicated.write_latch(
        dedicated.Latch(
            mode="imagegen",
            phase="done",
            snapshot={"scribe_replicas": {"meeting-scribe-tts": 1}, "vllm_replicas": 1},
        )
    )
    r = FakeRunner()
    res = dedicated.up(r)
    assert not res["ok"] and res["phase"] == "precondition"
    assert "shared baseline" in res["error"]
    # no cluster mutation, and the imagegen latch (incl. snapshot) survives
    assert all(c[0] != "helm" for c in r.calls)
    latch = dedicated.read_latch()
    assert latch.mode == "imagegen" and latch.snapshot["scribe_replicas"] == {
        "meeting-scribe-tts": 1
    }


def test_up_dry_run_no_mutation() -> None:
    r = FakeRunner()
    res = dedicated.up(r, dry_run=True)
    assert res["dry_run"] and "plan" in res
    assert all(
        c[0] not in ("helm", "systemctl") for c in r.calls
    )  # only read-only snapshot kubectl


# ── down ────────────────────────────────────────────────────────────────


def test_down_restores_and_stops_loop_first() -> None:
    dedicated.write_latch(
        dedicated.Latch(
            mode="dedicated", phase="done", snapshot={"scribe_replicas": {"meeting-scribe-tts": 2}}
        )
    )
    r = FakeRunner()
    res = dedicated.down(r)
    assert res["ok"] and res["mode"] == "shared"
    # loop stopped BEFORE the helm restore
    verbs = _verbs(r)
    assert verbs.index("systemctl") < verbs.index("helm")
    # scribe scaled back to the RECORDED replica count
    assert any(c[0] == "kubectl" and "scale" in c and "--replicas=2" in c for c in r.calls)
    assert dedicated.read_latch().mode == "shared"


def test_down_idempotent_noop() -> None:
    r = FakeRunner()
    res = dedicated.down(r)  # default latch is shared/done
    assert res.get("noop") and res["mode"] == "shared"
    assert r.calls == []


def test_down_scribe_restore_failure_is_resumable() -> None:
    # A nonzero rc on the scribe scale-back must surface as a resumable
    # failure, not be discarded behind ok=True with the snapshot destroyed.
    dedicated.write_latch(
        dedicated.Latch(
            mode="dedicated", phase="done", snapshot={"scribe_replicas": {"meeting-scribe-tts": 2}}
        )
    )
    r = FakeRunner(kubectl_fail_substr="--replicas=2")
    res = dedicated.down(r)
    assert not res["ok"] and res["phase"] == "restore_scribe"
    assert res["resumable"] is True
    # latch keeps the snapshot at down:restored so a re-run retries the restore
    latch = dedicated.read_latch()
    assert latch.phase == "down:restored"
    assert latch.snapshot["scribe_replicas"] == {"meeting-scribe-tts": 2}


# ── preempt patch injection (helm --set-file) ─────────────────────────────


def _helm_calls(runner: FakeRunner) -> list[tuple]:
    return [c for c in runner.calls if c[0] == "helm"]


def test_down_helm_restore_injects_preempt_patch() -> None:
    # values.yaml defaults vllm.preempt.patchPy to "" and the chart fails the
    # render without it, so the restore upgrade must stream the patch in from
    # its single source file or shared mode comes back without preemption.
    dedicated.write_latch(dedicated.Latch(mode="dedicated", phase="done", snapshot={}))
    r = FakeRunner()
    res = dedicated.down(r)
    assert res["ok"]
    (helm_call,) = _helm_calls(r)
    joined = " ".join(str(x) for x in helm_call)
    assert "--set-file" in helm_call
    assert "vllm.preempt.patchPy=" in joined
    assert "vllm_priority_preempt.py" in joined


def test_up_helm_upgrade_injects_preempt_patch() -> None:
    r = FakeRunner()
    res = dedicated.up(r)
    assert res["ok"]
    (helm_call,) = _helm_calls(r)
    joined = " ".join(str(x) for x in helm_call)
    assert "--set-file" in helm_call
    assert "vllm.preempt.patchPy=" in joined


def test_preempt_patch_source_exists() -> None:
    # The --set-file source must be the packaged single-source patch file.
    assert dedicated._PREEMPT_PY.is_file()


def _assert_helm_wait_timeout(helm_call: tuple) -> None:
    assert "--wait" in helm_call
    idx = helm_call.index("--timeout")
    assert helm_call[idx + 1] == dedicated._HELM_WAIT_TIMEOUT


def test_helm_wait_carries_explicit_timeout() -> None:
    # helm's default --wait timeout (300s) left ~30s of margin against a
    # measured NVFP4 cold start (271s PodScheduled -> Ready), so every waiting
    # upgrade must pin the explicit timeout or a slow boot fails the transition.
    r = FakeRunner()
    assert dedicated.up(r)["ok"]
    (helm_call,) = _helm_calls(r)
    _assert_helm_wait_timeout(helm_call)

    r = FakeRunner()
    assert dedicated.down(r)["ok"]
    (helm_call,) = _helm_calls(r)
    _assert_helm_wait_timeout(helm_call)

    dedicated.write_latch(dedicated.Latch(mode="spike", phase="done", snapshot={}))
    r = FakeRunner()
    assert dedicated.promote_spike(
        r, image_tag="t", model_id="m", gpu_mem_util="0.60", extra_env={"K": "0"}
    )["ok"]
    (helm_call,) = _helm_calls(r)
    _assert_helm_wait_timeout(helm_call)


# ── chart render guard (requires a helm binary) ───────────────────────────


def _helm_bin() -> str | None:
    import shutil

    return shutil.which("helm")


@pytest.mark.skipif(_helm_bin() is None, reason="helm not on PATH")
def test_chart_render_fails_without_preempt_patch() -> None:
    import subprocess

    p = subprocess.run(
        [str(_helm_bin()), "template", "autosre", str(dedicated._CHART)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p.returncode != 0
    assert "vllm.preempt.patchPy is empty" in (p.stdout + p.stderr)


@pytest.mark.skipif(_helm_bin() is None, reason="helm not on PATH")
def test_chart_render_succeeds_with_preempt_patch() -> None:
    import subprocess

    p = subprocess.run(
        [
            str(_helm_bin()),
            "template",
            "autosre",
            str(dedicated._CHART),
            *dedicated._preempt_set_file(),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p.returncode == 0, p.stdout + p.stderr
    assert "vllm_priority_preempt" in p.stdout


# ── reconcile (boot) ──────────────────────────────────────────────────────


def test_reconcile_dedicated_reasserts() -> None:
    dedicated.write_latch(dedicated.Latch(mode="dedicated", phase="done"))
    r = FakeRunner()
    res = dedicated.reconcile(r)
    # re-asserting dedicated drives up() to ready again
    assert res["ok"] and res["mode"] == "dedicated"


def test_reconcile_shared_noop() -> None:
    r = FakeRunner()
    res = dedicated.reconcile(r)
    assert res.get("noop")


def test_up_snapshot_kubectl_failure_fails_closed() -> None:
    """A failed replica read must fail the switch, not record an empty
    snapshot (which down() would 'restore' as nothing, leaving scribe at 0)."""
    r = FakeRunner(kubectl_fail_substr="metadata.name")
    res = dedicated.up(r)
    assert res["ok"] is False
    assert res["phase"] == "snapshot"
    assert res.get("resumable") is True
    # No mutation happened and the latch is untouched (shared baseline).
    assert not any(c[0] == "kubectl" and "scale" in c for c in r.calls)
    assert not any(c[0] == "helm" for c in r.calls)
    latch = dedicated.read_latch()
    assert latch.mode == "shared" and latch.phase == "done"


def test_up_imagegen_snapshot_kubectl_failure_fails_closed() -> None:
    r = FakeRunner(kubectl_fail_substr="metadata.name")
    res = dedicated.up_imagegen(r)
    assert res["ok"] is False
    assert res["phase"] == "snapshot"
    assert not any(c[0] == "kubectl" and "scale" in c for c in r.calls)
    assert dedicated.read_latch().mode == "shared"


def test_up_resume_skips_snapshot_even_if_kubectl_broken() -> None:
    """Resume reuses the recorded snapshot; a broken replica read must not
    block resuming a crashed up."""
    good_snap = {"scribe_replicas": {"meeting-scribe-tts": 1}, "vllm_image": "img"}
    dedicated.write_latch(
        dedicated.Latch(mode="shared", phase="up:scribe_down", snapshot=good_snap)
    )
    r = FakeRunner(kubectl_fail_substr="metadata.name")
    res = dedicated.up(r)
    assert res["ok"] and res["mode"] == "dedicated"
    assert dedicated.read_latch().snapshot == good_snap


def test_write_latch_is_durable(monkeypatch: pytest.MonkeyPatch) -> None:
    """write_latch must go through atomic_durable_write (temp + fsync +
    rename + dir fsync), not a bare write_text+replace."""
    import autosre.state as state_mod

    calls: list[tuple] = []
    real = state_mod.atomic_durable_write

    def recording(path, data):  # type: ignore[no-untyped-def]
        calls.append((path, data))
        real(path, data)

    monkeypatch.setattr(state_mod, "atomic_durable_write", recording)
    dedicated.write_latch(dedicated.Latch(mode="dedicated", phase="done", snapshot={"k": 1}))

    assert calls, "write_latch must delegate to atomic_durable_write"
    assert calls[0][0] == dedicated._latch_path()
    # Round-trips, and no temp leftovers next to the latch.
    latch = dedicated.read_latch()
    assert latch.mode == "dedicated" and latch.snapshot == {"k": 1}
    leftovers = [p for p in dedicated._latch_path().parent.iterdir() if ".tmp" in p.name]
    assert leftovers == []


def test_outer_timeout_outlives_kubectl_wait() -> None:
    """The subprocess kill timeout must exceed kubectl's own --timeout, else a
    long `kubectl wait` dies as a raw TimeoutExpired traceback instead of a
    structured phase error (2026-07-10 boot-repair wedge)."""
    args = ("wait", "--for=delete", "pod", "-n", "aidp", "--timeout=300s")
    assert dedicated._outer_timeout(args) == 330.0
    assert dedicated._outer_timeout(("get", "pods", "-n", "aidp")) == 120.0


def test_drain_gates_never_wait_on_terminal_pods() -> None:
    """Every namespace-wide drain gate must select non-terminal pods: Completed
    or evicted pods never self-delete and hold no memory."""
    dedicated.write_latch(dedicated.Latch(mode="shared", phase="done", snapshot={}))
    r = FakeRunner()
    res = dedicated.up_imagegen(r)
    assert res["ok"]
    waits = [c for c in r.calls if c[0] == "kubectl" and "--for=delete" in c and "-l" not in c]
    assert waits
    for c in waits:
        assert "--all" not in c
        assert dedicated.NON_TERMINAL_PODS in c
