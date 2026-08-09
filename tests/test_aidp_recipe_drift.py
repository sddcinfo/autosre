"""CI drift gate: the aidp recipe and the k3s aidp values overlay must agree
on every vLLM knob. Under k3s the pod reads values-aidp.yaml; the recipe is
the documented source-of-truth. If they diverge, the demo no longer runs what
the docs claim - so fail loudly here.
"""

from __future__ import annotations

from pathlib import Path

import yaml

_REPO = Path(__file__).resolve().parents[1]
_RECIPE = _REPO / "autosre" / "backends" / "recipes" / "qwen3.6-35b-a3b-nvfp4-aidp.yaml"
_VALUES = _REPO / "helm" / "autosre" / "values-aidp.yaml"

# No recipe carries the bare NVFP4 digest: nvfp4-aidp.yaml omits docker_image
# ("managed in values.yaml, not pinned here"), and the shared nvfp4.yaml recipe
# only tag-pins (no @sha256:...). This is the verified NVFP4 v0.24.0 image
# digest the AIDP overlay explicitly carries, confirmed in k3s containerd.
_NVFP4_DIGEST = "sha256:a077e08c038ab513e3c663f1b11f207c8673a0a004a58f7f58cc36754fe7aeb6"


def _load(p: Path) -> dict:
    return yaml.safe_load(p.read_text())


def test_aidp_recipe_and_overlay_agree() -> None:
    recipe = _load(_RECIPE)
    overlay = _load(_VALUES)
    model = overlay["vllm"]["model"]

    # numeric knobs (recipe uses native types; helm values are strings)
    assert float(recipe["gpu_memory_utilization"]) == float(model["gpuMemoryUtilization"])
    assert int(recipe["max_num_seqs"]) == int(model["maxNumSeqs"])
    assert int(recipe["max_num_batched_tokens"]) == int(model["maxNumBatchedTokens"])
    assert recipe["kv_cache_dtype"] == model["kvCacheDtype"]
    assert int(recipe["max_model_len"]) == int(model["maxModelLen"])

    # preempt disabled in both
    assert recipe["preempt"]["enabled"] is False
    assert overlay["vllm"]["preempt"]["enabled"] is False

    # extra_args identical set, and neither carries priority scheduling
    assert set(recipe["extra_args"]) == set(model["extraArgs"])
    assert not any("scheduling-policy" in a for a in recipe["extra_args"])

    # The base values.yaml revert to FP8 does NOT leak into aidp: this
    # overlay now explicitly pins model_id/image digest/quantization/env to
    # NVFP4, isolated from base. Validate the overlay's own explicit values
    # (not merged-from-base, since aidp overrides all of these directly).
    assert model["id"] == recipe["model_id"]
    assert model["quantization"] == recipe["quantization"]
    assert overlay["images"]["vllm"]["digest"] == _NVFP4_DIGEST

    overlay_env = overlay["vllm"].get("env", {})
    for key, val in recipe.get("env", {}).items():
        assert overlay_env.get(key) == val, f"recipe env {key}={val!r} missing/diverged in overlay"


def test_aidp_profile_shrinks_the_claim() -> None:
    """Guard the premise: aidp mode SHRINKS the vLLM so the data stack fits
    the unified pool, and must restate a bootable max_model_len (the shared
    262144 cannot fit in a 0.40 KV pool and vLLM refuses to start)."""
    recipe = _load(_RECIPE)
    shared = _load(_REPO / "autosre" / "backends" / "recipes" / "qwen3.6-35b-a3b-fp8.yaml")
    overlay = _load(_VALUES)
    assert float(recipe["gpu_memory_utilization"]) < float(shared["gpu_memory_utilization"])
    assert int(recipe["max_model_len"]) < int(shared["max_model_len"])
    assert recipe["preempt"]["enabled"] is False
    # base and AIDP now intentionally differ (base reverted to FP8, AIDP stays
    # pinned to NVFP4); the aidp recipe must instead match the AIDP overlay's
    # own now-explicit pinned model_id.
    assert recipe["model_id"] == overlay["vllm"]["model"]["id"]


def test_aidp_overlay_disables_startup_gate() -> None:
    """Scribe is scaled to 0 in aidp mode; a non-empty waitForReady would hang
    the vLLM boot behind a service that is deliberately down."""
    overlay = _load(_VALUES)
    assert overlay["vllm"]["startupGate"]["waitForReady"] == []
