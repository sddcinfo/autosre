"""CI drift gate: the dedicated coding recipe and the k3s coding values overlay
must agree on every vLLM knob. Under k3s the pod reads values-coding.yaml; the
recipe is the documented source-of-truth. If they diverge, the bench/baseline
no longer describe what actually runs - so fail loudly here.
"""

from __future__ import annotations

from pathlib import Path

import yaml

_REPO = Path(__file__).resolve().parents[1]
_RECIPE = _REPO / "autosre" / "backends" / "recipes" / "qwen3.6-35b-a3b-fp8-coding.yaml"
# fp8-coding.yaml deliberately omits docker_image ("managed in values.yaml, not
# pinned here to avoid a second source of truth"); the shared fp8 recipe is the
# one place that actually pins the digest, so the image check compares against it.
_SHARED_RECIPE = _REPO / "autosre" / "backends" / "recipes" / "qwen3.6-35b-a3b-fp8.yaml"
_BASE_VALUES = _REPO / "helm" / "autosre" / "values.yaml"
_VALUES = _REPO / "helm" / "autosre" / "values-coding.yaml"


def _load(p: Path) -> dict:
    return yaml.safe_load(p.read_text())


def _bare_digest(docker_image: str) -> str:
    """Extract the bare sha256:... digest from a recipe's repo@sha256:... form."""
    return docker_image.rsplit("@", 1)[-1]


def test_coding_recipe_and_overlay_agree() -> None:
    recipe = _load(_RECIPE)
    base = _load(_BASE_VALUES)
    overlay = _load(_VALUES)
    model = overlay["vllm"]["model"]

    # numeric knobs (recipe uses native types; helm values are strings)
    assert float(recipe["gpu_memory_utilization"]) == float(model["gpuMemoryUtilization"])
    assert int(recipe["max_num_seqs"]) == int(model["maxNumSeqs"])
    assert int(recipe["max_num_batched_tokens"]) == int(model["maxNumBatchedTokens"])
    assert recipe["kv_cache_dtype"] == model["kvCacheDtype"]

    # preempt disabled in both
    assert recipe["preempt"]["enabled"] is False
    assert overlay["vllm"]["preempt"]["enabled"] is False

    # extra_args identical set, and neither carries priority scheduling
    assert set(recipe["extra_args"]) == set(model["extraArgs"])
    assert not any("scheduling-policy" in a for a in recipe["extra_args"])

    # MERGED effective values: the coding overlay only overrides the knobs
    # above, so model_id/image digest/quantization/env are INHERITED from
    # base values.yaml. Validate the effective config (overlay wins where
    # present, base fills the rest), not just the overlay's own keys.
    assert "id" not in model
    assert "quantization" not in model
    base_model = base["vllm"]["model"]
    assert base_model["id"] == recipe["model_id"]
    assert base_model["quantization"] == recipe["quantization"]
    shared_recipe = _load(_SHARED_RECIPE)
    assert base["images"]["vllm"]["digest"] == _bare_digest(shared_recipe["docker_image"])

    assert "env" not in overlay["vllm"]
    base_env = base["vllm"].get("env", {})
    for key, val in recipe.get("env", {}).items():
        assert base_env.get(key) == val, f"recipe env {key}={val!r} missing/diverged in base values"


def test_coding_profile_is_dedicated_not_shared() -> None:
    """Guard the premise: the dedicated profile must reclaim headroom + drop
    preemption vs the shared production recipe (else it isn't 'dedicated')."""
    recipe = _load(_RECIPE)
    shared = _load(_REPO / "autosre" / "backends" / "recipes" / "qwen3.6-35b-a3b-fp8.yaml")
    assert float(recipe["gpu_memory_utilization"]) > float(shared["gpu_memory_utilization"])
    assert int(recipe["max_num_seqs"]) >= int(shared["max_num_seqs"])
    assert recipe["preempt"]["enabled"] is False
    assert any("scheduling-policy" in a for a in shared["extra_args"])  # shared keeps preemption
