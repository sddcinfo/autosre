"""CI drift gate for SHARED mode: helm/autosre/values.yaml is what the k3s pod
actually renders (deployment-vllm.yaml consumes .Values.vllm.model.*), while the
recipe YAML under autosre/backends/recipes/ is the documented source-of-truth
that perf baselines and bench reports reference. If they diverge, an A/B result
no longer describes what actually runs - so fail loudly here.

The recipe is resolved by model id: whichever recipe declares the model_id that
values.yaml deploys is the one that must agree. That keeps the gate valid when a
candidate model (Gemma 4 trial, NVFP4 variant) is rolled: add its recipe, point
values at it, and this test follows automatically.

Companion to tests/test_coding_recipe_drift.py, which guards the dedicated
values-coding.yaml overlay the same way.
"""

from __future__ import annotations

from pathlib import Path

import yaml

_REPO = Path(__file__).resolve().parents[1]
_RECIPES_DIR = _REPO / "autosre" / "backends" / "recipes"
_VALUES = _REPO / "helm" / "autosre" / "values.yaml"

# Profile-overlay recipes are guarded by their own drift tests
# (test_coding_recipe_drift.py, test_aidp_recipe_drift.py), not here.
_DEDICATED_RECIPES = {
    "qwen3.6-35b-a3b-fp8-coding.yaml",
    "qwen3.6-35b-a3b-nvfp4-coding.yaml",
    "qwen3.6-35b-a3b-nvfp4-aidp.yaml",
}


def _load(p: Path) -> dict:
    return yaml.safe_load(p.read_text())


def _shared_recipe_for(model_id: str) -> dict:
    candidates = [
        p
        for p in sorted(_RECIPES_DIR.glob("*.yaml"))
        if p.name not in _DEDICATED_RECIPES and _load(p).get("model_id") == model_id
    ]
    assert candidates, (
        f"values.yaml deploys {model_id!r} but no recipe in {_RECIPES_DIR} declares that "
        "model_id - add the recipe before (or with) the values change"
    )
    assert len(candidates) == 1, (
        f"multiple recipes declare model_id {model_id!r}: {[p.name for p in candidates]}"
    )
    return _load(candidates[0])


def test_shared_values_and_recipe_agree() -> None:
    values = _load(_VALUES)
    model = values["vllm"]["model"]
    recipe = _shared_recipe_for(model["id"])

    # numeric knobs (recipe uses native types; helm values are strings)
    assert int(recipe["max_model_len"]) == int(model["maxModelLen"])
    assert float(recipe["gpu_memory_utilization"]) == float(model["gpuMemoryUtilization"])
    assert int(recipe["max_num_seqs"]) == int(model["maxNumSeqs"])
    assert int(recipe["max_num_batched_tokens"]) == int(model["maxNumBatchedTokens"])

    # quantization surface; either side may legitimately omit a knob (e.g. a
    # baked-in NVFP4 checkpoint sets no --quantization, a Triton-attention
    # candidate sets no backend), but they must omit or set it TOGETHER.
    # An absent key and an explicit "" both mean "flag omitted" (the chart
    # template skips the flag for any falsy value).
    def _norm(v: object) -> object:
        return v or None

    assert _norm(recipe.get("kv_cache_dtype")) == _norm(model.get("kvCacheDtype"))
    assert _norm(recipe.get("quantization")) == _norm(model.get("quantization"))
    assert _norm(recipe.get("attention_backend")) == _norm(model.get("attentionBackend"))

    # extra_args identical set
    assert set(recipe["extra_args"]) == set(model["extraArgs"])

    # recipe env vars must all reach the pod (values may add k8s-only extras
    # like NVIDIA_VISIBLE_DEVICES on top)
    values_env = values["vllm"].get("env", {})
    for key, val in recipe.get("env", {}).items():
        assert values_env.get(key) == val, f"recipe env {key}={val!r} missing/diverged in values"


def test_shared_mode_keeps_translation_priority() -> None:
    """The shared deployment must preserve the translation-priority guarantee:
    priority scheduling flag + preempt patch enabled. A candidate recipe that
    drops either is a dedicated profile, not a shared one."""
    values = _load(_VALUES)
    model = values["vllm"]["model"]
    recipe = _shared_recipe_for(model["id"])

    assert any("scheduling-policy=priority" in a for a in model["extraArgs"])
    assert any("scheduling-policy=priority" in a for a in recipe["extra_args"])
    assert values["vllm"]["preempt"]["enabled"] is True
