# autosre vLLM recipes

A recipe is a YAML description of one vLLM serving configuration: model id,
memory budget, sequence limits, and extra flags. `autosre start --recipe <key>`
and the perf harness load recipes by `model_key` (see `__init__.py`).

The GB10 (Blackwell SM121, 128 GB unified memory) runs the production stack on
native vendor FP8 checkpoints. The active recipes below are the only ones the
runtime serves.

## Active recipes

| File | model_key | Role |
|------|-----------|------|
| `qwen3.6-35b-a3b-fp8.yaml` | `qwen3.6-fp8` | Production. Shared translate + coding backend (Qwen3.6-35B-A3B-FP8, 0.70 GPU util, 256K context). Co-resident with meeting-scribe ASR/TTS/diarize pods. |
| `qwen3.6-35b-a3b-fp8-coding.yaml` | `qwen3.6-fp8-coding` | Dedicated coding profile for the autoswe loop (meeting-scribe scaled to 0, 0.78 util, single GPU tenant; 0.92 swap-killed the box on 2026-06-07, do not raise it). Source of truth for `helm/autosre/values-coding.yaml`; held in sync by `tests/test_coding_recipe_drift.py`. |
| `qwen3-vl-32b-fp8.yaml` | `qwen3-vl-32b-fp8` | ppt-craft vision critic (Qwen3-VL-32B-Instruct-FP8, multimodal). |

## Evaluated and not adopted

The configurations below were benchmarked on the GB10 and are not shipped. The
findings are recorded so the evaluation does not have to be repeated; recreate a
recipe from this section if the blocking condition changes.

### poolside Laguna S 2.1 NVFP4 (2026-07-24)

118B-A8B agentic-coding MoE, evaluated as a dedicated coding-slot candidate
against a same-shape Qwen3.6-35B-A3B-FP8 control. Runs on stock
vllm-openai v0.25.1 on sm_121 (Marlin weight-only NVFP4 MoE, the only stock
backend; FlashInfer FP4 paths need nightly wheels; DFlash impossible for
NVFP4 on stock). Decode 17.5 vs 42.0 TPS p50, isolated coding TTFT better
(234 vs 275 ms), no quality edge on our gates. Not adopted; boot on demand
via `benchmarks/spike_nvfp4_mtp/configs.yaml` config
`laguna_nvfp4_0.25_marlin`. Full campaign:
`benchmarks/spike_nvfp4_mtp/reports/laguna-s-2.1/`. Blocking conditions to
revisit: FlashInfer stable sm_121 FP4 kernels, or a SWE-style eval in our
gate set, or the Mac oQ4e throughput result.

### NVFP4 (4-bit weights)

Target checkpoint `RedHatAI/Qwen3.6-35B-A3B-NVFP4`. NVFP4 roughly halves the
weight footprint versus FP8, and vLLM 0.22.0 provides a native FP4 GEMM for
SM120/121 (no Marlin fallback, so the earlier accuracy cliff does not apply).

- **NVFP4 without speculative decode** is stable and measures well in dedicated
  coding mode: about -58% TTFT and +31% throughput versus FP8, with BLEU +2.46.
  It stays out of production because it depends on a custom vLLM 0.22.0 image and
  the single-tenant dedicated profile. The production path keeps the vendor FP8
  checkpoint until NVFP4 is promoted as a deliberate change. This is the most
  promising acceleration path on file if that promotion is taken up.
- **NVFP4 base** is a diagnostic configuration (no MTP, no speculative decode)
  used to confirm the weights load within budget independently of the
  speculative-decode compile cost.

**On-box validation (2026-07-01, spike `benchmarks/spike_nvfp4_mtp`).** Ran on the
cached checkpoint **`nvidia/Qwen3.6-35B-A3B-NVFP4`** (the id above, `RedHatAI/...`, is a
different publisher's checkpoint; the historical numbers in this section came from a
custom-image run on it and are kept as-is). Findings on stock vLLM 0.24.0 / GB10 sm_121,
dedicated single-tenant, clock-locked:

- **The vllm#44081 `lm_head` blocker is fixed** (by #42124, in 0.23.0+): the quantized
  `lm_head` loads cleanly; vLLM auto-detects `quantization=modelopt_mixed`.
- **Quality: no regression** vs FP8 (same 0.24.0 image, 72-pair meeting EN<->JA vs human
  refs): BLEU EN +2.72 / JA +2.55, first-token argmax agreement 100% (sample is small +
  near the ~2 pt noise floor, so read as "on par to slightly better", pending E2E).
- **Perf (util 0.78):** decode throughput +30-53%, coding TTFT better, translation TTFT
  ~2x worse (still within the 290 ms SLO). **Memory:** +14 GiB KV at equal util, or
  ~14.5 GiB returned to host at FP8-equivalent KV (util 0.78 -> 0.67), the ASR lever.
- **Two sm_121 envs are required on the stock 0.24.0 image** (the 0.22.0 `:latest` image
  carried a downstream sm_121 patch upstream never had): `VLLM_USE_DEEP_GEMM=0` (DeepGEMM
  FP8-MoE crashes, "Unknown SF transformation") and, **for native FP8 only**,
  `VLLM_DISABLED_KERNELS=CutlassFp8BlockScaledMMKernel` (dense block-FP8 crashes on
  sm_121, vllm#43367 -> Triton). NVFP4 needs only the first. The preempt `.pth` loads on
  0.24.0, so the shared-mode priority guarantee survives the bump.

Committed promotion is still gated on the extensive E2E suites (coding-quality judge +
meetingscribe ASR/translation/summary + ASR-under-load), then: bump the pin + digest to
0.24.0 in `helm/autosre/values.yaml`, add the sm_121 env(s), set `model.id` to the NVFP4
checkpoint, omit `--quantization`, and re-tune `gpu_memory_utilization` down from the
0.60 shared compromise to bank the freed memory for ASR.

### Speculative decode (MTP, DFlash)

Multi-token prediction offers about +20% coding throughput. On the GB10 it is
not viable: the speculative-decode cudagraph capture transient exceeds the
unified-memory budget during `torch.compile` and triggers a host-level
out-of-memory that the pod cgroup cannot contain, because there is no separate
VRAM pool to fault into. Lowering util, context, and sequence count and pinning
the capture sizes does not prevent it; eager-mode MTP avoids the crash but
yields no speedup. A retest is only warranted behind a kernel-level GPU memory
cap that turns the overrun into a contained CUDA OOM inside the pod.

The DFlash speculative drafter is coding-only and is additionally held by the
supply-chain gate: its serving image is a third-party build that must be rebuilt
from reviewed source, or digest-pinned and vulnerability-scanned, before any use
beyond benchmarking. On 0.24.0 vLLM does add a `dflash` method, but there is no
DFlash drafter for a 35B-A3B MoE target (training one needs multi-GPU + tens of
TB), so it stays deferred.

On 0.24.0 the MTP drafter does load and share the target `lm_head` (validated
2026-07-01, eager), so the loader path works; the perf blocker (cudagraph capture
host-OOM) is unchanged. **DeepSeek dSpark** (vllm#46910) is tracked but not
runnable: no `dspark` method in 0.24.0 and no dSpark drafter for our MoE.

### vLLM 0.21

A 0.21-targeted variant of the production FP8 recipe regressed p95 latency by
roughly 1.8x to 2.1x across configurations on SM121. The production recipe
tracks the validated 0.22.0 image instead.
