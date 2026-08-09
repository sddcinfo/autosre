# Laguna S 2.1 GB10 campaign: pinned inputs (2026-07-24)

Every result in this directory was produced from exactly these inputs.

| Input | Value |
|---|---|
| Model (base) | poolside/Laguna-S-2.1-NVFP4 @ `07614121b31898586430f189d27a25a0be310843` (2026-07-22) |
| Model (drafter, phase 4) | poolside/Laguna-S-2.1-DFlash-NVFP4 @ `723794750422b3efbf3a7b3af76dffb4ba035943` (2026-07-21) |
| vLLM image | vllm/vllm-openai@sha256:4a5877d47db724eb19324d464992a21de2718fe4ba39e910354dc1be64e4a1dd (= v0.25.1-aarch64-cu129-ubuntu2404) |
| Image preflight | vllm 0.25.1, torch 2.11.0+cu129, FlashInfer 0.6.13 bundled, nvcc 12.9.86, laguna arch + poolside_v1 parsers present |
| Control | configs.yaml `fp8_0.22`: Qwen/Qwen3.6-35B-A3B-FP8 on vllm/vllm-openai@sha256:0fec7ec5... (production image digest), same dedicated single-tenant shape |
| Shape (all configs) | util 0.78, max_model_len 262144, max_num_seqs 4, max_num_batched_tokens 4096, kv fp8, attention flashinfer |
| Laguna extra | tool-call/reasoning parser poolside_v1, vendor --override-generation-config {"temperature":0.7,"top_p":0.95,"top_k":20}, MAX_JOBS=4, CUTE_DSL_ARCH=sm_121a |
| Backend A/B | laguna_nvfp4_0.25_marlin (accepted: marlin) vs laguna_nvfp4_0.25_flashinfer (accepted: flashinfer); assertion from boot-log evidence |
| Harness revision | repos/auto-sre working tree at campaign time (committed with results) |
| Mac (phase 6) | mlx-community/Laguna-S-2.1-oQ4e @ `1c2c460a634ca1caaf1df6da26102a982dc1d8be`, oMLX 0.5.3, brads-mbp 128GB |

Perf runs: `autosre perf run --profile dedicated --url <staging> --no-compare`,
clock-locked (3003 MHz), compared control-vs-challenger at matching dedicated
phase names within this campaign only.
