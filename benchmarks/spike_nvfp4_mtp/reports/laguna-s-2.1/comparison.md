# Laguna S 2.1 (NVFP4) vs Qwen3.6-35B-A3B-FP8 on the GB10: campaign verdict

Campaign 2026-07-23/24. Same-campaign dedicated single-tenant control, same
shape (util 0.78, 262144 ctx, 4 seqs, fp8 KV, flashinfer attention), locked
clocks (3003 MHz), pinned inputs (see manifest.md), zero request errors in
every measured run. Running detail in campaign-log.md.

## Serving verdict

Laguna S 2.1 NVFP4 RUNS on the stock `vllm/vllm-openai:v0.25.1` aarch64
image on sm_121: weights 67.11 GiB, boot ~6 min warm, KV 23.5 GiB
(~974K tokens, concurrency 3.7 at full 262K ctx). The ONLY working NVFP4
MoE backend on stock is MARLIN weight-only:

| backend | outcome |
|---|---|
| marlin | WORKS (assertion-verified from boot log) |
| flashinfer_cutedsl | oracle refuses: bundled FlashInfer 0.6.13 has no sm_121 kernel |
| triton (DFlash pairing) | oracle refuses: not an NVFP4 backend at all |

DFlash speculative decoding is therefore IMPOSSIBLE for the NVFP4
checkpoint on stock 0.25.1 (vendor requires triton, oracle forbids it).

## Performance (dedicated profile, control first)

| metric | Qwen FP8 | Laguna NVFP4 | ratio |
|---|---|---|---|
| coding isolated TTFT p50 / p95 | 275 / 484 ms | 234 / 317 ms | 0.85x / 0.65x (Laguna better) |
| coding isolated TPS p50 | 41.99 | 17.52 | 0.42x |
| coding isolated In-TPS agg | 638.7 | 262.2 | 0.41x |
| ingest In-TPS agg (prefill) | 2314.9 | 1424.7 | 0.62x |
| coding contention TTFT p50 | 41.2 s | 44.8 s | 1.09x |
| contention queue avg | 12.0 s | 23.7 s | 1.98x |

Runs 20260724T003830 (control) and 20260724T022657 (Laguna).

## Quality (standard suite + coding gate)

| eval | Qwen FP8 | Laguna NVFP4 |
|---|---|---|
| reasoning MMLU/ARC/GSM8K nothink | 74/74 | 72/74 |
| reasoning think | 70/74 | 69/74 |
| translation gold BLEU / chrF (n=4) | 10.02 / 12.97 | 6.96 / 12.09 |
| translation fixed judge (n=12) | 100.0 | quota-blocked (429); hypotheses stored, re-judge offline |
| aidp RAG rubric | 1.0 all | 1.0 all |
| coding_eval deterministic | 14/14 | 13/14 |
| coding_eval vendor sampling (x3) | 42/42 | 37/42 |

Laguna's single deterministic coding miss (edit-debug-flag) is a case
predicate artifact: it ran Grep to inspect before editing, which the case's
allowed pre-tool list does not include. Qualitative counterpoint: on a soft
tool probe with no system prompt, Laguna correctly CALLED the offered tool
while Qwen answered with a hallucinated timestamp.

## Phase 6: the Mac (oMLX 0.5.3, Laguna oQ4e MLX quant)

| metric | GB10 NVFP4 (Marlin) | MBP oQ4e (oMLX) |
|---|---|---|
| decode, single stream | 17.5 tok/s | 52-54 tok/s |
| prefill | 1425-1664 tok/s | 447-544 tok/s |
| TTFT @ ~1k prompt | 234 ms | 1.9 s |
| concurrency scaling | c4 stable | c2 holds ~49; c8 collapses to 27 |
| reasoning nothink / think | 72/74 / 69/74 | 67/74 / 74/74 |
| RAG | 1.0 all | 1.0 all |

The profiles are inverted: the GB10 wins prefill and TTFT 3-8x, the Mac
wins decode 3x. Thinking-mode Laguna oQ4e on the Mac is the campaign's
best reasoning result (74/74, above the Qwen control's 70/74). The Mac's
batched path degrades past c2 on this arch (oMLX 0.5.3; MTP-patch churn
observed during batch decode; upstream report candidate).

## Recommendation

Keep Qwen3.6-35B-A3B-FP8 as the GB10 production coding model. Laguna is
validated and reproducible on both hosts (GB10: `laguna_nvfp4_0.25_marlin`
boots on demand; Mac: registered in oMLX, load via admin API) but shows no
edge on the interactive-coding gates that justifies its decode cost there.

The live candidacy is the LOCAL TIER1 REVIEW/SCAN BACKEND (replacing
flaky codex dependence): scans are prefill-tolerant, latency-tolerant,
thinking-on, and quality-critical - the exact shape where Mac-side
thinking-mode Laguna leads (74/74) at ~50 tok/s effective (c1-c2). That
evaluation (replay internal tier1 scans against labeled codex ground
truth) is the planned follow-on.

Also revisit if:
1. upstream FlashInfer ships sm_121 FP4 kernels (unlocks the non-Marlin
   GB10 backends and possibly DFlash via a supported pairing), or
2. oMLX fixes the laguna batched-path degradation (restores Mac
   concurrency headroom).

## vLLM release review (the second campaign question)

- Latest stable 0.25.1 (2026-07-14). The sm_121 FP8 CUTLASS guard bug
  (`enable_sm120_only`) is still unfixed in stock releases: the production
  Qwen FP8 0.22.0-digest pin STANDS.
- The 0.24-era sm_121 env workarounds (`VLLM_USE_DEEP_GEMM=0`,
  `VLLM_DISABLED_KERNELS=CutlassFp8BlockScaledMMKernel`) carried into
  0.25.1 without incident across every boot this campaign.
- `laguna` arch + `poolside_v1` parsers ship in 0.25.1; `--moe-backend`
  choices were split (plain `flashinfer` no longer valid).
- NVFP4 MoE backend reality on sm_121 stock: Marlin only. The FlashInfer
  FP4 paths need the nightly wheel trio the community stacks bootstrap,
  and upstream measurements (#43906) put native FP4 ~16% slower than
  Marlin on this device regardless, so a nightly-pinned derived image is
  future work, not a present win.
