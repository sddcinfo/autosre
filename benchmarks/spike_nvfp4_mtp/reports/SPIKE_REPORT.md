# NVFP4 + MTP spike on vLLM 0.24.0 (GB10 / sm_121) - 2026-07-01

Dedicated-mode, single-tenant, clock-locked (3003 MHz) A/B on the test box. Goal: decide
whether NVFP4 is worth promoting (pin bump + util re-tune to relieve ASR starvation),
and re-test the previously-blocked configs. **This is the fast go/no-go screen; the
committed promotion is gated on the extensive E2E suites** (`autosre eval` for coding
quality, meetingscribe `benchmarks/eval_suite` for ASR/translation/summary + e2e lag,
`autosre perf run` for perf).

Checkpoint note: tested the **cached `nvidia/Qwen3.6-35B-A3B-NVFP4`**, not the
`RedHatAI/...` id the recipes README previously named. The prior README numbers were a
custom-image run and are preserved as historical; these are new stock-0.24.0 results.

## Headline

- **NVFP4 works on stock vLLM 0.24.0 / GB10.** `lm_head` loads (vllm#44081 fixed by
  #42124 on our exact checkpoint), no FP4 NaN (TRT-LLM #11368 not hit), serves cleanly.
- **Quality: no regression - on par to slightly better than FP8.** BLEU (same 0.24.0
  image, 72-pair meeting EN<->JA, vs human refs): FP8 EN 36.42 / JA 43.91 -> **NVFP4 EN
  39.14 (+2.72) / JA 46.46 (+2.55)**; first-token argmax agreement **100%**. (First-token
  cosine 0.839 is an NVFP4-vs-FP8 cross-quant artifact, not fidelity-to-BF16.) Sample is
  72 pairs / one domain near the ~2 pt BLEU noise floor, so read as "no regression,"
  pending the E2E suites.
- **Throughput up, memory freed, one latency trade-off.** +30-53% decode tok/s, better
  coding TTFT, ~2x worse *translation* TTFT (still within the 290 ms SLO). ~14 GiB more
  KV at equal util, or ~14.5 GiB returned to host at FP8-equivalent KV (the ASR lever).

## vLLM 0.24.0 / sm_121 gate items (found by the spike)

Stock `vllm/vllm-openai:v0.24.0-aarch64-cu129-ubuntu2404` needs two envs to serve our
checkpoints on GB10 (the 0.22.0 `:latest` image carried a downstream sm_121 patch that
upstream never had):

- `VLLM_USE_DEEP_GEMM=0` - else the DeepGEMM FP8-MoE backend crashes on sm_121
  (`Unknown SF transformation`, deepgemm layout.hpp:59).
- `VLLM_DISABLED_KERNELS=CutlassFp8BlockScaledMMKernel` - **FP8 only**; else the dense
  block-FP8 linear crashes (`cutlass_gemm_caller Error Internal`, vllm#43367). Routes to
  Triton. NVFP4 does not need it (NVFP4 experts + flashinfer FP8 attention).

## Perf (clock-locked, dedicated, util 0.78, same 0.24.0 image)

| Phase | FP8/0.24 TTFT p50 / tps | NVFP4/0.24 TTFT p50 / tps |
|---|---|---|
| translate isolated | 111 ms / 52 | 205 ms / **80** |
| coding isolated | 276 ms / 44 | **216 ms** / **57** |
| translate contention | 153 ms / 32 | 226 ms / **49** |
| coding contention | 302 ms / 28 | **233 ms** / **31** |

NVFP4 translation TTFT p95 = 214 ms (iso) / 250 ms (contention) - within the 290 ms SLO.
Coding TTFT p95 ~530 ms for both precisions (prefill-heavy path, not the translation SLO).
Image-delta reference: FP8/0.22 translate iso 107 ms / 58 tps, coding iso 257 ms / 46 tps
(0.22 vendor-patched vs 0.24 Triton - comparable).

## Memory (the ASR-starvation lever)

| Config | util | KV cache | host MemAvailable |
|---|---|---|---|
| FP8/0.24 | 0.78 | 54.76 GiB | ~16.7 GB |
| NVFP4/0.24 | 0.78 | **68.78 GiB** (+14) | ~16.7 GB |
| NVFP4/0.24 retuned | 0.67 | 55.12 GiB (= FP8) | **31.2 GB (+14.5)** |

At equal util NVFP4 spends its ~14 GiB weight savings on KV (no host RAM freed). Retuned
down to util 0.67 it holds FP8-equivalent KV/concurrency (20.9x) and **returns ~14.5 GB
to the host** - directly the memory ASR/TTS/diarize were starved for (why shared util was
compromised to 0.60).

## Re-tested previously-blocked configs

- **MTP (method `mtp`, eager, reduced, util 0.55, 96Gi cap):** the MTP drafter **loads on
  0.24.0** ("Detected MTP model. Sharing target lm_head weights with the draft model");
  boot was stopped before inference at operator request (box-crash caution). It stayed
  safe throughout (MemAvailable never below 50 GB). Perf remains **deferred** - eager MTP
  yields no speedup, and the cudagraph MTP path is still blocked on a runtime memory cap.
- **dSpark:** not run - no `dspark` method in 0.24.0 (vllm#46910 in progress) and no
  drafter for a 35B-A3B MoE. **DFlash:** deferred (supply-chain gate + no MoE drafter).

## Other findings

- **Preempt `.pth` works on 0.24.0** - "vLLM V1 priority-preemption pre-hook installed on
  Scheduler.schedule" logged on the promoted pod, so the shared-mode translation-priority
  guarantee survives the image bump (the codex-P1 gate for a shared promotion clears).
- **NVFP4 loads ~2x slower** than FP8 (17.6 s vs ~9 s) despite smaller weights: the
  checkpoint ships as 3 huge shards (9.4 GB each, poor pipelining) + no GDS + NVFP4
  unpack. One-time boot cost, not an inference metric. Re-sharding would close the gap.
- vLLM auto-detected `quantization=modelopt_mixed` for the NVFP4 checkpoint (the "omit
  --quantization" auto-detect is correct).

## Outcome - promoted live for E2E (uncommitted)

Per operator direction, NVFP4 was **promoted in place** on this test box (not restored to
FP8): `autosre-vllm-local` now serves `nvidia/Qwen3.6-35B-A3B-NVFP4` on vLLM 0.24.0 at
util 0.60 shared, with priority + preempt + `VLLM_USE_DEEP_GEMM=0`; scribe restored; ASR
healthy; latch back to `shared`. This is a **live-only helm `--set`** - `values.yaml`
still pins FP8/0.22, so the recipe-parity sentinel WARNs until a committed promotion.

**Next: run the extensive E2E suites against this live NVFP4** (`autosre eval` coding
quality; meetingscribe `benchmarks/eval_suite` ASR/translation/summary + `e2e_meeting_lag`;
and the ASR-starvation check under real co-resident load, optionally re-tuning util down
from 0.60 to bank the ~14 GiB relief). The committed pin/recipe/helm change follows only
after E2E confirms quality holds. Revert any time with `python run_spike.py restore` (or
`autosre dedicated down`).

## E2E validation (done, on the live NVFP4 box)

Ran the two suites the operator chose against the live NVFP4 stack (meeting `43baf082`):

- **Translation/summary quality (`meeting-scribe eval-suite`, 10 variants): all gates
  pass.** Summaries equal-or-better than the FP8-recorded baseline (generic-speaker
  leakage 12 -> 0, pre-start content leaks 3 -> 0, interpreter double-count 0 -> 0).
  Translate p95 467 -> 567 ms (~21% slower, within tolerance, matches the spike). BLEU
  came back n/a from the matrix (ref-form mismatch); the spike harness measured +2.72 EN
  / +2.55 JA separately.
- **ASR under co-resident load (`v1_buffer_5_0`, 120 s live-replay + concurrent NVFP4
  translate): pass, no starvation.** ASR `fragment.rate 0.057 -> 0.0` (cleaner), latency
  self-check ok (stdev 570 -> 259 ms), and crucially MemAvailable held ~18.8 GB with
  **zero new pod restarts** and no NV_ERR - the NVFP4 headroom kept ASR unstarved under
  real concurrent load.

### Preempt-patch bug the E2E caught (fixed)

The dedicated spike could not have caught this: dedicated mode omits the preempt patch
(single tenant). On the SHARED promotion, `vllm_priority_preempt.py._patched_schedule`
took the old no-arg signature, but vLLM 0.24.0 calls `schedule(should_throttle_prefills)`
- so the hook installed but crashed the EngineCore on the FIRST scheduled request
(`TypeError: ... takes 1 positional argument but 2 were given`), a crashloop-on-request.
Fixed by forwarding `*args/**kwargs` (the pre-hook only reads self, so it is now
version-agnostic) + an AST regression test. Also hardened `promote_spike` to force a pod
rollout restart, because a `--set-file`-only ConfigMap change does not restart the pod
(the stale hook kept running otherwise). Verified with real generation requests
post-fix: engine survives, 0 restarts, correct output. Lesson: validate a promoted
shared stack with a real generation request, not just `/health` + the "hook installed"
log line.

**Bottom line: NVFP4 passed the E2E on the live box (quality on-par-better, ASR unstarved,
no crashes). Remaining before a committed pin/recipe/helm promotion: the perf-tuning pass
(MARLIN vs FlashInfer-native-FP4 MoE backend; shared-util/VRAM floor sweep) and a broader
multi-meeting quality run.**
