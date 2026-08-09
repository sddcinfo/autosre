# Laguna S 2.1 GB10 campaign log

## 2026-07-24 control segment (fp8_0.22, held)
- Boot clean, KV 55.44 GiB (5.5M tokens, concurrency 21.01).
- Perf (dedicated, locked 3003 MHz, no errors): coding isolated TTFT p50/p95
  275/484 ms, TPS p50 41.99, agg 71.49; ingest In-TPS agg 2314.9; coding
  under ingest contention TTFT p50 41.2 s, TPS p50 19.86; run
  20260724T003830.
- coding_eval: deterministic 14/14, vendor-sampling 42/42 (100% both).
- Quality (via generic endpoint slot, saved as results_control_fp8.json):
  reasoning nothink 74/74, think 70/74; translation gold BLEU 10.02 /
  chrF 12.97 (n=4); fixed-set judge 100.0 (n=12); RAG all 1.0.
- Manual tool-call probe: model answered without calling the offered tool
  and hallucinated a timestamp (soft prompt, no system prompt); the strict
  coding_eval cases all passed. Kept as a comparison datapoint for Laguna.

## 2026-07-24 laguna_nvfp4_0.25_marlin attempt 1: config path
- CrashLoop: model path must be the CONTAINER path
  (/root/.cache/huggingface/hub/...); host /data path is not mounted at the
  same location. Fixed in configs.yaml (base + DFlash speculative config).

## 2026-07-24 laguna_nvfp4_0.25_marlin attempt 2: watchdog policy
- MAJOR positives before the abort: Laguna S 2.1 NVFP4 loads on STOCK
  vllm-openai v0.25.1 on sm_121; weights 67.11 GiB in 46.6 s
  (fastsafetensors); poolside_v1 parsers accepted; backend assertion
  verified 'MARLIN' NvFp4 MoE backend selected out of
  [FLASHINFER_TRTLLM, ..., MARLIN, ...]; FlashInfer attention active;
  expected sm_121 warning (no native FP4, weight-only Marlin compression).
- Abort: watchdog swap-growth threshold (2.0 GB, tuned for 18 GB Qwen
  weights) tripped during torch.compile of the 118B backbone. Not a crash,
  not a hang: transient compile pressure. Host steady headroom is
  model-size independent (util is a fraction of total), so the threshold,
  not the config, was wrong for this model class.
- Action: attempt 3 runs with --abort-swap-growth-gb 6 (mem floor 12 GB and
  load guard unchanged; 0.92-util hard-swap territory remains far away).

## 2026-07-24 laguna_nvfp4_0.25_marlin attempt 3: COMPLETE (held segment)
- Boot clean with the 6 GB swap allowance; backend assertion: MARLIN
  selected and verified from boot log. KV 23.71 GiB (983,902 tokens,
  concurrency 3.75 at 262144 ctx). Weights 67.11 GiB.
- Manual tool probe: correctly CALLED get_time (5 tokens), where the Qwen
  control answered without the tool and hallucinated a timestamp.
- Soak (60 s phases): zero errors under sustained c4; host steady at
  ~15 GB available (floor 12).
- Full perf (locked 3003 MHz, zero errors, run 20260724T022657):
  coding isolated TTFT p50/p95 234/317 ms (BETTER than control 275/484),
  TPS p50 17.52 (control 41.99), In-TPS agg 262.2 (control 638.7); ingest
  In-TPS agg 1424.7 (control 2314.9); coding contention TTFT p50 44.8 s
  (control 41.2 s), queue avg 23.7 s (control 12.0 s).
- coding_eval deterministic 13/14 (miss: edit-debug-flag, "expected first
  tool Edit, got Grep": Laguna inspected before editing, a strictness
  artifact of the case predicate, not a wrong answer; both error-recovery
  cases PASS). Vendor sampling 37/42: edit-debug-flag 0/3 (same Grep-first
  pattern), git-log-api 2/3, tests-fail-report 2/3. Control was 14/14 and
  42/42.

## 2026-07-24 laguna_nvfp4_0.25_flashinfer: A/B closed, backend UNAVAILABLE
- Attempt 1: `--moe-backend flashinfer` is not a valid choice on 0.25.1
  (choices split; fixed to flashinfer_cutedsl). Exposed a real assertion
  bug: vLLM's selection line names ALL candidate backends, so substring
  parsing resolved every selection to "marlin"; parser now prefers the
  quoted selected token (staging.py, covered by unit tests).
- Attempt 2 + full-log diagnostic: engine core aborts at init with
  "NvFp4 MoE backend 'FLASHINFER_CUTEDSL' does not support the deployment
  configuration since kernel does not support current device cuda"
  (vllm fused_moe/oracle/nvfp4.py). The BUNDLED FlashInfer 0.6.13 has no
  sm_121 cutedsl FP4 MoE kernel; forcing the backend raises rather than
  silently falling back.
- VERDICT: on stock v0.25.1, MARLIN weight-only is the only viable NVFP4
  MoE backend for Laguna on GB10. The FlashInfer-family FP4 paths need the
  nightly wheel trio the community stacks bootstrap (and upstream #43906
  measured native FP4 ~16% slower than Marlin on sm_121 regardless), so a
  nightly-pinned derived image is documented as future work, not built.
  Marlin hosts the quality phase.

## 2026-07-24 quality phase (Marlin, held; latch-race note)
- Operational note: launching a campaign while the previous unit's reap was
  still mid-restore wedged helm ("another operation in progress"). Recovery:
  helm rollback to the last deployed revision (75), then reap; the campaign
  refusal guard worked as designed. Rule: wait for `status` = shared/done
  before launching the next segment.
- Quality vs same-campaign control (Qwen FP8, same harness revision):
  reasoning nothink 72/74 (control 74/74), think 69/74 (control 70/74);
  translation gold BLEU 6.96 / chrF 12.09 (control 10.02 / 12.97, n=4;
  translation is not Laguna's role and the gold windows are known-disfluent
  references); RAG all 1.0 (both).
- Gemini judge on the fixed set: ALL 12 items 429 quota-exhausted (the
  control's judged run consumed the quota). Hypotheses for BOTH endpoints
  are stored in the results JSONs, so same-campaign judging is recoverable
  offline post-quota-reset; deterministic BLEU/chrF cover the comparison
  meanwhile. results_control_fp8.json / results_laguna_marlin.json in the
  scratch harness dir; durable copies land with the final report.

## 2026-07-24 phase 4 DFlash: CLOSED, incompatible by configuration
- Boot fails at engine init: "moe_backend='triton' is not supported for
  NvFP4 MoE. Expected one of ['cutlass', 'flashinfer_trtllm',
  'flashinfer_cutlass', 'flashinfer_cutedsl', ...]" (oracle/nvfp4.py
  map_nvfp4_backend). The vendor's DFlash recipe REQUIRES triton (DeepGEMM
  conflict); the NVFP4 oracle forbids it; the flashinfer alternatives are
  unavailable on sm_121 stock (see A/B above). So on stock 0.25.1 the NVFP4
  checkpoint and DFlash's required backend pairing are mutually exclusive.
  DFlash+marlin is not a vendor-supported pairing and community acceptance
  data (18-40%, tokens 6-15 near-0%) predicts no net win at c4; per the
  phase-4 rule (engine error = failed experiment), not pursued further.
- Note for the eval record: coding_eval's 14 cases (incl. the two
  error-recovery cases added this campaign) served as the bounded agentic
  task set for both endpoints (multi-turn tool use, file edit, test-run
  interpretation, error recovery), deterministic + vendor sampling.

## 2026-07-24 phase 6 (Mac): Metal wedge, recurrence #3, window paused
- Setup completed cleanly: oMLX 0.5.3 (user-upgraded), Laguna oQ4e
  registered via the oMLX-managed download (its own cache under ~/.omlx,
  NOT the user HF cache; the 60 GB pre-pull to ~/.cache/huggingface was
  the wrong location and should be tidied), admin API surface mapped
  (login -> /admin/api/models/{id}/load|unload, bench/start takes
  {model_id, prompt_lengths[]}).
- FIRST load attempt of the post-upgrade epoch (Laguna 13:34:13) failed
  with the documented wedge signature "[Event::Event] Failed to create
  Metal shared event"; diagnostic Qwen load fails identically; only one
  Metal consumer running. Timeline suggests the event pool was leaked by
  the pre-upgrade 0.5.1 epoch and survived the server swap; the first
  new-epoch load manifested it. aidp generation is down pending the user
  reboot (never rebooted from here); post-reboot the GUI auto-starts and
  aidp self-recovers.
- Learning for the runbook: after ANY oMLX upgrade/server swap on a box
  that had a model loaded, treat the pool as suspect; schedule the swap
  adjacent to a reboot. Sweep resumes post-reboot (fresh pool = the
  de-risked envelope: single load, c<=8, one server).
- Wedge root-cause research: mlx-lm #887 closed by core MLX PR #3159
  (event-leak edge case, merged 2026-02-24); oMLX 0.5.3 bundles MLX 0.32.0
  which includes it. Today's wedge = pool leaked by the pre-upgrade 0.5.1
  epoch surviving the server swap. macOS 27 beta is NOT the fix vector and
  its beta Metal toolchains currently break MLX builds; stay off it.

## 2026-07-24 phase 6 (Mac) COMPLETE: sweep run post-reboot, Qwen restored
- Wedge cleared by user reboot; Qwen loaded + aidp path verified BEFORE the
  window, and restored + re-verified after ("production" probe green). One
  Laguna copy on disk (user HF cache; ~/.omlx/cache is app working cache).
- Laguna oQ4e single-stream (built-in bench, 3 tight reps): decode 52-54
  tok/s (median ~53 pp1024, ~50 pp4096), prefill 447-544 tok/s, TTFT 1.9 s
  @pp1024 / 9.0 s @pp4096, peak memory 65.3 GB. 3x the GB10 NVFP4 decode;
  ~1/3 the GB10 prefill.
- Concurrency (harness bench_c8.py): c2 holds 49.2 tok/s aggregate with
  p50 1.4 s; c8 COLLAPSES to 27 tok/s median with p50 9.4-13.9 s (0 errors
  everywhere). The 0.5.3 laguna batched path degrades past batch ~2
  (MoE expert-union bandwidth + repeated "MTP singleton recovery" churn
  from the mlx_lm_mtp patch during batch decode; candidate upstream report
  to jundot/omlx). Operating guidance: run Laguna at c1-c2 on the Mac.
- Quality (same harness as GB10 phases): reasoning nothink 67/74, THINK
  74/74 (the campaign's best reasoning result, above GB10-Laguna 69/74 and
  Qwen control 70/74); translation gold BLEU 8.2 / chrF 12.39; fixed-set
  judge 99.4 (Gemini API quota happened to reset; canonical judging moves
  to agy per the household backend change); RAG all 1.0. Note: Mac runs
  the oQ4e MLX quant, GB10 runs NVFP4, so deltas fold quant+engine
  together.
- Implication for the tier1-scan-backend idea: thinking-mode Laguna oQ4e
  on the Mac is the quality leader at ~50 tok/s effective (c1-c2); scans
  are latency-tolerant, so the Mac hosts the candidate backend.
- Judge closure via agy (Antigravity CLI; the direct Gemini API is
  retired): all previously 429-blocked items re-judged, 0 failures.
  Same-campaign translation judge: Qwen control 99.2, GB10 Laguna NVFP4
  98.2, Mac Laguna oQ4e 99.4 (ceiling; parity). Rejudged JSONs alongside
  the raw sets under /data/meeting-scribe-fixtures/bench-runs/laguna-s-2.1/.

## 2026-07-25 tier1 scan evaluation CLOSED: codex stays
- Replay eval (the internal replay harness, 106 batches banked across 2 nights, 95
  clean): composite 53.2, codex crit/high recall 0.0, schema validity
  68.3 percent. Laguna emitted 113 issues to codex's 146 on the same
  batches but essentially none matched codex's high-severity findings
  (example: a real biometric-lock behavioral bug codex caught, Laguna
  reported nothing on that batch). User verdict, accepted: NOT a codex
  replacement on this stack; further evenings cancelled. Open asterisks
  recorded, not pursued: temp-0.2-vs-vendor-sampling runaway hypothesis,
  small-batch thinking arm, matcher-vocabulary share of the zero recall.
- Metal wedge RECURRENCE 4 during closure (first load after the eval's
  final unload): on leak-fixed MLX 0.32.0, after 8+ model swaps in 24h but
  hundreds of sustained completions without issue. The swap-thrash leak
  survives upstream PR 3159; sustained SERVING is stable, swap cycles are
  the budgeted hazard. Watchdog scored its first live catch (status
  wedged, exit 2, fail-closed state file). MBP needs a user reboot to
  serve again; nothing currently consumes the endpoint.
- Scribe-on-MBP pilot (same night, before the wedge): Qwen oQ4e + ASR +
  Laguna tri-resident on one oMLX; JA transcription 0.79 s near-reference
  (0.6B 4-bit, snapshot completed with base processor configs + admin
  reload); concurrent translation + ASR both correct. oMLX has native
  /v1/audio/transcriptions + speech + voices (bundled mlx_audio). No
  request priority exists in oMLX (upstream ask). Full pilot (1.7B ASR,
  streaming shape, asr_vllm guard port, clean contention numbers) is the
  live follow-on; Laguna keeps no Mac role, so the memory budget is clear.
