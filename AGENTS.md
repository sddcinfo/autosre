# autosre

## Project Overview
Local LLM server management for Claude Code. Python CLI (Click), httpx for HTTP, PyYAML for config.
No Anthropic API key required: the local stack speaks the native Anthropic Messages API.

## Running Locally
k3s-only: this project runs Claude Code against vLLM in k3s on a GB10 (the proxy, codex-proxy,
browser, and vLLM all run as k3s pods at pinned ClusterIPs 10.96.0.30-.34).
Built-in WebFetch/WebSearch are replaced by local MCP servers (`autosre-mcp-fetch`, `autosre-mcp-search`).

## Development
- Python 3.14+, Hatchling build system
- Install: `pip install -e '.[dev]'`
- Lint: `ruff check autosre/ tests/`
- Format: `ruff format autosre/ tests/`
- Type check: `mypy autosre/`
- Test: `pytest`

## Code Conventions
- 100-char line length, double-quoted strings
- Strict mypy, comprehensive ruff rule set
- Lazy imports in CLI commands (from X import Y inside function body)
- Click for CLI, httpx for HTTP, PyYAML for config
- curl_cffi for web fetching (browser TLS fingerprint impersonation)
- XDG-compliant data storage: ~/.local/share/autosre/
- Type annotations on all functions

## Key Architecture
- `autosre/backends/` - Backend ABC + the single `VllmBackend` (a thin k3s client: URL + health + model-label discovery; it does not start/stop anything)
- `autosre/backends/recipes/` - YAML model configs; the runtime source of truth is `helm/autosre/values.yaml` (recipes drive the chart + the parity check)
- `autosre/backends/anthropic_proxy.py` - Anthropic Messages API → OpenAI Chat Completions translator. Runs INSIDE the `autosre-proxy` pod (`python -m autosre.backends.anthropic_proxy 8011 http://autosre-vllm-local:8010`); `codex_proxy.py` is the same for the codex-proxy pod
- `autosre/backends/vllm_priority_preempt.py` - `.pth`-installed sitecustomize hook (mounted into the vLLM container's Python 3.12 site-packages, so it must stay 3.12-syntax-compatible) that adds priority preemption to vLLM's V1 scheduler (evicts low-priority running requests to admit high-priority waiting ones)
- `autosre/mcp_servers/` - Local MCP servers:
  - `fetch` / `search` - web fetch (curl_cffi) + web search (DuckDuckGo)
  - `capabilities` - command-discovery server that introspects the live autosre click group so Claude can search autosre commands with `list_modules`, `search_commands`, `get_command`
  - `browser` - Playwright-driven browser tools backed by the `autosre-browser` pod; complements `fetch`/`search` for JS-rendered, login-walled, or interactive pages (10 tools: `browser_render_markdown`, `browser_screenshot`, `browser_pdf`, `browser_search`, `browser_session_open`, `browser_snapshot`, `browser_act`, `browser_session_list_tabs`, `browser_session_close`, `browser_prune_recordings`)
- `autosre/services/` - Auxiliary non-LLM services in the autosre lifecycle:
  - `browserless.py` - `BrowserlessService` is a thin client for the `autosre-browser` k3s pod (browserless/chromium); no docker lifecycle. The CDP URL derives from the pinned ClusterIP (`config.get_browser_url()` = http://10.96.0.33:3010); an optional token comes from `AUTOSRE_BROWSER_TOKEN` (the internal pod runs token-less by default). Recording is **opt-in per `browser_session_open(record=True)`**: the pod writes `.webm` to `RECORDING_PATH=/recordings`, which the chart mounts (hostPath via `browser.recordingHostPath`, else emptyDir) so the host MCP can discover them; pruned after 24h (override via `AUTOSRE_BROWSER_RECORDING_TTL`). **Do not** pass `record=True` for sessions that fill credentials. browserless v2 is AGPL - POC use only, not for redistribution. `browser_render_markdown` defaults to `wait_until="domcontentloaded"`; if a page is missing content, retry with `wait_for_selector="<thing you want>"` rather than blindly switching to `networkidle` (which hangs on sites with persistent SSE/analytics).
- `autosre/cli.py` - All Click commands (command groups: `setup`, `start`, `stop`, `status`, `claude`, `codex`, `k3s`, `mcp`, `swarm`, `dropbox`, `cluster`, `provision`, `models`, `keys`, `ssh`, `configure`, `demo`, `eval`, `dedicated`, `ui`, `metrics`, `watch`, `bench`, `backends`)
- `autosre/k3s_lifecycle.py` - k3s lifecycle helpers for `start`/`stop`/`status`: scale the `autosre-vllm-local` deployment, wait for rollout / pod deletion, warm up, and gate on the dedicated-mode GPU latch (refuse `start` while in imagegen mode). Reuses `dedicated.Runner`/`k3s_cmd`
- `autosre/watch.py` - `autosre watch` Rich-live introspection. Combines vLLM `/metrics` polling, `kubectl logs -f` of the vLLM pod (engine summary + HTTP access lines; `/metrics` self-poll filtered via `IGNORED_ACCESS_PATHS`), an `ss -ntp` TCP-client snapshot (with /proc fallback when ss can't resolve the owning process), nv-monitor host metrics, and the recent-request JSONL log. Surfaces in-flight HTTP events the instant vLLM logs them; the nv-monitor pane exposes GB10 unified-memory pressure, Grace big.LITTLE CPU usage, and GPU thermal/power that vLLM's /metrics can't see. Side-by-side Rich Layout when terminal ≥ `WIDE_LAYOUT_MIN_COLS` (140) cols; vertical fallback below. Exits cleanly on 'q' (cbreak stdin listener) or Ctrl-C.
- `autosre/dropbox/` - Self-hosted HTTPS file dropbox subsystem:
  - `config.py` - `DropboxConfig` dataclass + single `.load()` resolver (defaults → TOML → env, in that order of precedence)
  - `proxy.py` - TLS/HTTP sniffing proxy: peeks the first byte, terminates TLS + HMAC-cookie gate for TLS traffic, 301-redirects plain HTTP on the same port
  - `installer.py` - OS-aware systemd installer with bus-operability probing (explicitly avoids `is-system-running` which fails on degraded systems) and `pwd`-based user resolution (never reads `$USER` / `$HOME`)
  - `state_init.py` - destructive state bootstrap: self-signed cert generation, filebrowser DB init (noauth mode), HMAC secret seeding
  - `credentials.py` - password handling: interactive prompt / `--password-stdin` / `--password-file` only; no `--password` literal flag ever exists
  - `filebrowser.py` - pinned download + SHA256 verification for the upstream `filebrowser` binary
- `autosre/infra/` - SSH, node types, config for remote GB10 nodes
- `autosre/swarm/` - Agent team orchestration
- `autosre/paths.py` - XDG-compliant path helpers (`data_dir`, `config_dir`, `state_dir`, `cache_dir` + subsystem-specific subdirs)
- `autosre/hooks_backend/` - Recipe-file protection (`recipe_guard.py` + content-hash diff helpers) used by the perf harness, the pre-commit recipe-edit gate (`recipe_precommit.py`), and the GitHub Actions recipe-CI check (`recipe_ci_check.py`). The Claude Code Bash/Stop hooks that previously also lived here moved to the bradlay/claude-code-recipes marketplace plugins.
- `deploy/example/` - Templated systemd units + `dropbox.toml` sample; consume via `envsubst`
- `.github/workflows/ci.yml` - CI gate: ruff check, ruff format --check, mypy (strict, no autosre-module overrides), pytest
- `autosre/perf/` - Concurrent-workload regression harness:
  - `harness.py` - `RunConfig`, `stream_one`, phase runners (`run_isolated`, `run_contention`, `run_warmup`), `run_proxy_sanity`, top-level `run()`
  - `workloads.py` - `TRANSLATION_WORKLOAD` (priority=-10, JA<->EN corpus, `enable_thinking=false`) and `CODING_WORKLOAD` (priority=10, ~800-token system prompt + 20 tool schemas)
  - `baseline.py` - `Baseline`, `compare()` with ratio-based tolerances + absolute SLOs, `save_baseline()`, `load_baseline()`
  - `report.py` - stdout table renderer + markdown generator
- `benchmarks/baselines/` - Committed baselines (`<name>.json` + `<name>.md`). The `gb10_qwen36_fp8_*` set predates the NVFP4 cutover (parity reference, flashinfer production, `_16384` batched-tokens variant); production now serves NVFP4, so comparisons stay stale until the `gb10_qwen36_nvfp4_*` baselines are captured on the box and made the compare defaults
- Tests in `tests/` - pytest with monkeypatch/MagicMock patterns

## Performance benchmarking

The perf harness validates that vLLM serves both Claude Code (coding workload) and meeting-scribe (translation workload) within the committed performance envelope. It is the gate for any change to vLLM flags, recipe tuning, model upgrades, or image rebuilds.

### Quick reference

```bash
# Before benchmarking: quiesce the GPU
systemctl --user stop meeting-scribe.service
meeting-scribe gb10 down

# Run against committed baseline (exit 0=clean, 1=warn, 2=fail)
autosre perf run

# Run with saturation to exercise priority preemption
autosre perf run --saturate-slots

# Save a new baseline after intentional config changes
autosre perf run --no-compare # inspect numbers first
autosre perf save-baseline <name> # commit when satisfied
git add benchmarks/baselines/<name>.{json,md}

# Restore after benchmarking
systemctl --user start meeting-scribe.service
```

### GPU clock lock

`autosre perf run` pins the GPU graphics clock (floor == ceiling) around the
measured phases so boost/thermal drift doesn't inflate run-to-run spread, and
records the lock state in the run environment so baselines are self-describing.
It is on by default (`--lock-clocks`); pass `--no-lock-clocks` to skip it, or
`--lock-clock-mhz N` to pin a specific clock instead of the GPU max. Locking is
best-effort: it needs the root-owned wrapper + sudoers drop-in from
`deploy/example/autosre-gpu-clock` (see that README section). Without it the run
still completes, records `gpu_clock_locked=false`, and `compare()` emits a warn
(never a fail) when a run's lock state differs from the baseline's. After
installing the wrapper, re-capture the production baseline under locked clocks so
the warn clears. GB10 reports `Supported Clocks: N/A`, so the lock target is the
`Max Clocks / Graphics` value from `nvidia-smi -q -d CLOCK` (3003 MHz).

### Current vLLM configuration and rationale

Recipe: `autosre/backends/recipes/qwen3.6-35b-a3b-nvfp4.yaml` - the canonical shared vLLM recipe since the NVFP4/0.24 cutover (2026-07-01): `nvidia/Qwen3.6-35B-A3B-NVFP4` on stock `vllm/vllm-openai:v0.24.0` (aarch64). The dedicated overlay pairs with `qwen3.6-35b-a3b-nvfp4-coding.yaml`. The FP8 recipes (`qwen3.6-35b-a3b-fp8*.yaml`, production 2026-04-25 through 2026-07-01) remain as reference alternates; the `vllm-qwen35-v2` custom fork was retired with Qwen3.5.

| Flag | Value | Why |
|------|-------|-----|
| `gpu_memory_utilization` | `0.60` | 128 GB unified memory, shared with scribe. 0.60 banks the ~14.5 GiB the NVFP4 weights free (vs FP8) as host headroom - the ASR-starvation fix (2026-06-26). The dedicated overlay raises it to 0.78 with scribe at 0; 0.92 hard-swapped the box (2026-06-07). |
| `max_num_seqs` | `4` | Slots for concurrent requests. Was 12 in a 2026-04 audit (reverted after a 2.5x coding TTFT regression), then 8 in the post-revert period, then dropped to 4 on 2026-05-07 after the `vllm_kv_ab_2026-05-07` campaign showed peak demand under the harness workload (coding_concurrency=2, translation_rps=2) is 3 slots; 4 holds the same TTFT envelope as 8 with one slot of headroom. `max_num_seqs=2` forces preemption (117 events) and an 8x coding TTFT p95 regression, so 4 is the floor. |
| `max_num_batched_tokens` | `4096` | Chunked-prefill budget. Caps per-step token batch so a single 38K-token eval/review prefill can't stall live decode streams. Drops aggregate throughput ~5% but halves tail latency for concurrent translation. |
| `--enable-prefix-caching` | set | Reuses the coding workload's ~800-token system prompt + 20 tool schemas across requests. Hit rate ~84%. Removing it caused 8.6x coding TTFT regression in harness validation. |
| `--enable-chunked-prefill` | set | Required for `max_num_batched_tokens` to take effect. Interleaves prefill chunks with decode steps. |
| `--scheduling-policy=priority` | set | Priority-based scheduling. Translation (priority=-10) preempts coding (priority=10) when max_num_seqs saturates. Requires the `vllm_priority_preempt.pth` monkey-patch because upstream chunked-prefill disables native priority-preemption (vllm#10101). |
| `--load-format=fastsafetensors` | set | 19x faster model loading on GB10. |
| `--quantization` | omitted | The NVFP4 checkpoint ships a MIXED_PRECISION quant config; vLLM 0.24 auto-detects `modelopt_mixed`, and an explicit flag can mis-dispatch the kernel (recipe `quantization: ""` = flag omitted). On sm_121 the MoE experts run the MARLIN weight-only path (no tcgen05 tensor cores for native FP4). The FP8 era used `--quantization=fp8`. |
| `--attention-backend=flashinfer` | set | Required pairing with FP8 on SM121 per NVIDIA forum thread 366822. Codified as `attention_backend: flashinfer` in the recipe yaml (was missing pre-2026-04-30 - local autosre had it via stale process state, customer GB10 didn't, ~20% concurrent-translate latency penalty + 8 GB extra VRAM). |
| `--kv-cache-dtype=fp8` | set | Originally `auto` because FP8 KV cache was unstable on SM121 (vllm#26646). Re-tested 2026-05-07 on `vllm/vllm-openai:latest` (which logs `[SM121] FP8 fix applied: CUTLASS block-FP8 disabled, Triton fallback enabled`): boots cleanly, runs the perf harness with zero errors, and is BLEU-better than `auto` (+3.26 / +2.16 vs. C0 today's-machine baseline). Long-meeting summary calls (the regression surface for KV precision) are also more reliable on `fp8` - `auto` timed out on a 782-event meeting that `fp8` handled in 159s. |
| No `--enforce-eager` | (absent) | CUDA graphs enabled. Stock vllm/vllm-openai supports SM121 graph capture on the 2026-04+ images. Gives +80% translation TPS, +46% coding TPS vs eager mode. First-request TTFT pays ~1s graph-capture cost (absorbed by the harness warmup phase). |

### Container env vars (codified in `vllm_serve.build_runtime_env`)

`vllm_serve.build_runtime_env(recipe)` is the single source of truth for the env vars the chart passes to the vLLM container. The helm deployment renders from the recipe, and the recipe-parity check diffs the live pod against it.

| Env var | Value | Why |
|---|---|---|
| `HF_HUB_OFFLINE` | `1` | Block any network I/O at boot - otherwise the container races systemd-resolved at cold boot and crash-loops on `Temporary failure in name resolution`. |
| `TRANSFORMERS_OFFLINE` | `1` | Companion to `HF_HUB_OFFLINE` for the transformers library. |
| `HF_HUB_CACHE` | `/data/huggingface/hub` | Direct the HF library at the canonical bind-mount where `meeting-scribe gb10 pull-models` places weights. Without this the library defaults to `/root/.cache/huggingface/hub` and a fresh container crash-loops with `LocalEntryNotFoundError` if the user-cache mount doesn't have the model yet. |
| `NVIDIA_DISABLE_REQUIRE` | `1` | Disable the upstream image's strict `NVIDIA_REQUIRE_CUDA` envelope; some legitimate driver versions on GB10 fall outside the baked-in range. |
| `CUBLAS_WORKSPACE_CONFIG` | `:4096:8` | Pre-sizes 8 × 4 MiB cuBLAS workspaces - required to prevent the `CUBLAS_STATUS_INTERNAL_ERROR` cascade observed 2026-04-18 23:45 under burst concurrent prefill. (Set via the recipe's `env:` block.) |
| `VLLM_MARLIN_USE_ATOMIC_ADD` | `1` | NVIDIA DGX Spark thread 366822 recommendation; companion to the cuBLAS workspace config. (Set via the recipe's `env:` block.) |
| `VLLM_ALLOW_LONG_MAX_MODEL_LEN` | `1` | Allow `max_model_len=262144` despite vLLM's default safety cap. (Set via the recipe's `env:` block.) |
| `HF_TOKEN` | `$HF_TOKEN` from operator environ | Forwarded only when present in the operator's environment; not strictly required at runtime since the container is fully offline, but kept available for the `pull-models` path that runs at install time. |
| `VLLM_USE_DEEP_GEMM` | `0` | vLLM 0.24.0 selects the DeepGEMM FP8-MoE backend for this model family on Blackwell; its E8M0 scale-factor layout crashes on sm_121 ("Unknown SF transformation"). Forcing it off routes MoE to the working backends (MARLIN for the NVFP4 experts). (Set via the recipe's `env:` block.) |

### Boot-time recipe-parity sentinel

`VllmBackend.warn_on_recipe_drift(recipe, api_port)` diffs the live `vllm serve ...` cmdline against what `vllm_serve.build_vllm_serve_cmd(recipe)` would have produced and emits a WARNING per mismatch. Catches drift classes the recipe-edit guard alone can't see: helm values hand-edited away from the recipe, stale pod state, and missing `extra_args`. Deliberately non-fatal; the CI test in `tests/test_vllm.py::TestRecipeParityCheck` is the strict gate.

### Deferred tuning items

- **Speculative decoding** - MTP (`qwen3_next_mtp`) loads eager-only on 0.24.0 (cudagraph capture host-OOMs on GB10) and is superseded there by DFlash, which is blocked on a production-safe 35B-A3B drafter (the only public one is an uncensored abliteration) and requires BF16 KV. Not shippable without a drafter plus a correctness pass.
- **Native FP4 MoE backends** (`--moe-backend flashinfer|cutlass`) - sm_121 lacks the tcgen05 tensor cores the native path needs; measured ~16% slower than MARLIN aggregate (vllm#43906). Revisit when a vLLM/FlashInfer release adds sm_121 tensor-core FP4.
- **`--quantization=auto_round`** - dispatches to gptq_marlin on Blackwell. Research-grade, not a flag flip.

## Hooks - owned by the marketplace plugins

All Claude Code hook behavior (Bash guard, post-Bash audit, session-end checklist, branch warning, pre-compact context injection, subagent context injection, plan-review chain) lives in the `bradlay/claude-code-recipes` marketplace plugin set. autosre no longer ships any Claude Code hooks of its own.

### Bare `claude` (online mode)

Once the marketplace is added (`/plugin marketplace add bradlay/claude-code-recipes`) and the plugins are enabled in `~/.claude/settings.json`, every hook fires automatically. autosre has no install/uninstall step here.

The bash-guard plugin reads custom rules from `${XDG_CONFIG_HOME}/claude-bash-guard/rules.yaml` (or `$CLAUDE_BASH_GUARD_RULES_FILE`). The sddcinfo + autosre opinionated rules (python-c uplift, venv backdoors, recipe-yaml protection, sddc-CLI routing, etc.) live there.

### `autosre claude` (offline / local mode)

Offline mode runs a **near-clean Claude Code session**: all marketplace plugins disabled and an empty hooks block, with **one exception**, the `plan-review-loop` plugin. Plans still get reviewed, but **100% locally** against the local qwen, with no interactive backend picker and no cloud review. `autosre claude` sets `CLAUDE_PLAN_REVIEW_LOCAL_URL` (the pinned coding vLLM, so the plugin's local provider can reach it) and `CLAUDE_PLAN_REVIEW_CHAIN=local` (so the hook forces a qwen-only review and skips the picker). This is deliberate: the local qwen drives the session and can't reliably render the picker's `AskUserQuestion`, so a forced local chain is both the "keep it local" behavior and the reliable one. The interactive picker stays available in **bare cloud `claude`** (where a capable model can render it). The other hooks (commit-checklist Stop, bash-guard prompts, etc.) remain off as friction without payoff when iterating locally.

When invoked, `autosre claude`:

1. Verifies the k3s vLLM is healthy (with `--auto-start`, scales it up first via `autosre start`); the proxy is the `autosre-proxy` pod, nothing is started on the host.
2. Writes two **per-launch** temp files (keyed on a fresh `AUTOSRE_RUN_ID` UUID so concurrent launches don't collide):
   - `/tmp/autosre-settings-<uuid>.json` - Claude Code settings with permissive `permissions.allow`, the local model id pinned everywhere, and `env` overrides for the Anthropic proxy. It writes an `enabledPlugins` map with every recipes plugin explicitly `false` EXCEPT `plan-review-loop` (set `true`, defaulted to local qwen), plus an explicit empty `hooks: {}` block: OMITTING those keys would let lower-precedence user config re-enable marketplace plugins and hooks, which is exactly the fall-through this guards against.
   - `/tmp/autosre-mcp-<uuid>.json` - MCP config with `autosre-fetch`, `autosre-search`, `autosre-capabilities` servers.
3. Passes them via `--settings=<file>` and `--mcp-config=<file>`, then `os.execvpe("claude", ...)`.

To re-enable any of the recipes plugins for a specific offline session, flip its entry to `true` in the `enabledPlugins` block in `autosre/commands/claude.py` (not `cli.py`; there is no env-var opt-in).

## Plan review

Plan review is owned by the `plan-review-loop@claude-code-recipes` marketplace plugin. Source: `~/projects/claude-code-recipes/plugins/plan-review-loop/`.

The plugin's chain defaults to `["codex", "gemini", "claude"]`. To opt the local vLLM in as a primary or shadow provider, set:

- `CLAUDE_PLAN_REVIEW_CHAIN=local,codex,...` - full chain participation
- `CLAUDE_PLAN_REVIEW_SHADOW=local` - runs after the primary in a detached background process and writes a separate cycle log marked `shadow=true`. Use `bin/plan-review-quality` to compare primary vs shadow agreement.

The plugin's local provider hits `CLAUDE_PLAN_REVIEW_LOCAL_URL` and auto-discovers the model via `/v1/models`. On this stack nothing listens on localhost: the coding vLLM is the `autosre-vllm-local` k3s ClusterIP service at its pinned address `http://10.96.0.30:8010` (statically pinned in `helm/autosre/values.yaml`, mirrored by `autosre.config.K3S_VLLM_URL`). `autosre claude` **enables** plan-review-loop in offline mode (see [`autosre claude` (offline / local mode)](#autosre-claude-offline--local-mode)) and sets `CLAUDE_PLAN_REVIEW_LOCAL_URL` (this pinned address) + `CLAUDE_PLAN_REVIEW_CHAIN=local`, so offline plans are reviewed 100% by the local qwen with no interactive picker. (Use bare cloud `claude` if you want the picker to choose a cloud reviewer.)

## Writing conventions

Everything committed must read as human-written, in comments and docstrings as
much as in user-facing strings:

- No em-dashes or en-dashes. Use a comma, a colon, or parentheses.
- No AI-speak: skip stock hype words and filler openers; write plainly.
- No decorative emoji (functional UI glyphs are fine).
- No hand-authored code file over 1000 lines. Split into modules.
- No noise comments: never narrate the next line ("# Build the payload") and
  never commit commented-out code (ruff ERA enforces the latter). Comments
  say why, not what.

Strip dashes and emoji with `sddc repo audit prose --fix`; reword AI-speak and
delete narration by hand.
