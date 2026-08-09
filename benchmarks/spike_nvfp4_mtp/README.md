# vLLM spike harness (NVFP4 + MTP, reusable)

A reusable single-tenant A/B harness for evaluating a new vLLM image / model /
quantization / flag combination on the GB10 against the production FP8 stack, under
locked clocks, before any committed promotion. Built for the NVFP4/MTP spike (plan
`bright-shimmying-hippo`) but data-driven so the next spike is a `configs.yaml` edit,
not a code change.

## What it does

For each challenger it: vacates the GPU (durable latch), boots the challenger as a
throwaway single-tenant Deployment on a dynamic ClusterIP (production transport, not
port-forward), runs the clock-locked perf harness, captures first-token logprobs and
translation generations, records the boot-time memory breakdown, tears down, and writes
a report. A memory/load watchdog tears the challenger down on unified-memory / swap /
load breach (the MTP host-OOM guard).

Safety comes from `autosre.dedicated`: `up_spike` / `down` / `promote_spike` use the same
durable latch + snapshot + boot-reconcile as imagegen mode, so a crash or reboot never
strands the box at 0 replicas (a crashed spike reconciles by restoring shared FP8).

## Files

| File | Role |
|------|------|
| `configs.yaml` | **The registry.** Challenger definitions (image/model/quant/overrides). Add an entry for the next spike. |
| `run_spike.py` | Orchestrator CLI (`vacate` / `run` / `restore` / `promote` / `score` / `status`). |
| `staging.py` | Renders + manages the throwaway Deployment+Service (dynamic ClusterIP), parses boot-log memory. |
| `spike_quality.py` | First-token logit-cosine + argmax agreement (the FFAI rigor lesson: gate on cosine, not just BLEU). |
| `translation_benchmark.py` + `corpus/` | Vendored sacreBLEU/COMET harness + 72-pair EN<->JA corpus. |
| `outputs/`, `reports/` | Per-config generations and JSON reports. |

## Run it

```bash
# prereqs: 0.24.0 image pulled; clock-lock wrapper installed; pip install unbabel-comet
python run_spike.py status                       # latch + pods + host mem
python run_spike.py vacate                        # scribe+vLLM -> 0, wait-for-delete
python run_spike.py run --config fp8_0.24          # quality gold / dedicated FP8 reference
python run_spike.py run --config nvfp4_0.24         # headline
python run_spike.py run --config nvfp4_0.24 --util 0.68   # retuned-util memory mode
python run_spike.py run --config mtp_0.24           # eager MTP smoke (non-perf)

# offline scoring (after teardown, off the GPU):
python run_spike.py score --ref outputs/fp8_0.24.firsttoken.json \
                          --cand outputs/nvfp4_0.24.firsttoken.json --out reports/cosine_nvfp4.json
CUDA_VISIBLE_DEVICES= python translation_benchmark.py --score-only \
    --runs-a outputs/fp8_0.24.translate.jsonl --runs-b outputs/nvfp4_0.24.translate.jsonl \
    --report reports/bleu_nvfp4.md

# finalize:
python run_spike.py restore                        # reject -> exact FP8
# or promote the winning shared-production variant (keeps priority + preempt from base):
python run_spike.py promote --util 0.68            # tag/model default to NVFP4/0.24
```

## Add a challenger (next spike)

Edit `configs.yaml`, add under `configs:`:

```yaml
  my_new_config:
    image: "0.24"        # a key under defaults.images (add the image there if new)
    model: nvfp4         # a key under defaults.models
    quantization: ""     # "" omits --quantization (auto-detect); or "fp8" etc.
    # optional overrides: util, max_model_len, max_num_seqs, mem_limit, extra_args, env
```

Then `python run_spike.py run --config my_new_config`. No code change.

## Guardrails

- Every challenger is single-tenant (the harness omits priority scheduling + the preempt
  patch); numbers are a dedicated-mode A/B and are **not** comparable to the shared
  production baseline.
- `promote` is uncommitted (live helm `--set`, values.yaml still pins FP8/0.22, so the
  recipe-parity sentinel WARNs). The committed pin/recipe/helm switch is a separate,
  E2E-gated follow-up.
- Never reboots the box.
