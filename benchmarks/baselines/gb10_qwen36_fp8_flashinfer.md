# baseline: gb10_qwen36_fp8_flashinfer (20260627T204057)

## Environment

- **hostname**: `gb10`
- **platform**: `Linux-6.17.0-1021-nvidia-aarch64-with-glibc2.39`
- **python**: `3.14.4`
- **model_id**: `Qwen/Qwen3.6-35B-A3B-FP8`
- **autosre_sha**: `ce359d3`
- **gpu**: `NVIDIA GB10`
- **recipe_hashes**: `{'autosre/backends/recipes/gemma4-26b-a4b-fp8.yaml': '38439e56083599850223b816df8ecc08431d1d30307699649c683ec5baffc1c5', 'autosre/backends/recipes/qwen3-vl-32b-fp8.yaml': '7b9022d44128262946d8d7b109d9a896343cb7aa665fe8ae2038f571ad8c94c5', 'autosre/backends/recipes/qwen3.6-35b-a3b-fp8-coding.yaml': '4426ad560c8670a408f9305a6bf3ee08ce401e0f96dbb17a018d89516ca9b37d', 'autosre/backends/recipes/qwen3.6-35b-a3b-fp8.yaml': '48dc2c902037c9841fadb31a90348a25cbe38d1acbda402949826e130bea6590'}`

## Config

```json
  "duration_seconds": 60,
  "warmup_seconds": 15,
  "translation_concurrency": 1,
  "translation_rps": 2.0,
  "coding_concurrency": 2,
  "saturate_slots": False,
  "saturate_concurrency": 16,
  "run_proxy_check": True,
  "vllm_url": 'http://10.96.0.30:8010',
  "proxy_url": 'http://10.96.0.31:8011',
  "model_id": 'Qwen/Qwen3.6-35B-A3B-FP8',
```

## Per-workload results

| Workload | Phase | Samples | TTFT p50 (ms) | TTFT p95 (ms) | TTFT p99 (ms) | TPS p50 | TPS agg | Errors | Wall (s) |
|---|---|---|---|---|---|---|---|---|---|
| translation | isolated | 202 | 108 | 113 | 115 | 57.44 | 36.36 | 0 | 60.2 |
| coding | isolated | 28 | 262 | 301 | 314 | 45.89 | 78.92 | 0 | 75.1 |
| translation | contention | 120 | 151 | 158 | 184 | 33.09 | 17.84 | 0 | 72.7 |
| coding | contention | 21 | 358 | 391 | 392 | 29.56 | 52.91 | 0 | 72.7 |

## Scheduler counters (during contention)

- `preemptions_delta`: **0**
- `requests_running_peak`: 3.0
- `requests_waiting_peak`: 0.0
- `kv_cache_pct_peak`: 0.008
- `queue_time_avg_ms`: 1051.7
- `prefix_cache_hit_pct`: 20.6

## Proxy sanity (`:8011/v1/messages`)

- status: **OK**
- `message_start`: True
- `content_block_delta` count: 2
- `message_stop`: True
- `upstream_error`: None
- elapsed: 142.2 ms

