# Translation A/B - FP8_024 vs NVFP4_024

- FP8_024: 72 records (72 referenced, 0 unreferenced)
- NVFP4_024: 72 records (72 referenced, 0 unreferenced)

## Latency
| percentile | FP8_024 ms | NVFP4_024 ms | delta ms |
|---|---:|---:|---:|
| p50 | 405.6 | 397.6 | -8.00 |
| p90 | 538.9 | 483.7 | -55.20 |
| p99 | 635.3 | 556.6 | -78.70 |

## sacreBLEU (referenced pairs)
| target | FP8_024 BLEU | NVFP4_024 BLEU | delta |
|---|---:|---:|---:|
| en | 36.42 | 39.14 | +2.72 |
| ja | 43.91 | 46.46 | +2.55 |

