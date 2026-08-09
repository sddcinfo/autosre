# Translation A/B - FP8_022 vs NVFP4_024

- FP8_022: 72 records (72 referenced, 0 unreferenced)
- NVFP4_024: 72 records (72 referenced, 0 unreferenced)

## Latency
| percentile | FP8_022 ms | NVFP4_024 ms | delta ms |
|---|---:|---:|---:|
| p50 | 368.7 | 397.6 | +28.90 |
| p90 | 505.8 | 483.7 | -22.10 |
| p99 | 567.9 | 556.6 | -11.30 |

## sacreBLEU (referenced pairs)
| target | FP8_022 BLEU | NVFP4_024 BLEU | delta |
|---|---:|---:|---:|
| en | 35.51 | 39.14 | +3.63 |
| ja | 45.3 | 46.46 | +1.16 |

