# Qwen4-35B-FP8-RTXPro6000

Qwen4-35B-A3B (FP8) served with vLLM on 1x RTX PRO 6000 Blackwell Workstation: TP1, Rust frontend, native NVFP4 KV
cache with FP8 QSA indexer cache (38.33 GiB / 5,713,627 tokens, 5.45x at 1M context), full 1,048,576-token context,
and MTP with 3 draft tokens (`index_share_for_mtp_iteration=true`). The full recipe, launch script, and raw results
are in [`recipes/vllm-baseline/`](recipes/vllm-baseline).

## Decode speeds (Coding, `bench/coding.py`)

Measured on 2026-12-03 at 450 W. Each request has a ~255–265-token coding prompt and generates 1,536 tokens
(temperature 0, thinking on, no prefix-cache hits). Aggregate = total completion tokens / batch wall time, median
across rounds (C1: 5 rounds, C4/C8/C16/C32: 3 rounds).

### 450 W GPU (TP1 Baseline, NVFP4 KV)

| Concurrency | Aggregate tok/s | Per-request tok/s | Median TTFT | MTP accepted / step |
|---|---|---|---|---|
| C1 | **230.2** | 231.2 | 37 ms | 1.32 (44.1%) |
| C4 | **609.8** | 155.8 | 74 ms | 1.23 (40.8%) |
| C8 | **936.2** | 120.2 | 103 ms | 1.28 (42.7%) |
| C16 | **1,453.0** | 94.2 | 130 ms | 1.25 (41.7%) |
| C32 | **2,206.4** | 72.1 | 283 ms | 1.27 (42.3%) |

## Decode matrix (Prose / Coding / Counting, `bench/step_matrix.py`)

One pass per cell, 1,024 output tokens, temperature 0, cold prefix verified, steady-window aggregate tok/s and
`/metrics`-derived `ms/step` and `tok/step` (450 W, TP1 Baseline, NVFP4 KV):

| Workload | C1 | C2 | C4 | C8 | C16 | C32 |
|---|---|---|---|---|---|---|
| **Prose** (tok/s · ms/step · tok/step) | 204.9 · 10.0 ms · 2.06 | 336.6 · 11.7 ms · 1.97 | 550.5 · 14.2 ms · 1.95 | 839.7 · 19.0 ms · 1.99 | 1,323.5 · 24.0 ms · 1.98 | 2,080.4 · 30.4 ms · 1.98 |
| **Coding** (tok/s · ms/step · tok/step) | 251.1 · 10.1 ms · 2.55 | 428.8 · 12.0 ms · 2.58 | 677.3 · 14.7 ms · 2.50 | 996.2 · 20.0 ms · 2.49 | 1,567.9 · 25.7 ms · 2.52 | 2,611.5 · 29.9 ms · 2.44 |
| **Counting** (tok/s · ms/step · tok/step) | 267.1 · 10.2 ms · 2.72 | 473.1 · 11.8 ms · 2.80 | 812.8 · 14.1 ms · 2.86 | 1,257.5 · 18.2 ms · 2.86 | 2,045.6 · 22.4 ms · 2.86 | 3,150.3 · 29.1 ms · 2.86 |
| **Mean** (tok/s · ms/step · tok/step) | **241.0** · **10.12 ms** · 2.44 | **412.8** · **11.86 ms** · 2.45 | **680.2** · **14.34 ms** · 2.44 | **1,031.1** · **19.04 ms** · 2.45 | **1,645.7** · **24.04 ms** · 2.46 | **2,614.1** · **29.79 ms** · 2.43 |

## Prefill speeds (`bench/prefill.py`)

| Workload | 450 W tok/s |
|---|---|
| 1 × 64K tokens | 25,889 |
| 1 × 128K tokens | 25,117 |
| C1 / C4 / C8 / C16 / C32 × 8K tokens (aggregate) | 27,578 / 27,295 / 27,195 / 27,101 / 26,924 |

Per-workload tables, round ranges, and reproduction commands are in the
[recipe README](recipes/vllm-baseline/README.md).
