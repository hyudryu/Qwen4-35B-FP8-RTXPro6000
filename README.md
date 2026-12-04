# Qwen4-35B-FP8-RTXPro6000

Qwen4-35B-A3B (FP8) served with vLLM on 1x RTX PRO 6000 Blackwell Workstation: TP1, Rust frontend, native NVFP4 KV
cache with FP8 QSA indexer cache, full 1,048,576-token context, and MTP with 3 draft tokens
(`index_share_for_mtp_iteration=true`). The full recipe, launch script, and raw results are in
[`recipes/vllm-baseline/`](recipes/vllm-baseline).

## Decode speeds

Measured with `bench/coding.py` on 2026-12-03. Each request has a ~255–265-token coding prompt and generates 1,536
tokens (temperature 0, thinking on, no prefix-cache hits). Aggregate = total completion tokens / batch wall time,
median across rounds (C1: 5 rounds, C4/C8: 3 rounds).

### 450 W GPU

| Concurrency | Aggregate tok/s | Per-request tok/s | Median TTFT | MTP accepted / step |
|---|---|---|---|---|
| C1 | **230.2** | 231.2 | 37 ms | 1.32 (44.1%) |
| C4 | **609.8** | 155.8 | 74 ms | 1.23 (40.8%) |
| C8 | **936.2** | 120.2 | 103 ms | 1.28 (42.7%) |

## Prefill speeds

| Workload | 450 W tok/s |
|---|---|
| 1 × 64K tokens | 25,718 |
| 1 × 128K tokens | 25,007 |
| C1 / C4 / C8 × 8K tokens (aggregate) | 27,301 / 27,254 / 27,165 |

Per-length prefill results, round ranges and the reproduction commands are in the
[recipe README](recipes/vllm-baseline/README.md).
