# Qwen4-35B-A3B-FP8 on 1x RTX PRO 6000 — TP1, NVFP4 KV, MTP3 (vLLM Baseline)

Stock vLLM baseline deployment on 1x RTX PRO 6000 Blackwell Workstation (`sm_120a`), following the official
[vLLM `rtx_pro_6000` recipe](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B?hardware=rtx_pro_6000) with no custom
patches or overlays.

## Recipe

| | |
|---|---|
| Model | [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) @ `7e689cc8aa1658cac9c3186dacd502852f312385` (blockwise FP8 `[128, 128]`, 37.5 GiB GPU weights + 20.5 GB CPU-offloaded N-gram table) |
| Image | `vllm/vllm-openai:qwen4` (`sha256:63a160da…d286`; vLLM `0.1.dev26393+gf247de72b`, PyTorch `2.14.0+cu132`, CUDA `13.2`, Transformers `5.24.1`) |
| Frontend | Rust frontend (`VLLM_USE_RUST_FRONTEND=1`) |
| Parallelism | TP1 (`CUDA_VISIBLE_DEVICES=0`, single RTX PRO 6000 96 GB) |
| Speculative | MTP (1 layer, `qwen4_exp_mtp`), 3 draft tokens (`{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}`) |
| Backends | `GDN_ATTN` (CuTe-DSL SM120a) for 30 linear layers, `QWEN4_EXP_QSA_TRITON` + `QWEN4_EXP_QSA_INDEXER` for 10 sparse layers, `TritonOrDeepGemmExperts` (FP8 W8A8) for 40 MoE layers + MTP, `FLASH_ATTN` for 27 vision blocks, `Qwen4ExpPLEFp8EmbeddingMethod` (CPU-offloaded Engram) |
| KV cache | Native NVFP4 (`--kv-cache-dtype nvfp4`), FP8 indexer cache (`--attention-config.indexer_kv_dtype fp8`), 38.33 GiB allocated (2,828 blocks, 2,176 tokens/block, **5,713,627 tokens** = **5.45x** concurrency at 1M context), prefix caching enabled |
| Limits | `--max-model-len auto` (auto-fitted to full native `1048576`), `--gpu-memory-utilization 0.9`, `--disable-flashinfer-autotune` |
| Parsers | `--enable-auto-tool-choice`, `--tool-call-parser qwen4`, `--reasoning-parser qwen4` |
| Host | Linux `7.0.0-44-generic`, AMD Ryzen Threadripper PRO 9965WX (24C/48T), 215 GiB RAM, NVIDIA driver `595.99.02`, 450 W enforced GPU power limit |

Launch: [`serve.sh`](serve.sh) (`HF_HOME_HOST` defaults to `~/.cache/huggingface`; listens on `:8000`, model name `qwen4-35b-a3b`).

> **Notes for future optimization:** `--disable-flashinfer-autotune` is kept from the official recipe for faster
> cold startup (~2 min including JIT); removing it can improve prefill throughput. At `--gpu-memory-utilization 0.9`,
> 84.6 GiB / 95.6 GiB is used, leaving ~5.57 GiB free GPU headroom beyond vLLM's 38.33 GiB extensible KV cache
> (up to ~47.04 GiB / ~7.0M tokens if `--kv-cache-memory=50507067392` is passed).

## Speeds at 450 W (TP1 Baseline, NVFP4 KV)

Measured 2026-12-03 with GPU 0 at a 450 W enforced power limit, server otherwise idle (verified: zero competing
requests; benchmark request and generation token counts match backend Prometheus counters on every round).

### Decode — `bench/coding.py`

Coding prompts (~255–265 prompt tokens), 1,536 output tokens per request (all length-capped), temperature 0,
thinking on (template default, `reasoning_effort=high`), unique cache salt per request (0 cached tokens verified).
C1: 5 rounds; C4/C8/C16/C32: 3 rounds.

| Concurrency | Aggregate output tok/s (median) | Rounds | Per-request decode tok/s | Median TTFT | MTP accepted / step |
|---|---|---|---|---|---|
| C1 | **230.2** | 221.7 – 235.4 | 231.2 | 37 ms | 1.32 (44.1%) |
| C4 | **609.8** | 598.4 – 617.6 | 155.8 | 74 ms | 1.23 (40.8%) |
| C8 | **936.2** | 933.3 – 936.3 | 120.2 | 103 ms | 1.28 (42.7%) |
| C16 | **1,453.0** | 1,440.3 – 1,456.9 | 94.2 | 130 ms | 1.25 (41.7%) |
| C32 | **2,206.4** | 2,184.2 – 2,216.5 | 72.1 | 283 ms | 1.27 (42.3%) |

Aggregate = total completion tokens / batch wall time (includes prefill and client overhead).

### Decode matrix — `bench/step_matrix.py` (Prose / Coding / Counting)

One pass per cell, 1,024 output tokens, temperature 0, cold prefix verified (0 cached tokens, 0 competing requests).
Reports steady-window aggregate tok/s, per-user tok/s, median TTFT, and `/metrics`-derived `ms/step`, `tok/step`,
and MTP draft acceptance %.

| Workload | C | Steady aggregate tok/s | E2E aggregate tok/s | Per-user tok/s | ms/step | tok/step | MTP accept % | TTFT p50 |
|---|---|---|---|---|---|---|---|---|
| Prose (short story) | 1 | **204.9** | 204.2 | 204.9 | 10.0 | 2.06 | 35.2% | 20 ms |
| | 2 | **336.6** | 329.7 | 168.3 | 11.7 | 1.97 | 32.3% | 41 ms |
| | 4 | **550.5** | 539.7 | 137.6 | 14.2 | 1.95 | 31.8% | 29 ms |
| | 8 | **839.7** | 818.7 | 105.0 | 19.0 | 1.99 | 33.0% | 47 ms |
| | 16 | **1,323.5** | 1,282.7 | 82.7 | 24.0 | 1.98 | 32.8% | 67 ms |
| | 32 | **2,080.4** | 2,012.4 | 65.0 | 30.4 | 1.98 | 32.5% | 98 ms |
| Coding (Python + tests) | 1 | **251.1** | 249.9 | 251.1 | 10.1 | 2.55 | 51.6% | 21 ms |
| | 2 | **428.8** | 420.7 | 214.4 | 12.0 | 2.58 | 52.7% | 25 ms |
| | 4 | **677.3** | 649.9 | 169.3 | 14.7 | 2.50 | 49.9% | 29 ms |
| | 8 | **996.2** | 968.4 | 124.5 | 20.0 | 2.49 | 49.6% | 34 ms |
| | 16 | **1,567.9** | 1,506.7 | 98.0 | 25.7 | 2.52 | 50.7% | 59 ms |
| | 32 | **2,611.5** | 2,461.1 | 81.6 | 29.9 | 2.44 | 48.0% | 75 ms |
| Counting (1…400 in words) | 1 | **267.1** | 265.5 | 267.1 | 10.2 | 2.72 | 57.2% | 25 ms |
| | 2 | **473.1** | 464.9 | 236.5 | 11.8 | 2.80 | 60.1% | 26 ms |
| | 4 | **812.8** | 802.9 | 203.2 | 14.1 | 2.86 | 62.1% | 30 ms |
| | 8 | **1,257.5** | 1,232.9 | 157.2 | 18.2 | 2.86 | 61.9% | 38 ms |
| | 16 | **2,045.6** | 2,003.2 | 127.8 | 22.4 | 2.86 | 62.1% | 74 ms |
| | 32 | **3,150.3** | 3,056.8 | 98.4 | 29.1 | 2.86 | 62.0% | 106 ms |
| **Mean (Prose/Coding/Counting)** | **1** | **241.0** | — | **241.0** | **10.12** | **2.44** | **48.0%** | — |
| | **2** | **412.8** | — | **206.4** | **11.86** | **2.45** | **48.4%** | — |
| | **4** | **680.2** | — | **170.0** | **14.34** | **2.44** | **47.9%** | — |
| | **8** | **1,031.1** | — | **128.9** | **19.04** | **2.45** | **48.2%** | — |
| | **16** | **1,645.7** | — | **102.9** | **24.04** | **2.46** | **48.6%** | — |
| | **32** | **2,614.1** | — | **81.7** | **29.79** | **2.43** | **47.5%** | — |

### Prefill — `bench/prefill.py`

Unique random-token prompts sent as token IDs, `max_tokens=1`, zero cached tokens verified. Median of 3 reps.

| Workload | TTFT | Prefill tok/s |
|---|---|---|
| 1 × 1K tokens | 0.046 s | 22,256 |
| 1 × 4K tokens | 0.150 s | 27,313 |
| 1 × 16K tokens | 0.613 s | 26,735 |
| 1 × 64K tokens | 2.531 s | 25,889 |
| 1 × 128K tokens | 5.218 s | 25,117 |
| C1 × 8K tokens | 0.297 s | **27,578** |
| C4 × 8K tokens | 1.200 s (last) | **27,295** (aggregate) |
| C8 × 8K tokens | 2.410 s (last) | **27,195** (aggregate) |
| C16 × 8K tokens | 4.836 s (last) | **27,101** (aggregate) |
| C32 × 8K tokens | 9.736 s (last) | **26,924** (aggregate) |

Raw outputs: [`results/450w-2026-12-03/`](results/450w-2026-12-03).

## Reproduce

```bash
./serve.sh
python3 bench/coding.py --base-url http://127.0.0.1:8000 --model qwen4-35b-a3b --metrics-port 8000 --gpu-count 1 --concurrency 1 --rounds 5 --output out/decode-c1
python3 bench/coding.py --base-url http://127.0.0.1:8000 --model qwen4-35b-a3b --metrics-port 8000 --gpu-count 1 --concurrency 4 8 --rounds 3 --output out/decode-c4c8
python3 bench/coding.py --base-url http://127.0.0.1:8000 --model qwen4-35b-a3b --metrics-port 8000 --gpu-count 1 --concurrency 16 32 --rounds 3 --output out/decode-c16c32
python3 bench/step_matrix.py --port 8000 --model qwen4-35b-a3b --levels 1,2,4,8,16,32 --max-tokens 1024 --output out/step-matrix/w450.json
python3 bench/prefill.py --base-url http://127.0.0.1:8000 --model qwen4-35b-a3b --label w450 --lengths 1024 4096 16384 65536 131072 --reps 3 --concurrent 1 4 8 16 32 --concurrent-length 8192 --output out/prefill
```
