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
| Speculative | MTP (1 layer), 3 draft tokens (`{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}`) |
| Backends | `GDN_ATTN` (CuTe-DSL SM120a) for 30 linear layers, `QWEN4_EXP_QSA_TRITON` + `QWEN4_EXP_QSA_INDEXER` for 10 sparse layers, `TritonOrDeepGemmExperts` (FP8 W8A8) for 40 MoE layers + MTP, `FLASH_ATTN` for 27 vision blocks, `Qwen4ExpPLEFp8EmbeddingMethod` (CPU-offloaded Engram) |
| KV cache | Native NVFP4 (`--kv-cache-dtype nvfp4`), FP8 indexer cache (`--attention-config.indexer_kv_dtype fp8`), 38.33 GiB allocated (2,828 blocks, 5,713,627 tokens = **5.45x** concurrency at 1M context), prefix caching enabled |
| Limits | `--max-model-len auto` (auto-fitted to full native `1048576`), `--gpu-memory-utilization 0.9`, `--disable-flashinfer-autotune` |
| Parsers | `--enable-auto-tool-choice`, `--tool-call-parser qwen4`, `--reasoning-parser qwen4` |
| Host | Linux `7.0.0-44-generic`, AMD Ryzen Threadripper PRO 9965WX (24C/48T), 215 GiB RAM, NVIDIA driver `595.99.02`, 450 W enforced GPU power limit |

Launch: [`serve.sh`](serve.sh) (`HF_HOME_HOST` defaults to `~/.cache/huggingface`; listens on `:8000`, model name `qwen4-35b-a3b`).

> **Notes for future optimization:** `--disable-flashinfer-autotune` is kept from the official recipe for faster
> cold startup (~2 min including JIT); removing it can improve prefill throughput. At `--gpu-memory-utilization 0.9`,
> 84.6 GiB / 95.6 GiB is used, leaving ~5.6 GiB free GPU headroom beyond vLLM's 38.33 GiB extensible KV cache.

## Speeds at 450 W

Measured 2026-12-03 with GPU 0 at a 450 W enforced power limit, server otherwise idle (verified: zero competing
requests; benchmark request and generation token counts match backend Prometheus counters on every round).

### Decode — `bench/coding.py`

Coding prompts (~255–265 prompt tokens), 1,536 output tokens per request (all length-capped), temperature 0,
thinking on (template default, `reasoning_effort=high`), unique cache salt per request (0 cached tokens verified).
C1: 5 rounds; C4/C8: 3 rounds.

| Concurrency | Aggregate output tok/s (median) | Rounds | Per-request decode tok/s | Median TTFT | MTP accepted / step |
|---|---|---|---|---|---|
| C1 | **230.2** | 221.7 – 235.4 | 231.2 | 37 ms | 1.32 (44.1%) |
| C4 | **609.8** | 598.4 – 617.6 | 155.8 | 74 ms | 1.23 (40.8%) |
| C8 | **936.2** | 933.3 – 936.3 | 120.2 | 103 ms | 1.28 (42.7%) |

Aggregate = total completion tokens / batch wall time (includes prefill and client overhead).

### Prefill — `bench/prefill.py`

Unique random-token prompts sent as token IDs, `max_tokens=1`, zero cached tokens verified. Median of 3 reps.

| Workload | TTFT | Prefill tok/s |
|---|---|---|
| 1 × 1K tokens | 0.049 s | 20,996 |
| 1 × 4K tokens | 0.149 s | 27,434 |
| 1 × 16K tokens | 0.618 s | 26,494 |
| 1 × 64K tokens | 2.548 s | 25,718 |
| 1 × 128K tokens | 5.241 s | 25,007 |
| C1 × 8K tokens | 0.300 s | **27,301** |
| C4 × 8K tokens | 1.202 s (last) | **27,254** (aggregate) |
| C8 × 8K tokens | 2.413 s (last) | **27,165** (aggregate) |

Raw outputs: [`results/450w-2026-12-03/`](results/450w-2026-12-03).

## Reproduce

```bash
./serve.sh
python3 bench/coding.py --base-url http://127.0.0.1:8000 --model qwen4-35b-a3b --metrics-port 8000 --gpu-count 1 --concurrency 1 --rounds 5 --output out/decode-c1
python3 bench/coding.py --base-url http://127.0.0.1:8000 --model qwen4-35b-a3b --metrics-port 8000 --gpu-count 1 --concurrency 4 8 --rounds 3 --output out/decode-c4c8
python3 bench/prefill.py --base-url http://127.0.0.1:8000 --model qwen4-35b-a3b --label w450 --lengths 1024 4096 16384 65536 131072 --reps 3 --concurrent 1 4 8 --concurrent-length 8192 --output out/prefill
```
