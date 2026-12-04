# Qwen4-35B-FP8-RTXPro6000

Serving `Qwen/Qwen4-35B-A3B-FP8` with vLLM on NVIDIA RTX PRO 6000 Blackwell Workstation (`sm_120`, 96 GB GDDR7,
450 W cap) with full 1,048,576-token context, native NVFP4 KV cache + FP8 QSA indexer cache, and MTP speculative
decoding (`index_share_for_mtp_iteration=true`).

- **Baseline (TP1):** [`recipes/vllm-baseline/`](recipes/vllm-baseline) — stock `vllm/vllm-openai:qwen4`, DeepGEMM
  FP8 MoE, MTP `K=3`, 38.33 GiB KV pool (5.71M tokens, 5.45× at 1M context).
- **V1 Tuned (SM120 — TP1 RAM Engram, TP1 SSD Engram, TP2):** [`recipes/vllm-v1/`](recipes/vllm-v1) — SM120 kernel
  patches (HyperConnection small-M/Triton kernels, SM120 skinny GEMM plans + `lm_head` cuBLAS cliff padding for TP1
  and TP2, active-row DeepGEMM SiLU+quant), `--moe-backend humming` (W8A16), FlashInfer autotune enabled, MTP `K=2`,
  expanded 45.0 GiB KV pool on TP1 (6.79M tokens, 6.47× at 1M context, 96.8% VRAM), and FlashInfer PCIe IPC all-reduce
  on TP2 (15.98M tokens, 15.24× at 1M context). **Zero weight or head quantization beyond the official checkpoint.**

## Headline summary (450 W GPU, NVFP4 KV)

| Metric | TP1 Baseline (`NVFP4 KV`, RAM Engram) | TP1 V1 (`NVFP4 KV`, RAM Engram) | TP1 V1 SSD Engram (`NVFP4 KV`, `disk_offload`) | TP2 V1 (`NVFP4 KV`, RAM Engram) |
|---|---:|---:|---:|---:|
| **GPUs / VRAM used** | 1× (85.6 GiB / 87.4%) | 1× (94.8 GiB / 96.8%) | 1× (94.8 GiB / 96.8%) | 2× (90.2 GiB/GPU / 92.1%) |
| **Container host RAM** | ~57 GiB | 57.4 GiB | **25.5 GiB (-31.9 GiB)** | 83.9 GiB |
| **KV pool (1M concurrency)** | 5.71M tok (5.45×) | **6.79M tok (6.47×)** | 6.45M–6.79M tok† | **15.98M tok (15.24×)** |
| **Step Matrix Mean C1** | 241.0 tok/s · 10.12 ms | **308.6 tok/s · 7.39 ms (+28%)** | 293.8 tok/s · 7.67 ms (+22%) | **447.3 tok/s · 5.13 ms (+86%)** |
| **Step Matrix Mean C8** | 1,031.1 tok/s · 19.04 ms | **1,368.3 tok/s · 13.28 ms (+33%)** | 1,319.3 tok/s · 13.93 ms (+28%) | **2,042.9 tok/s · 8.82 ms (+98%)** |
| **Step Matrix Mean C32** | 2,614.1 tok/s · 29.79 ms | **3,185.7 tok/s · 22.85 ms (+22%)** | 2,905.1 tok/s · 25.17 ms (+11%) | **4,759.3 tok/s · 15.34 ms (+82%)** |
| **Coding 1536t C1 (median)** | 230.2 tok/s | **302.3 tok/s (+31%)** | — | **421.7 tok/s (+83%)** |
| **Coding 1536t C32 (median)** | 2,206.4 tok/s | **2,853.4 tok/s (+29%)** | — | **4,221.7 tok/s (+91%)** |
| **Prefill 1 × 64K** | 25,889 tok/s | 24,410 tok/s (-5.7%) | 22,724 tok/s (-12.2%) | **33,591 tok/s (+29.8%)** |
| **Prefill C8 × 8K (agg)** | 27,195 tok/s | 25,718 tok/s (-5.4%) | 23,586 tok/s (-13.3%) | **34,639 tok/s (+27.4%)** |

† The SSD Engram benchmark run used the same 45.0 GiB KV reservation and identical VRAM (`94.8 GiB`) as TP1 V1 RAM
Engram, reporting 6.45M tokens without `--max-model-len auto` / Rust frontend; [`serve-ssd-engram.sh`](recipes/vllm-v1/serve-ssd-engram.sh)
matches the full `serve.sh` flags.

## Decode speeds (Coding, `bench/coding.py`, 450 W, NVFP4 KV)

Each request has a ~255–265-token coding prompt and generates 1,536 tokens (temperature 0, thinking on, cold prefix
verified). Aggregate = total completion tokens / batch wall time, median across rounds (C1: 5 rounds, C4–C32: 3 rounds).

| Concurrency | TP1 Baseline (`NVFP4 KV`) | TP1 V1 (`NVFP4 KV`, Humming + SM120) | TP2 V1 (`NVFP4 KV`, Humming + SM120) |
|---|---:|---:|---:|
| **C1** | 230.2 tok/s (231.2/u · 37 ms TTFT) | **302.3 tok/s** (303.7/u · 28 ms TTFT) | **421.7 tok/s** (424.3/u · 24 ms TTFT) |
| **C4** | 609.8 tok/s (155.8/u · 74 ms TTFT) | **792.2 tok/s** (206.5/u · 49 ms TTFT) | **1,125.1 tok/s** (291.7/u · 76 ms TTFT) |
| **C8** | 936.2 tok/s (120.2/u · 103 ms TTFT) | **1,254.4 tok/s** (162.0/u · 91 ms TTFT) | **1,870.7 tok/s** (244.3/u · 103 ms TTFT) |
| **C16** | 1,453.0 tok/s (94.2/u · 130 ms TTFT) | **1,866.1 tok/s** (121.5/u · 166 ms TTFT) | **2,805.9 tok/s** (185.8/u · 163 ms TTFT) |
| **C32** | 2,206.4 tok/s (72.1/u · 283 ms TTFT) | **2,853.4 tok/s** (92.7/u · 302 ms TTFT) | **4,221.7 tok/s** (139.7/u · 212 ms TTFT) |

## Decode matrix (Prose / Coding / Counting, `bench/step_matrix.py`, 450 W, NVFP4 KV)

1,024 output tokens, temperature 0, cold prefix verified, steady-window aggregate tok/s and `/metrics`-derived `ms/step`
and `tok/step`.

### Mean across Prose / Coding / Counting

| Concurrency | TP1 Baseline (`NVFP4 KV`) | TP1 V1 RAM Engram (`NVFP4 KV`) | TP1 V1 SSD Engram (`NVFP4 KV`) | TP2 V1 RAM Engram (`NVFP4 KV`) |
|---|---|---|---|---|
| **C1** | 241.0 · 10.12 ms · 2.44 | **308.6 · 7.39 ms · 2.28** | 293.8 · 7.67 ms · 2.25 | **447.3 · 5.13 ms · 2.30** |
| **C2** | 412.8 · 11.86 ms · 2.45 | **521.2 · 8.79 ms · 2.29** | 499.0 · 9.20 ms · 2.30 | **767.5 · 6.02 ms · 2.31** |
| **C4** | 680.2 · 14.34 ms · 2.44 | **862.5 · 10.44 ms · 2.25** | 832.1 · 10.98 ms · 2.28 | **1,262.0 · 7.19 ms · 2.27** |
| **C8** | 1,031.1 · 19.04 ms · 2.45 | **1,368.3 · 13.28 ms · 2.26** | 1,319.3 · 13.93 ms · 2.29 | **2,042.9 · 8.82 ms · 2.25** |
| **C16** | 1,645.7 · 24.04 ms · 2.46 | **2,080.1 · 17.65 ms · 2.28** | 1,958.8 · 18.65 ms · 2.27 | **3,138.6 · 11.61 ms · 2.27** |
| **C32** | 2,614.1 · 29.79 ms · 2.43 | **3,185.7 · 22.85 ms · 2.27** | 2,905.1 · 25.17 ms · 2.27 | **4,759.3 · 15.34 ms · 2.28** |

### Per-workload breakdown (TP1 V1 RAM Engram vs TP2 V1 RAM Engram)

| Workload | C1 | C2 | C4 | C8 | C16 | C32 |
|---|---|---|---|---|---|---|
| **TP1 V1 — Prose** | 260.9 · 7.3 ms · 1.91 | 430.7 · 8.8 ms · 1.89 | 730.6 · 10.4 ms · 1.90 | 1,159.4 · 13.3 ms · 1.92 | 1,748.0 · 17.5 ms · 1.91 | 2,670.2 · 22.8 ms · 1.90 |
| **TP1 V1 — Coding** | 319.9 · 7.4 ms · 2.36 | 534.1 · 8.9 ms · 2.37 | 844.5 · 10.8 ms · 2.28 | 1,326.6 · 13.9 ms · 2.30 | 1,991.5 · 18.9 ms · 2.35 | 3,055.4 · 24.2 ms · 2.31 |
| **TP1 V1 — Counting** | 344.9 · 7.5 ms · 2.57 | 598.8 · 8.7 ms · 2.61 | 1,012.5 · 10.1 ms · 2.57 | 1,618.9 · 12.7 ms · 2.56 | 2,500.9 · 16.6 ms · 2.60 | 3,831.5 · 21.6 ms · 2.59 |
| **TP2 V1 — Prose** | 386.3 · 5.1 ms · 1.97 | 636.7 · 6.0 ms · 1.90 | 1,065.7 · 7.2 ms · 1.91 | 1,736.7 · 8.8 ms · 1.91 | 2,636.5 · 11.6 ms · 1.92 | 3,999.3 · 15.3 ms · 1.91 |
| **TP2 V1 — Coding** | 460.4 · 5.1 ms · 2.36 | 805.4 · 6.1 ms · 2.44 | 1,241.0 · 7.3 ms · 2.28 | 1,991.1 · 9.2 ms · 2.28 | 3,073.9 · 12.0 ms · 2.31 | 4,664.0 · 16.0 ms · 2.34 |
| **TP2 V1 — Counting** | 495.1 · 5.2 ms · 2.56 | 860.4 · 6.0 ms · 2.60 | 1,479.2 · 7.1 ms · 2.61 | 2,400.8 · 8.5 ms · 2.55 | 3,705.5 · 11.2 ms · 2.59 | 5,614.6 · 14.7 ms · 2.58 |

## Prefill speeds (`bench/prefill.py`, 450 W, NVFP4 KV)

| Workload | TP1 Baseline (`NVFP4 KV`) | TP1 V1 RAM Engram (`NVFP4 KV`) | TP1 V1 SSD Engram (`NVFP4 KV`) | TP2 V1 RAM Engram (`NVFP4 KV`) |
|---|---:|---:|---:|---:|
| 1 × 4K tokens | 27,313 | 25,711 | 23,475 | **33,398** |
| 1 × 16K tokens | 26,735 | 24,956 | 23,139 | **34,072** |
| 1 × 64K tokens | 25,889 | 24,410 | 22,724 | **33,591** |
| 1 × 128K tokens | 25,117 | 23,835 | 22,127 | **32,354** |
| C1 × 8K (agg) | 27,578 | 25,981 | 24,548 | **35,685** |
| C4 × 8K (agg) | 27,295 | 25,786 | 23,958 | **34,828** |
| C8 × 8K (agg) | 27,195 | 25,718 | 23,586 | **34,639** |
| C16 × 8K (agg) | 27,101 | 25,699 | — | **34,395** |
| C32 × 8K (agg) | 26,924 | 25,618 | — | **34,084** |

Full patch diffs, engineering notes, SSD vs RAM Engram analysis, correctness gates, and "tried and dropped" ablations
are in [`recipes/vllm-v1/README.md`](recipes/vllm-v1/README.md).
