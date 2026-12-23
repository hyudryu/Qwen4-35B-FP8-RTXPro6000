# Qwen4-35B-FP8-RTXPro6000

Serving `Qwen/Qwen4-35B-A3B-FP8` with vLLM on NVIDIA RTX PRO 6000 Blackwell Workstation (`sm_120`, 96 GB GDDR7,
450 W cap) with full 1,048,576-token context, native NVFP4 KV cache + FP8 QSA indexer cache, and MTP speculative
decoding (`index_share_for_mtp_iteration=true`).

- **Baseline (TP1):** [`recipes/vllm-baseline/`](recipes/vllm-baseline) — stock `vllm/vllm-openai:qwen4`, DeepGEMM
  FP8 MoE, MTP `K=3`, 38.33 GiB KV pool (5.71M tokens, 5.45× at 1M context).
- **V1 Tuned (SM120 — TP1 RAM/VRAM/SSD Engram + TP2 RAM/VRAM Engram):** [`recipes/vllm-v1/`](recipes/vllm-v1) —
  SM120 kernel patches (HyperConnection small-M/Triton kernels, SM120 skinny GEMM plans + `lm_head` cuBLAS cliff
  padding for TP1 and TP2, active-row DeepGEMM SiLU+quant), `--moe-backend humming` (W8A16), FlashInfer autotune
  enabled, MTP `K=2`, expanded 45.0 GiB KV pool on TP1 (6.79M tokens, 6.47× at 1M context, 96.8% VRAM), and FlashInfer
  PCIe IPC all-reduce on TP2 (14.84M–17.55M tokens). **Zero weight or head quantization beyond the official
  checkpoint.**
- **V2 SM120 Fused Kernels (TP1 + TP2 RAM Engram):** [`recipes/vllm-v2/`](recipes/vllm-v2) — builds on V1 with a
  custom CUDA fused TP2 PCIe P2P AllReduce + `hc_combine_norm` (`libqwen4_ar_hc.so`, `3.99 µs` at `M=3`, 100% exact),
  SM120 Split-K PDL Triton `hc_down_silu` (`4 <= M <= 64`) and `hc_up_gate_mix_triton` (`M >= 33`), SM120
  `shared_expert_gate` `(1, 2048)` PDL Triton `gemv_n1` (`0.93–1.28 µs`), `gdn_qkvz`/`qsa_qkv` cliff padding,
  `--mamba-ssm-cache-dtype bfloat16` (FP32 recurrence), and lossless `draft_lm_head_quantization: "nvfp4"` (target
  `lm_head` remains BF16). **+15–21% faster than V1 on the same GPU**, hitting **3,728 tok/s at C32 / 5,072 tok/s at
  C64 on 1× 325 W Max-Q** and **5,061 tok/s at C32 on 2× 325 W Max-Q**.

## V2 SM120 Fused Kernel results (325 W Max-Q GPU, RAM Engram, NVFP4 KV)

Measured on NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (325 W cap, `sm_120`, 96 GB GDDR7, `iommu=pt`),
`bench/step_matrix.py` (512 output tokens, mean across Prose / Coding / Counting). See
[`recipes/vllm-v2/README.md`](recipes/vllm-v2/README.md) for full kernel details, diffs, and launch scripts.

### TP1 (1× 325 W Max-Q) — V1 vs V2

| Concurrency | TP1 V1 Max-Q (RAM Engram) | **TP1 V2 Max-Q (RAM Engram)** | Speedup vs V1 |
|---|---:|---:|---:|
| **C1** | 295.9 tok/s (`7.47 ms`) | **345.4 tok/s (`6.52 ms`)** | **+16.7%** |
| **C8** | 1,336.4 tok/s (`13.41 ms`) | **1,533.3 tok/s (`11.67 ms`)** | **+14.7%** |
| **C16** | 1,982.6 tok/s (`18.02 ms`) | **2,381.1 tok/s (`15.09 ms`)** | **+20.1%** |
| **C32** | 3,081.7 tok/s (`23.53 ms`) | **3,728.1 tok/s (`19.30 ms`)** *(counting: 4,415.3)* | **+21.0% (−4.23 ms)** |
| **C64** | — | **5,072.0 tok/s (`28.19 ms`, `79.3/u`)** | **>5,000 agg on 1 GPU** |

### TP2 (2× 325 W Max-Q, `NODE` PCIe, `iommu=pt`) — V2

| Concurrency | **TP2 V2 Max-Q Aggregate** | Per-User | Step Time | tok/step |
|---|---:|---:|---:|---:|
| **C1** | **443.7 tok/s** *(counting: 529.2)* | 443.7 tok/s | **5.00 ms** | 2.22 |
| **C4** | **1,254.6 tok/s** | 313.6 tok/s | **7.12 ms** | 2.23 |
| **C16** | **3,355.9 tok/s** | 209.7 tok/s | **10.61 ms** | 2.22 |
| **C32** | **5,061.1 tok/s** *(prose 4,423 · coding 4,572 · counting 6,189)* | **158.2 tok/s** | **14.03 ms** | 2.21 |

## Headline summary (450 W GPU, NVFP4 KV)

| Metric | TP1 Baseline (`NVFP4 KV`, RAM Engram) | TP1 V1 (`NVFP4 KV`, RAM Engram) | TP1 V1 (`NVFP4 KV`, VRAM Engram) | TP1 V1 (`NVFP4 KV`, SSD Engram) | TP2 V1 (`NVFP4 KV`, RAM Engram) | TP2 V1 (`NVFP4 KV`, VRAM Engram) |
|---|---:|---:|---:|---:|---:|---:|
| **GPUs / VRAM used** | 1× (85.6 GiB / 87.4%) | 1× (**94.8 GiB / 96.8%**) | 1× (91.2 GiB / 93.2%) | 1× (94.8 GiB / 96.8%) | 2× (90.6 GiB/GPU / 92.6%) | 2× (91.7 GiB/GPU / 93.7%) |
| **Container host RAM** | ~57 GiB | 57.4 GiB | **25.0 GiB (-32.4 GiB)** | **25.0 GiB (-32.4 GiB)** | 83.9 GiB | **51.7 GiB (-32.2 GiB)** |
| **KV pool (1M concurrency)** | 5.71M tok (5.45×) | **6.79M tok (6.47×)** | 3.75M tok (3.58×) | **6.79M tok (6.47×)** | **15.98M–17.55M tok (15.2×–16.7×)** | 14.84M tok (14.15×) |
| **Step Matrix Mean C1** | 241.0 · 10.12 ms | **308.6 · 7.39 ms (+28%)** | 306.7 · 7.37 ms (+27%) | 293.8 · 7.67 ms (+22%) | **447.3 · 5.13 ms (+86%)** | 446.9 · 5.12 ms (+85%) |
| **Step Matrix Mean C8** | 1,031.1 · 19.04 ms | **1,368.3 · 13.28 ms (+33%)** | 1,370.6 · 13.25 ms (+33%) | 1,319.3 · 13.93 ms (+28%) | 2,042.9 · 8.82 ms (+98%) | **2,068.3 · 8.82 ms (+101%)** |
| **Step Matrix Mean C32** | 2,614.1 · 29.79 ms | 3,185.7 · 22.85 ms (+22%) | **3,189.7 · 22.83 ms (+22%)** | 2,905.1 · 25.17 ms (+11%) | 4,759.3 · 15.34 ms (+82%) | **4,793.5 · 15.21 ms (+83%)** |
| **Coding 1536t C1 (median)** | 230.2 tok/s | 302.3 tok/s (+31%) | **303.2 tok/s (+32%)** | 287.8 tok/s (+25%) | 421.7 tok/s (+83%) | **431.9 tok/s (+88%)** |
| **Coding 1536t C32 (median)** | 2,206.4 tok/s | **2,853.4 tok/s (+29%)** | 2,847.9 tok/s (+29%) | 2,628.9 tok/s (+19%) | 4,221.7 tok/s (+91%) | **4,254.9 tok/s (+93%)** |
| **Prefill 1 × 64K** | 25,889 tok/s | 24,410 tok/s (-5.7%) | 24,671 tok/s (-4.7%) | 24,083 tok/s (-7.0%) | **33,591 tok/s (+29.8%)** | 32,486 tok/s (+25.5%) |
| **Prefill C8 × 8K (agg)** | 27,195 tok/s | 25,718 tok/s (-5.4%) | 25,950 tok/s (-4.6%) | 25,000 tok/s (-8.1%) | **34,639 tok/s (+27.4%)** | 33,780 tok/s (+24.2%) |

## Decode speeds (Coding, `bench/coding.py`, 450 W, NVFP4 KV)

Each request has a ~255–265-token coding prompt and generates 1,536 tokens (temperature 0, thinking on, cold prefix
verified). Aggregate = total completion tokens / batch wall time, median across rounds (C1: 5 rounds, C4–C32: 3 rounds).

| Concurrency | TP1 Baseline (`NVFP4 KV`) | TP1 V1 RAM (`NVFP4 KV`) | TP1 V1 VRAM (`NVFP4 KV`) | TP1 V1 SSD (`NVFP4 KV`) | TP2 V1 RAM (`NVFP4 KV`) | TP2 V1 VRAM (`NVFP4 KV`) |
|---|---:|---:|---:|---:|---:|---:|
| **C1** | 230.2 (231/u · 37 ms) | **302.3** (304/u · 28 ms) | **303.2** (305/u · 31 ms) | 287.8 (290/u · 37 ms) | 421.7 (424/u · 24 ms) | **431.9** (434/u · 21 ms) |
| **C4** | 609.8 (156/u · 74 ms) | 792.2 (207/u · 49 ms) | **796.8** (204/u · 65 ms) | 763.4 (198/u · 88 ms) | 1,125.1 (292/u · 76 ms) | **1,151.2** (297/u · 58 ms) |
| **C8** | 936.2 (120/u · 103 ms) | **1,254.4** (162/u · 91 ms) | 1,253.9 (163/u · 76 ms) | 1,196.3 (156/u · 107 ms) | **1,870.7** (244/u · 103 ms) | 1,864.2 (243/u · 78 ms) |
| **C16** | 1,453.0 (94/u · 130 ms) | 1,866.1 (122/u · 166 ms) | **1,867.1** (121/u · 164 ms) | 1,787.6 (115/u · 179 ms) | 2,805.9 (186/u · 163 ms) | **2,846.1** (185/u · 167 ms) |
| **C32** | 2,206.4 (72/u · 283 ms) | **2,853.4** (93/u · 302 ms) | 2,847.9 (93/u · 300 ms) | 2,628.9 (86/u · 319 ms) | 4,221.7 (140/u · 212 ms) | **4,254.9** (140/u · 250 ms) |

## Decode matrix (Prose / Coding / Counting, `bench/step_matrix.py`, 450 W, NVFP4 KV)

1,024 output tokens, temperature 0, cold prefix verified, steady-window aggregate tok/s and `/metrics`-derived `ms/step`
and `tok/step`.

### Mean across Prose / Coding / Counting

| Concurrency | TP1 Baseline (`NVFP4 KV`) | TP1 V1 RAM (`NVFP4 KV`) | TP1 V1 VRAM (`NVFP4 KV`) | TP1 V1 SSD (`NVFP4 KV`) | TP2 V1 RAM (`NVFP4 KV`) | TP2 V1 VRAM (`NVFP4 KV`) |
|---|---|---|---|---|---|---|
| **C1** | 241.0 · 10.12 ms · 2.44 | **308.6 · 7.39 ms · 2.28** | 306.7 · 7.37 ms · 2.26 | 293.8 · 7.67 ms · 2.25 | **447.3 · 5.13 ms · 2.30** | 446.9 · 5.12 ms · 2.29 |
| **C2** | 412.8 · 11.86 ms · 2.45 | 521.2 · 8.79 ms · 2.29 | **523.9 · 8.79 ms · 2.30** | 499.0 · 9.20 ms · 2.30 | **767.5 · 6.02 ms · 2.31** | 750.0 · 6.03 ms · 2.26 |
| **C4** | 680.2 · 14.34 ms · 2.44 | 862.5 · 10.44 ms · 2.25 | **864.8 · 10.49 ms · 2.27** | 832.1 · 10.98 ms · 2.28 | 1,262.0 · 7.19 ms · 2.27 | **1,271.7 · 7.20 ms · 2.29** |
| **C8** | 1,031.1 · 19.04 ms · 2.45 | 1,368.3 · 13.28 ms · 2.26 | **1,370.6 · 13.25 ms · 2.26** | 1,319.3 · 13.93 ms · 2.29 | 2,042.9 · 8.82 ms · 2.25 | **2,068.3 · 8.82 ms · 2.27** |
| **C16** | 1,645.7 · 24.04 ms · 2.46 | 2,080.1 · 17.65 ms · 2.28 | **2,083.8 · 17.60 ms · 2.28** | 1,958.8 · 18.65 ms · 2.27 | 3,138.6 · 11.61 ms · 2.27 | **3,162.3 · 11.53 ms · 2.27** |
| **C32** | 2,614.1 · 29.79 ms · 2.43 | 3,185.7 · 22.85 ms · 2.27 | **3,189.7 · 22.83 ms · 2.27** | 2,905.1 · 25.17 ms · 2.27 | 4,759.3 · 15.34 ms · 2.28 | **4,793.5 · 15.21 ms · 2.27** |

### Per-workload breakdown (TP1 V1 RAM Engram vs TP2 V1 RAM Engram)

| Workload | C1 | C2 | C4 | C8 | C16 | C32 |
|---|---|---|---|---|---|---|
| **TP1 V1 RAM — Prose** | 260.9 · 7.3 ms · 1.91 | 430.7 · 8.8 ms · 1.89 | 730.6 · 10.4 ms · 1.90 | 1,159.4 · 13.3 ms · 1.92 | 1,748.0 · 17.5 ms · 1.91 | 2,670.2 · 22.8 ms · 1.90 |
| **TP1 V1 RAM — Coding** | 319.9 · 7.4 ms · 2.36 | 534.1 · 8.9 ms · 2.37 | 844.5 · 10.8 ms · 2.28 | 1,326.6 · 13.9 ms · 2.30 | 1,991.5 · 18.9 ms · 2.35 | 3,055.4 · 24.2 ms · 2.31 |
| **TP1 V1 RAM — Counting** | 344.9 · 7.5 ms · 2.57 | 598.8 · 8.7 ms · 2.61 | 1,012.5 · 10.1 ms · 2.57 | 1,618.9 · 12.7 ms · 2.56 | 2,500.9 · 16.6 ms · 2.60 | 3,831.5 · 21.6 ms · 2.59 |
| **TP2 V1 RAM — Prose** | 386.3 · 5.1 ms · 1.97 | 636.7 · 6.0 ms · 1.90 | 1,065.7 · 7.2 ms · 1.91 | 1,736.7 · 8.8 ms · 1.91 | 2,636.5 · 11.6 ms · 1.92 | 3,999.3 · 15.3 ms · 1.91 |
| **TP2 V1 RAM — Coding** | 460.4 · 5.1 ms · 2.36 | 805.4 · 6.1 ms · 2.44 | 1,241.0 · 7.3 ms · 2.28 | 1,991.1 · 9.2 ms · 2.28 | 3,073.9 · 12.0 ms · 2.31 | 4,664.0 · 16.0 ms · 2.34 |
| **TP2 V1 RAM — Counting** | 495.1 · 5.2 ms · 2.56 | 860.4 · 6.0 ms · 2.60 | 1,479.2 · 7.1 ms · 2.61 | 2,400.8 · 8.5 ms · 2.55 | 3,705.5 · 11.2 ms · 2.59 | 5,614.6 · 14.7 ms · 2.58 |

## Prefill speeds (`bench/prefill.py`, 450 W, NVFP4 KV)

| Workload | TP1 Baseline (`NVFP4 KV`) | TP1 V1 RAM (`NVFP4 KV`) | TP1 V1 VRAM (`NVFP4 KV`) | TP1 V1 SSD (`NVFP4 KV`) | TP2 V1 RAM (`NVFP4 KV`) | TP2 V1 VRAM (`NVFP4 KV`) |
|---|---:|---:|---:|---:|---:|---:|
| 1 × 4K tokens | 27,313 | 25,711 | 25,833 | 25,078 | 33,398 | **33,977** |
| 1 × 16K tokens | 26,735 | 24,956 | 25,277 | 24,717 | **34,072** | 33,107 |
| 1 × 64K tokens | 25,889 | 24,410 | 24,671 | 24,083 | **33,591** | 32,486 |
| 1 × 128K tokens | 25,117 | 23,835 | 24,045 | 23,423 | **32,354** | 31,549 |
| C1 × 8K (agg) | 27,578 | 25,981 | 26,170 | 25,307 | **35,685** | 34,251 |
| C4 × 8K (agg) | 27,295 | 25,786 | 26,030 | 25,104 | **34,828** | 33,935 |
| C8 × 8K (agg) | 27,195 | 25,718 | 25,950 | 25,000 | **34,639** | 33,780 |
| C16 × 8K (agg) | 27,101 | 25,699 | 25,888 | 24,768 | **34,395** | 33,580 |
| C32 × 8K (agg) | 26,924 | 25,618 | 25,780 | 24,482 | **34,084** | 33,432 |

Full patch diffs, engineering notes, VRAM vs RAM vs SSD Engram analysis, correctness gates, and "tried and dropped"
ablations are in [`recipes/vllm-v1/README.md`](recipes/vllm-v1/README.md) and
[`recipes/vllm-v2/README.md`](recipes/vllm-v2/README.md).
