# vLLM V1 — SM120 Tuned Recipe (TP1 RAM Engram, TP1 SSD Engram, and TP2)

SM120-optimized serving recipe for `Qwen/Qwen4-35B-A3B-FP8` on NVIDIA RTX PRO 6000 Blackwell Workstation (`sm_120`,
96 GB GDDR7, 450 W cap) built on the official `vllm/vllm-openai:qwen4` image (`v0.1.dev26393+gf247de72b`, PyTorch
`2.14.0+cu132`, CUDA `13.2`).

## What changed vs Baseline

All changes preserve full checkpoint weight precision (**no extra weight or `lm_head` quantization**) and keep native
QAT-trained `NVFP4` KV cache + `FP8` QSA indexer cache.

### 1. SM120 Kernel Patches ([`patch/`](patch/) and [`patch/diffs/`](patch/diffs/))

Mounted read-only over stock files in `vllm/vllm-openai:qwen4`:

1. **`low_latency_gemm.py` ([`low_latency_gemm.diff`](patch/diffs/low_latency_gemm.diff))** — Stock vLLM had
   `QWEN4_EXP_GEMM_PLANS_BY_CAPABILITY` for SM90, SM100, SM103, and SM121, leaving SM120 `(12, 0)` on cuBLAS fallbacks
   (including SM80 `cutlass_80_wmma` `grid=[4,1,1]` / `[8,2,1]` stalls on small-N projections and severe cuBLAS tile
   cliffs on `lm_head`).
   - Added microbenchmarked SM120 `SkinnyGemmConfig` tables (`QWEN4_EXP_SM120_GEMM_PLANS`) for both **TP1** shapes
     (`(64, 2048)`, `(256, 2048)`, `(1024, 2048)`, `(2048, 4096)`, `(9856, 2048)`, `(12288, 2048)`, `(248320, 2048)`)
     and **TP2** shapes (`(32, 2048)`, `(512, 2048)`, `(2048, 2048)`, `(5248, 2048)`, `(6144, 2048)`,
     `(124160, 2048)`).
   - Added SM120 `lm_head` `(248320, 2048)` cuBLAS cliff padding: pads `M in 17..31 -> 32` (`2,091 us -> 645 us`, saving
     **1.45 ms/step** at C8) and `M in 64..127 -> 128` (`955 us -> 671 us`, saving **0.28 ms/step** at C32). (TP2
     `lm_head` `(124160, 2048)` has no cliff at `M=20..128`, and uses skinny GEMM at `M=1..16` for `~45–58 us` savings
     per call.)
2. **`hyperconnection.py` ([`hyperconnection.diff`](patch/diffs/hyperconnection.diff))** — Enabled
   `hc_up_gate_mix_small_m` (`M <= 64`, with warmup extended to 64) and `hc_up_gate_mix_triton` (`M >= 512`, bit-exact)
   on SM120 via `is_device_capability_family(120)`.
3. **`deep_gemm_moe.py` ([`deep_gemm_moe.diff`](patch/diffs/deep_gemm_moe.diff))** — Added bit-exact active-row
   `_silu_mul_quant_rows_kernel` in `DeepGemmExperts._act_mul_quant` (`q_exact=True, s_exact=True`), eliminating wasted
   padded-row work at C8/C32 for users running `--moe-backend deep_gemm`.

### 2. Serving Configuration Changes

- **`--moe-backend humming`** (`HummingIndexedExperts`, W8A16): Eliminates per-step dynamic FP8 activation quantization
  overhead while running activations at higher BF16 precision. Delivers the fastest decode across C1–C32 while staying
  within ~5.5% of DeepGEMM prefill (whereas Marlin lost ~9.6% prefill).
- **MTP `num_speculative_tokens: 2`** (down from 3): On baseline K=3 (213,448 drafts), per-position acceptance was
  `pos 0 = 77.0%`, `pos 1 = 40.5%`, `pos 2 = 13.7%`. Dropping the 3rd draft token removes one BF16 `lm_head`, one MTP
  layer pass, and 25% of target verify tokens every step for only ~5.5% fewer accepted tokens — winning across **every**
  concurrency C1–C32 on both TP1 and TP2.
- **FlashInfer autotune enabled** (removed `--disable-flashinfer-autotune`) with persistent JIT cache mounted under
  `$HOME/.cache/vllm-qwen4-jit`.
- **Expanded TP1 KV pool (`--kv-cache-memory-bytes 48318382080`, 45.0 GiB)**: Raises TP1 VRAM utilization from 87.4%
  (`38.33 GiB`, 5.71M tokens, `5.45×` 1M context) to **96.8%** (`94,764 / 97,887 MiB`, **6,786,105 tokens**, **`6.47×`
  at 1M context**), verified under `1×200K` and `4×200K` (~1.14M concurrent tokens) stress with zero OOMs.
- **TP2 (`serve-tp2.sh`)**: Enables `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1` for autotuned FlashInfer PCIe IPC
  all-reduce across 2× RTX PRO 6000 (`iommu=pt`), `--gpu-memory-utilization 0.95` (`65.3 GiB/GPU` KV -> **15,980,052
  tokens**, **`15.24×` at 1M context**, `91,748 / 97,887 MiB = 93.7%` peak under `4×200K` stress).

## Hardware & Roofline Context

- **GPU:** 1× or 2× NVIDIA RTX PRO 6000 Blackwell Workstation (`sm_120`, 97,887 MiB GDDR7, ~1.5 TB/s effective bandwidth
  at enforced 450 W power cap; driver `595.99.02`).
- **Host:** AMD Ryzen Threadripper PRO 9965WX (24C/48T), 215 GiB RAM, Crucial P510 2 TB PCIe Gen5 NVMe
  (`CT2000P510SSD8`), Linux `7.0.0-44-generic` (`iommu=pt`).
- **Checkpoint breakdown (`60.16 GB`):** `32.22 GB` routed FP8 experts + `3.57 GB` target dense BF16 + `1.02 GB` BF16
  `lm_head` + `0.91 GB` MTP (GPU weights `37.74 GiB` on TP1) + `20.52 GB` FP8 PLE/Engram n-gram tables (off-GPU).
- **TP1 bandwidth ceiling:** V1 TP1 reads ~9.83 GB/step at C1 (`6.55 ms` hardware floor at 1.5 TB/s vs **7.39 ms**
  measured — within ~11% of the GDDR7 wall). Reaching ~450 tok/s C1 on 450 W without extra quantization requires TP2
  (2× aggregate bandwidth = ~3.0 TB/s -> **447.3 tok/s** mean C1, **460.4** coding, **495.1** counting).

## Engram Storage: RAM (`cpu_offload`) vs SSD (`disk_offload`) on TP1

In Qwen4-35B-A3B-FP8, the 20.52 GB PLE/Engram tables are **never** stored in GPU VRAM in either mode (GPU weights are
`37.74 GiB` in RAM mode vs `37.75 GiB` in SSD mode). The choice is purely a **host RAM vs latency/throughput**
trade-off:

- **RAM Engram (`serve.sh`, default `cpu_offload=True`):** Pins the full 20.52 GB table in host RAM
  (`Qwen4ExpPLEPinnedHostEmbedding`) for zero-syscall UVA gathers over PCIe. Container RSS: **57.39 GiB**.
- **SSD Engram (`serve-ssd-engram.sh`, `--engram-config '{"disk_offload":true}'`):** Allocates 0 bytes for the table
  (`Qwen4ExpPLEDiskOffloadEmbedding`), keeping read-only file descriptors open to the checkpoint `.safetensors` shards
  and reading each batch's distinct n-gram rows via `posix_fadvise(POSIX_FADV_WILLNEED)` + `os.preadv()`. Container
  RSS: **25.49 GiB (-31.90 GiB / -55.6% host RAM)**.

| Metric (TP1 V1, 450 W, NVFP4 KV) | RAM Engram (`cpu_offload`) | SSD Engram (`disk_offload`, Gen5 NVMe) | Delta |
|---|---:|---:|---:|
| Container host RAM (`docker stats`) | 57.39 GiB | **25.49 GiB** | **-31.90 GiB (-55.6%)** |
| Mean C1 (`step_matrix.py`) | **308.6 tok/s** (7.39 ms) | 293.8 tok/s (7.67 ms) | -4.8% (+0.28 ms/step) |
| Mean C2 | **521.2 tok/s** (8.79 ms) | 499.0 tok/s (9.20 ms) | -4.3% (+0.41 ms/step) |
| Mean C4 | **862.5 tok/s** (10.44 ms) | 832.1 tok/s (10.98 ms) | -3.5% (+0.54 ms/step) |
| Mean C8 | **1,368.3 tok/s** (13.28 ms) | 1,319.3 tok/s (13.93 ms) | -3.6% (+0.65 ms/step) |
| Mean C16 | **2,080.1 tok/s** (17.65 ms) | 1,958.8 tok/s (18.65 ms) | -5.8% (+1.00 ms/step) |
| Mean C32 | **3,185.7 tok/s** (22.85 ms) | 2,905.1 tok/s (25.17 ms) | -8.8% (+2.32 ms/step) |
| Prefill 1 × 1K / 4K / 64K / 128K | 22.7K / 25.7K / 24.4K / 23.8K | 16.8K / 23.5K / 22.7K / 22.1K | -25.7% / -8.7% / -6.9% / -7.2% |

*OS page-cache note:* Because `disk_offload` uses buffered `os.preadv()` rather than `O_DIRECT`, the Linux page cache
caches hot PLE rows when host RAM is free (host `buff/cache` rose from `119 GiB -> 137 GiB` on this 215 GiB box) and
evicts cold pages cleanly under memory pressure. On a strictly 32–64 GB RAM host, cold NVMe misses will add slightly
more latency than measured here, while still preventing OOM.

## Complete Step-Matrix Results (Prose / Coding / Counting, 1,024 tok, 450 W, NVFP4 KV)

### TP1 V1 — SSD Engram (`disk_offload=true`)

| Workload | C1 | C2 | C4 | C8 | C16 | C32 |
|---|---|---|---|---|---|---|
| **Prose** | 253.5 · 7.5 ms · 1.91 | 422.6 · 9.1 ms · 1.92 | 713.8 · 10.8 ms · 1.93 | 1,093.8 · 13.9 ms · 1.90 | 1,654.6 · 18.6 ms · 1.92 | 2,389.7 · 25.5 ms · 1.91 |
| **Coding** | 287.7 · 7.8 ms · 2.24 | 508.0 · 9.3 ms · 2.37 | 816.1 · 11.4 ms · 2.33 | 1,296.5 · 14.7 ms · 2.38 | 1,843.7 · 19.9 ms · 2.30 | 2,789.3 · 26.6 ms · 2.32 |
| **Counting** | 340.2 · 7.7 ms · 2.61 | 566.4 · 9.2 ms · 2.60 | 966.3 · 10.7 ms · 2.59 | 1,567.7 · 13.2 ms · 2.58 | 2,378.0 · 17.4 ms · 2.59 | 3,536.2 · 23.4 ms · 2.58 |
| **Mean** | **293.8 · 7.67 ms · 2.25** | **499.0 · 9.20 ms · 2.30** | **832.1 · 10.98 ms · 2.28** | **1,319.3 · 13.93 ms · 2.29** | **1,958.8 · 18.65 ms · 2.27** | **2,905.1 · 25.17 ms · 2.27** |

*(TP1 V1 RAM Engram and TP2 V1 RAM Engram per-workload tables are in the top-level [`README.md`](../../README.md); raw
JSONs for all three variants live in [`results/`](results/).)*

## Correctness & Stability Verification

All three variants (TP1 RAM Engram, TP1 SSD Engram, TP2 RAM Engram) passed:
- **Multi-turn prefix caching (`prefix_hit.py`):** 26,803-token prompt hits `26,112` cached tokens on turns 1–3, cutting
  TTFT from `1.04s -> 0.05s` (TP1 RAM), `1.11s -> 0.08s` (TP1 SSD), and `0.79s -> 0.06s` (TP2 RAM).
- **Long-context needle retrieval (`layout_regression.py`):** 5/5 needles retrieved accurately up to 186,603 tokens
  (`17919`, `25838`, `33757`, `41676`, `49595`). On `50w@0.5`, W8A16 Humming outputs `17919` without markdown bold
  `**` vs W8A8 DeepGEMM baseline's `**17919**` due to unquantized BF16 activations (exact numeric needle preserved).
- **Long-context KV stress (`stress_long_context.py "1x200000,4x200000"`):**
  - TP1 V1 (45.0 GiB KV): `1×286K` passed in `12.7s`, `4×286K` (~1.14M concurrent tokens) 4/4 passed, peak VRAM
    `94,762 / 97,887 MiB (96.8%)`.
  - TP2 V1 (`--gpu-memory-utilization 0.95`, 15.98M tokens): `1×286K` passed in `10.4s`, `4×286K` 4/4 passed, peak
    VRAM `91,748 / 97,887 MiB (93.7%)` per GPU.
- **Competing-traffic isolation:** All benchmark passes verified `0.0` competing requests via `/metrics` deltas; A/A
  step-time spread on TP1 V1 was `<0.5%` across C1–C32.

## Tried and Dropped

| Idea | Measured Result | Why Dropped |
|---|---|---|
| `--moe-backend marlin` (W8A16) | TP1 K=3: `8.58 ms` C1, `15.08 ms` C8, `26.22 ms` C32 — but 64K prefill dropped `-9.6%` (`23.4K` vs `25.9K`) | `--moe-backend humming` matches/beats Marlin on decode while preserving `~24.4K–25.7K` prefill |
| `enable_adaptive_verification=true` | Engine init error: `PleShortConvAttentionBackend` does not support trimming verification requests | Unsupported by Qwen4 PLE backend |
| MTP `K=3` on TP2 (vs `K=2`) | TP2 K=3: `420.3` C1 (`5.80 ms`), `1,955.9` C8 (`10.07 ms`), `4,364.0` C32 (`18.01 ms`), 15.62M KV | TP2 K=2 wins at every concurrency: `447.3` C1 (+6.4%), `2,042.9` C8 (+4.4%), `4,759.3` C32 (+9.1%), 15.98M KV |
| `shared_down` `(2048, 512)` in `low_latency_gemm.py` | Microbenchmark: cuBLAS `4.9 us` vs skinny GEMM `6.1 us` at all M | cuBLAS is faster; excluded from SM120 plan |
| `draft_lm_head_quantization` (`fp8`/`nvfp4`) | Not used | Excluded by strict no-extra-quantization rule |

## Quick Start

```bash
# TP1 RAM Engram (1x RTX PRO 6000, 45 GiB KV / 6.79M tokens)
./recipes/vllm-v1/serve.sh

# TP1 SSD Engram (saves ~32 GiB host RAM on 32–64 GB hosts)
./recipes/vllm-v1/serve-ssd-engram.sh

# TP2 RAM Engram (2x RTX PRO 6000, 15.98M KV tokens, ~447 tok/s C1 / 4,759 tok/s C32)
./recipes/vllm-v1/serve-tp2.sh
```
