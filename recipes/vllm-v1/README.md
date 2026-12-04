# vLLM V1 — SM120 Tuned Recipe (TP1 RAM/VRAM/SSD Engram + TP2)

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
  all-reduce across 2× RTX PRO 6000 (`iommu=pt`), `--gpu-memory-utilization 0.95` (**15.98M–17.55M tokens**,
  `15.2×–16.7×` at 1M context).

## Hardware & Roofline Context

- **GPU:** 1× or 2× NVIDIA RTX PRO 6000 Blackwell Workstation (`sm_120`, 97,887 MiB GDDR7, ~1.5 TB/s effective bandwidth
  at enforced 450 W power cap; driver `595.99.02`).
- **Host:** AMD Ryzen Threadripper PRO 9965WX (24C/48T), 215 GiB RAM, Crucial P510 2 TB PCIe Gen5 NVMe
  (`CT2000P510SSD8`), Linux `7.0.0-44-generic` (`iommu=pt`).
- **Checkpoint breakdown (`60.16 GB`):** `32.22 GB` routed FP8 experts + `3.57 GB` target dense BF16 + `1.02 GB` BF16
  `lm_head` + `0.91 GB` MTP (GPU weights `37.74 GiB` on TP1) + `20.52 GB` (`19.1 GiB`) FP8 PLE/Engram n-gram tables.
- **TP1 bandwidth ceiling:** V1 TP1 reads ~9.83 GB/step at C1 (`6.55 ms` hardware floor at 1.5 TB/s vs **7.39 ms**
  measured — within ~11% of the GDDR7 wall). Reaching ~450 tok/s C1 on 450 W without extra quantization requires TP2
  (2× aggregate bandwidth = ~3.0 TB/s -> **447.3 tok/s** mean C1, **460–472** coding, **495** counting).

## Engram Storage Comparison: VRAM vs RAM vs SSD

In Qwen4-35B-A3B-FP8, the 20.52 GB (`19.1 GiB`) PLE/Engram tables can live in **GPU VRAM**, **pinned host RAM**
(default), or **NVMe SSD**:

1. **VRAM Engram (`--engram-config '{"cpu_offload":false}'`):**
   - Loads the 19.1 GiB table into GPU VRAM (`56.81 GiB` GPU weights on TP1, `28.93 GiB/GPU` on TP2).
   - **On TP1:** Cuts KV pool by **44.7%** (`6.79M → 3.75M` tokens) while giving **virtually identical decode**
     (`7.37 ms` vs `7.39 ms` C1, `22.83 ms` vs `22.85 ms` C32; Coding `303.2` vs `302.3` C1) and only ~`+1%` prefill,
     because pinned RAM Engram already overlaps its PCIe Gen5 UVA prefetch asynchronously behind layer 0 compute.
   - **On TP2:** Shards to `~9.6 GiB/GPU`, still leaving **14.84M KV tokens (`14.15×` 1M)**, saves **32.2 GiB** host
     RAM (`83.9 → 51.7 GiB`), and edges out decode by `~0.8–2.4%` (`431.9` C1 / `4,254.9` C32 coding; `4,793.5` mean
     C32) with `-1.4%` to `-3.3%` on long prefill.
2. **RAM Engram (default `cpu_offload=True`, `serve.sh` & `serve-tp2.sh`):**
   - Pins the 20.52 GB table in host RAM (`Qwen4ExpPLEPinnedHostEmbedding`) for zero-syscall async UVA gathers over PCIe.
   - **Best overall on TP1:** Matches VRAM Engram decode within `0.02 ms/step` while giving the full **6.79M KV tokens**
     (`+3.03M` more than VRAM Engram). Container RSS: `57.4 GiB` (TP1) / `83.9 GiB` (TP2).
3. **SSD Engram (`--engram-config '{"disk_offload":true}'`, `serve-ssd-engram.sh`):**
   - Allocates 0 bytes for the table (`Qwen4ExpPLEDiskOffloadEmbedding`), reading each batch's distinct n-gram rows from
     the `.safetensors` shards via `posix_fadvise(POSIX_FADV_WILLNEED)` + `os.preadv()`.
   - Keeps the **exact same 6.79M KV pool (`3,320` blocks, `6.47×` 1M)** while cutting container host RAM by
     **32.4 GiB (`57.4 → 25.0 GiB`, -56.4%)** for only a `3.5%–8.8%` decode trade-off (`287.8` C1 / `2,628.9` C32
     coding; `24.1K` at 64K prefill) — ideal for 32–64 GB hosts.

| Metric (TP1 V1, 450 W, NVFP4 KV) | VRAM Engram (`cpu_offload=false`) | RAM Engram (`cpu_offload=true`) | SSD Engram (`disk_offload=true`, Gen5 NVMe) |
|---|---:|---:|---:|
| Model weights in VRAM | 56.81 GiB | **37.74 GiB** | **37.75 GiB** |
| KV pool (1M concurrency) | 3.75M tok (3.58×) | **6.79M tok (6.47×)** | **6.79M tok (6.47×)** |
| Container host RAM (`docker stats`) | **24.99 GiB** | 57.39 GiB | **25.01 GiB** |
| Step Matrix Mean C1 / C8 / C32 | 306.7 / **1,370.6** / **3,189.7** | **308.6** / 1,368.3 / 3,185.7 | 293.8 / 1,319.3 / 2,905.1 |
| Coding 1536t C1 / C8 / C32 | **303.2** / 1,253.9 / 2,847.9 | 302.3 / **1,254.4** / **2,853.4** | 287.8 / 1,196.3 / 2,628.9 |
| Prefill 64K / C8×8K / C32×8K | **24.7K** / **26.0K** / **25.8K** | 24.4K / 25.7K / 25.6K | 24.1K / 25.0K / 24.5K |

*OS page-cache note for SSD Engram:* Because `disk_offload` uses buffered `os.preadv()` rather than `O_DIRECT`, the
Linux page cache caches hot PLE rows when host RAM is free and evicts cold pages cleanly under memory pressure. On a
strictly 32–64 GB RAM host, cold NVMe misses will add slightly more latency than measured on this 215 GiB host while
still preventing OOM.

## Additional Per-Workload Step-Matrix Tables (1,024 tok, 450 W, NVFP4 KV)

### TP1 V1 — VRAM Engram (`cpu_offload=false`)

| Workload | C1 | C2 | C4 | C8 | C16 | C32 |
|---|---|---|---|---|---|---|
| **Prose** | 264.4 · 7.3 ms · 1.93 | 447.5 · 8.8 ms · 1.96 | 725.7 · 10.4 ms · 1.89 | 1,149.0 · 13.2 ms · 1.90 | 1,733.2 · 17.6 ms · 1.91 | 2,672.1 · 22.8 ms · 1.90 |
| **Coding** | 319.0 · 7.4 ms · 2.35 | 533.9 · 8.9 ms · 2.37 | 861.6 · 10.7 ms · 2.31 | 1,332.7 · 13.9 ms · 2.31 | 1,996.2 · 18.7 ms · 2.33 | 3,075.6 · 24.1 ms · 2.32 |
| **Counting** | 336.7 · 7.4 ms · 2.50 | 590.2 · 8.7 ms · 2.57 | 1,007.0 · 10.3 ms · 2.60 | 1,630.0 · 12.7 ms · 2.59 | 2,522.0 · 16.5 ms · 2.60 | 3,821.3 · 21.6 ms · 2.58 |
| **Mean** | **306.7 · 7.37 ms · 2.26** | **523.9 · 8.79 ms · 2.30** | **864.8 · 10.49 ms · 2.27** | **1,370.6 · 13.25 ms · 2.26** | **2,083.8 · 17.60 ms · 2.28** | **3,189.7 · 22.83 ms · 2.27** |

### TP1 V1 — SSD Engram (`disk_offload=true`)

| Workload | C1 | C2 | C4 | C8 | C16 | C32 |
|---|---|---|---|---|---|---|
| **Prose** | 253.5 · 7.5 ms · 1.91 | 422.6 · 9.1 ms · 1.92 | 713.8 · 10.8 ms · 1.93 | 1,093.8 · 13.9 ms · 1.90 | 1,654.6 · 18.6 ms · 1.92 | 2,389.7 · 25.5 ms · 1.91 |
| **Coding** | 287.7 · 7.8 ms · 2.24 | 508.0 · 9.3 ms · 2.37 | 816.1 · 11.4 ms · 2.33 | 1,296.5 · 14.7 ms · 2.38 | 1,843.7 · 19.9 ms · 2.30 | 2,789.3 · 26.6 ms · 2.32 |
| **Counting** | 340.2 · 7.7 ms · 2.61 | 566.4 · 9.2 ms · 2.60 | 966.3 · 10.7 ms · 2.59 | 1,567.7 · 13.2 ms · 2.58 | 2,378.0 · 17.4 ms · 2.59 | 3,536.2 · 23.4 ms · 2.58 |
| **Mean** | **293.8 · 7.67 ms · 2.25** | **499.0 · 9.20 ms · 2.30** | **832.1 · 10.98 ms · 2.28** | **1,319.3 · 13.93 ms · 2.29** | **1,958.8 · 18.65 ms · 2.27** | **2,905.1 · 25.17 ms · 2.27** |

### TP2 V1 — VRAM Engram (`cpu_offload=false`)

| Workload | C1 | C2 | C4 | C8 | C16 | C32 |
|---|---|---|---|---|---|---|
| **Prose** | 385.4 · 5.1 ms · 1.96 | 642.1 · 6.0 ms · 1.92 | 1,077.1 · 7.2 ms · 1.93 | 1,717.9 · 8.8 ms · 1.90 | 2,641.5 · 11.5 ms · 1.91 | 4,018.7 · 15.2 ms · 1.91 |
| **Coding** | 471.9 · 5.1 ms · 2.42 | 758.9 · 6.1 ms · 2.31 | 1,269.5 · 7.4 ms · 2.33 | 2,046.6 · 9.1 ms · 2.34 | 3,082.7 · 12.0 ms · 2.32 | 4,695.8 · 15.9 ms · 2.33 |
| **Counting** | 483.4 · 5.2 ms · 2.49 | 848.9 · 6.0 ms · 2.56 | 1,468.3 · 7.1 ms · 2.60 | 2,440.4 · 8.5 ms · 2.58 | 3,762.7 · 11.0 ms · 2.59 | 5,665.9 · 14.6 ms · 2.58 |
| **Mean** | **446.9 · 5.12 ms · 2.29** | **750.0 · 6.03 ms · 2.26** | **1,271.7 · 7.20 ms · 2.29** | **2,068.3 · 8.82 ms · 2.27** | **3,162.3 · 11.53 ms · 2.27** | **4,793.5 · 15.21 ms · 2.27** |

## Correctness & Stability Verification

All variants (TP1 RAM/VRAM/SSD Engram, TP2 RAM/VRAM Engram) passed:
- **Multi-turn prefix caching (`prefix_hit.py`):** 26,803-token prompt hits `26,112` cached tokens on turns 1–3, cutting
  TTFT from `1.04s -> 0.05s` (TP1 RAM), `1.05s -> 0.05s` (TP1 VRAM), `1.03s -> 0.06s` (TP1 SSD), and `0.79s -> 0.06s`
  (TP2 RAM).
- **Long-context needle retrieval (`layout_regression.py`):** 5/5 needles retrieved accurately up to 186,603 tokens
  (`17919`, `25838`, `33757`, `41676`, `49595`). On `50w@0.5`, W8A16 Humming outputs `17919` without markdown bold
  `**` vs W8A8 DeepGEMM baseline's `**17919**` due to unquantized BF16 activations (exact numeric needle preserved).
- **Long-context KV stress (`stress_long_context.py "1x200000,4x200000"`):**
  - TP1 RAM (45.0 GiB KV): `1×286K` passed in `12.7s`, `4×286K` (~1.14M concurrent tokens) 4/4 passed (`94,762 MiB`).
  - TP1 VRAM (`0.95` util, 3.75M KV): `1×286K` passed in `13.3s`, `4×286K` 4/4 passed (`91,246 MiB`).
  - TP2 RAM (`0.95` util, 15.98M–17.55M KV): `1×286K` passed in `10.4s`, `4×286K` 4/4 passed (`91,748 MiB/GPU`).
- **Competing-traffic isolation:** All benchmark passes verified `0.0` competing requests via `/metrics` deltas; A/A
  step-time spread on TP1 V1 was `<0.5%` across C1–C32.

## Tried and Dropped

| Idea | Measured Result | Why Dropped |
|---|---|---|
| `--moe-backend marlin` (W8A16) | TP1 K=3: `8.58 ms` C1, `15.08 ms` C8, `26.22 ms` C32 — but 64K prefill dropped `-9.6%` (`23.4K` vs `25.9K`) | `--moe-backend humming` matches/beats Marlin on decode while preserving `~24.4K–25.7K` prefill |
| `enable_adaptive_verification=true` | Engine init error: `PleShortConvAttentionBackend` does not support trimming verification requests | Unsupported by Qwen4 PLE backend |
| MTP `K=3` on TP2 (vs `K=2`) | TP2 K=3: `420.3` C1 (`5.80 ms`), `1,955.9` C8 (`10.07 ms`), `4,364.0` C32 (`18.01 ms`), 15.62M KV | TP2 K=2 wins at every concurrency: `447.3` C1 (+6.4%), `2,042.9` C8 (+4.4%), `4,759.3` C32 (+9.1%), 15.98M KV |
| VRAM Engram (`cpu_offload=false`) as TP1 default | Matches RAM Engram decode (`7.37` vs `7.39 ms` C1) but shrinks KV pool `6.79M → 3.75M` (-44.7%) | Pinned RAM Engram already overlaps PCIe UVA prefetch; keep RAM Engram default on TP1 (or VRAM Engram on TP2 if saving 32 GiB host RAM matters more than 2.7M KV tokens) |
| `shared_down` `(2048, 512)` in `low_latency_gemm.py` | Microbenchmark: cuBLAS `4.9 us` vs skinny GEMM `6.1 us` at all M | cuBLAS is faster; excluded from SM120 plan |
| `draft_lm_head_quantization` (`fp8`/`nvfp4`) | Not used | Excluded by strict no-extra-quantization rule |

## Quick Start

```bash
# TP1 RAM Engram (1x RTX PRO 6000, 45 GiB KV / 6.79M tokens) — best 1-GPU default
./recipes/vllm-v1/serve.sh

# TP1 SSD Engram (saves 32.4 GiB host RAM on 32–64 GB hosts, keeps 6.79M KV tokens)
./recipes/vllm-v1/serve-ssd-engram.sh

# TP2 RAM Engram (2x RTX PRO 6000, 15.98M–17.55M KV tokens, ~447 tok/s C1 / 4,759 tok/s C32)
./recipes/vllm-v1/serve-tp2.sh
```
