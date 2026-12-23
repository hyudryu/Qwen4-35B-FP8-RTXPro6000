# vLLM V2 — SM120 Fused Kernel Recipe (TP1 + TP2)

Builds directly on [`recipes/vllm-v1/`](../vllm-v1/) for `Qwen/Qwen4-35B-A3B-FP8` on NVIDIA RTX PRO 6000 Blackwell (`sm_120`, 96 GB GDDR7) using `vllm/vllm-openai:qwen4` (`v0.1.dev26393+gf247de72b`).

## What Changed vs V1

1. **Fused TP2 PCIe P2P AllReduce + `hc_combine_norm` ([`qwen4_ar_hc_combine_norm.cu`](patch/qwen4_ar_hc_combine_norm.cu), [`ar_hc_combine_norm.py`](patch/ar_hc_combine_norm.py), [`model.diff`](patch/diffs/model.diff)):**
   - Fuses cross-GPU PCIe P2P push AllReduce directly with 4-stream HyperConnection residual combine and grouped Gemma RMSNorm across all 80 TP2 target backbone boundaries (`M <= 128`, `VLLM_QWEN4_AR_HC=1`).
   - Uses double-buffered CUDA IPC slots (`slot = epoch & 1`, CUDA-graph-safe) and overlaps local GDDR7 `res`/`w_norm`/`inj` loads behind PCIe flight time.
   - Verified **100.00% exact** on `hs` (`max diff = 0.0`); **3.99 µs** at `M=3` for BOTH AllReduce and `hc_combine_norm`.
2. **SM120 Fused Split-K PDL Triton `hc_down_silu` ([`hyperconnection.diff`](patch/diffs/hyperconnection.diff)):**
   - V1's SM100-tuned CuTe-DSL MMA `hc_down_silu` had a severe SM120 regression for `M = 4..48` (`M=24: 10.66 µs`, `M=48: 14.91 µs`).
   - V2 routes `4 <= M <= 64` to a tuned SM120 Split-K PDL Triton kernel (`3.65–5.83 µs`, saving **0.56 ms/step** at C8 and **0.78 ms/step** at C16), keeping CuTe-DSL FMA for `M <= 3` and cuBLAS+SiLU for `M > 64`.
3. **SM120 Tuned PDL `hc_up_gate_mix_triton` ([`hyperconnection.diff`](patch/diffs/hyperconnection.diff)):**
   - Lowered SM120 Triton crossover from `M >= 512` to `M >= 33` with SM120-tuned PDL tiles (`bm=32, bn=128, bk=32` for `33 <= M <= 64`: `4.51 → 3.34 µs`; `bm=64, bn=128, bk=64, nw=8` for `M > 64`: `7.33 → 4.50 µs` at `M=96`).
4. **SM120 `shared_expert_gate` `(1, 2048)` PDL Triton `gemv_n1` + `gdn_qkvz` Cliff Padding ([`low_latency_gemm.diff`](patch/diffs/low_latency_gemm.diff)):**
   - Replaces `16.5 µs` cuBLAS `gemvx` (`0.66 ms/step` SM contention across 40 layers) with a 1-block PDL Triton GEMV (`0.93–1.28 µs`, `0.000000` exact).
   - Pads SM120 cuBLAS tile cliffs on `gdn_qkvz` (`(12288, 2048)` `65..127 → 128`) and TP2 `gdn_qkvz`/`qsa_qkv` (`(6144, 2048)` & `(5248, 2048)` `17..31 → 32`).
5. **16-bit GDN SSM State + Lossless NVFP4 Draft `lm_head`:**
   - `--mamba-ssm-cache-dtype bfloat16`: halves GDN MTP state traffic while keeping the in-kernel recurrence in FP32, cutting `gdn_decode_post_conv_mtp_kernel` from `4.66 → 2.06 ms/step` (**−2.60 ms/step** at C32).
   - `draft_lm_head_quantization: "nvfp4"` in `--speculative-config`: cuts the 2× MTP draft `lm_head` calls from `1.34 → 0.38 ms/step` (**−0.96 ms/step**) while keeping the target `lm_head` in full BF16 (lossless under rejection sampling).

## Measured Benchmarks (NVIDIA RTX PRO 6000 Blackwell Max-Q, 325 W, RAM Engram, NVFP4 KV)

### TP1 (1× 325 W Max-Q) — Mean across Prose / Coding / Counting (`step_matrix.py`, 512 out tokens)

| Concurrency | V1 TP1 Max-Q | **V2 TP1 Max-Q** | Speedup |
|---|---:|---:|---:|
| **C1** | 295.9 tok/s (`7.47 ms`) | **345.4 tok/s (`6.52 ms`)** | **+16.7%** |
| **C8** | 1,336.4 tok/s (`13.41 ms`) | **1,533.3 tok/s (`11.67 ms`)** | **+14.7%** |
| **C16** | 1,982.6 tok/s (`18.02 ms`) | **2,381.1 tok/s (`15.09 ms`)** | **+20.1%** |
| **C32** | 3,081.7 tok/s (`23.53 ms`) | **3,728.1 tok/s (`19.30 ms`)** *(counting: 4,415.3)* | **+21.0% (−4.23 ms)** |
| **C64** | — | **5,072.0 tok/s (`28.19 ms`, `79.3/u`)** | **>5,000 agg on 1 GPU** |

### TP2 (2× 325 W Max-Q, `NODE` PCIe, `iommu=pt`) — Mean across Prose / Coding / Counting

| Concurrency | **V2 TP2 Max-Q Aggregate** | Per-User | Step Time | tok/step |
|---|---:|---:|---:|---:|
| **C1** | **443.7 tok/s** *(counting: 529.2)* | 443.7 tok/s | **5.00 ms** | 2.22 |
| **C4** | **1,254.6 tok/s** | 313.6 tok/s | **7.12 ms** | 2.23 |
| **C16** | **3,355.9 tok/s** | 209.7 tok/s | **10.61 ms** | 2.22 |
| **C32** | **5,061.1 tok/s** *(prose 4,423 · coding 4,572 · counting 6,189)* | **158.2 tok/s** | **14.03 ms** | 2.21 |

## Quick Start

```bash
# TP1 RAM Engram (1x RTX PRO 6000)
./recipes/vllm-v2/serve.sh

# TP2 RAM Engram (2x RTX PRO 6000, auto-builds SM120 libqwen4_ar_hc.so on first run)
./recipes/vllm-v2/serve-tp2.sh
```
