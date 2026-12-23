#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

constexpr int H = 2048;
constexpr int HC = 4;
constexpr int THREADS = 256;          // 256 threads * 8 bf16 = 2048 = H
constexpr int VEC_PER_ROW = H / 8;    // 256 uint4 per row
constexpr int VEC_PER_SLICE = VEC_PER_ROW / HC; // 64 uint4 per stream CTA
constexpr long long SPIN_LIMIT = 4000000000LL;

__device__ __forceinline__ void st_release_sys(uint32_t* p, uint32_t v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint32_t ld_acquire_sys(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

union Bf16x8 {
  uint4 u4;
  __nv_bfloat162 b2[4];
};

__global__ void __launch_bounds__(THREADS) qwen4_ar_hc_combine_norm_kernel(
    const uint4* __restrict__ x_local,
    const uint4* __restrict__ res_in,
    const __nv_bfloat16* __restrict__ inj_in,
    const uint4* __restrict__ w_norm,
    uint4* __restrict__ hs_out,
    uint4* __restrict__ xn_out,
    uint4* __restrict__ recv_local,
    uint4* __restrict__ recv_peer,
    uint32_t* __restrict__ flags_local,
    uint32_t* __restrict__ flags_peer,
    uint32_t* __restrict__ epoch_p,
    uint32_t* __restrict__ done_p,
    int M, int TMAX, float eps) {
  const int stream = blockIdx.x;
  const int row = blockIdx.y;
  const int tid = threadIdx.x;

  const uint32_t epoch = *reinterpret_cast<volatile uint32_t*>(epoch_p);
  const int slot = epoch & 1;
  const uint32_t target = epoch + 1u;

  uint4* peer_row = recv_peer + ((size_t)slot * TMAX + row) * VEC_PER_ROW;
  const uint4* local_row = recv_local + ((size_t)slot * TMAX + row) * VEC_PER_ROW;

  // Phase 1: push 1/4 slice of row to peer
  const uint4 x_loc_u4 = __ldg(x_local + (size_t)row * VEC_PER_ROW + tid);
  if (tid < VEC_PER_SLICE) {
    const int idx = stream * VEC_PER_SLICE + tid;
    peer_row[idx] = __ldg(x_local + (size_t)row * VEC_PER_ROW + idx);
  }
  __syncthreads();
  if (tid == 0) {
    __threadfence_system();
    st_release_sys(flags_peer + ((size_t)slot * TMAX + row) * HC + stream, target);
  }

  // Phase 2: overlap local GDDR7 loads with PCIe P2P flight time
  const size_t hc_off = ((size_t)row * HC + stream) * VEC_PER_ROW + tid;
  const uint4 res_u4 = __ldg(res_in + hc_off);
  const uint4 w_u4 = __ldg(w_norm + (size_t)stream * VEC_PER_ROW + tid);
  float inj_scale = 1.0f;
  if (inj_in != nullptr) {
    float iv = __bfloat162float(__ldg(inj_in + row * HC + stream)) * 0.25f;
    inj_scale = 2.0f / (1.0f + __expf(-iv));
  }

  // Phase 3: wait for all 4 slices of peer's row
  if (tid < HC) {
    const uint32_t* fl = flags_local + ((size_t)slot * TMAX + row) * HC + tid;
    const long long t0 = clock64();
    while (ld_acquire_sys(fl) != target) {
      if (clock64() - t0 > SPIN_LIMIT) __trap();
    }
  }
  __syncthreads();

  const uint4 x_peer_u4 = __ldcv(local_row + tid);

  Bf16x8 xl, xp, rv, wv, ov, yv;
  xl.u4 = x_loc_u4;
  xp.u4 = x_peer_u4;
  rv.u4 = res_u4;
  wv.u4 = w_u4;

  float out_f[8];
  float sum_sq = 0.0f;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    __nv_bfloat162 ar = __hadd2(xl.b2[i], xp.b2[i]);
    float2 arf = __bfloat1622float2(ar);
    float2 rvf = __bfloat1622float2(rv.b2[i]);
    float c0 = fmaf(arf.x, inj_scale, rvf.x);
    float c1 = fmaf(arf.y, inj_scale, rvf.y);
    __nv_bfloat162 ob = __float22bfloat162_rn(make_float2(c0, c1));
    ov.b2[i] = ob;
    float2 of = __bfloat1622float2(ob);
    out_f[2 * i] = of.x;
    out_f[2 * i + 1] = of.y;
    sum_sq = fmaf(of.x, of.x, sum_sq);
    sum_sq = fmaf(of.y, of.y, sum_sq);
  }

  hs_out[hc_off] = ov.u4;

  #pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, mask);
  }
  __shared__ float smem[8];
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (lane == 0) smem[warp] = sum_sq;
  __syncthreads();
  float total_sq = (tid < 8) ? smem[tid] : 0.0f;
  if (warp == 0) {
    #pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) {
      total_sq += __shfl_xor_sync(0xffffffff, total_sq, mask);
    }
    if (lane == 0) smem[0] = rsqrtf(total_sq * (1.0f / (float)H) + eps);
  }
  __syncthreads();
  const float rrms = smem[0];

  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 wf = __bfloat1622float2(wv.b2[i]);
    float y0 = out_f[2 * i] * rrms;
    y0 = fmaf(y0, wf.x, y0);
    float y1 = out_f[2 * i + 1] * rrms;
    y1 = fmaf(y1, wf.y, y1);
    yv.b2[i] = __float22bfloat162_rn(make_float2(y0, y1));
  }
  xn_out[hc_off] = yv.u4;

  __syncthreads();
  if (tid == 0) {
    __threadfence();
    if (atomicAdd(done_p, 1u) == (uint32_t)(M * HC - 1)) {
      *done_p = 0;
      *epoch_p = target;
    }
  }
}

extern "C" int launch_qwen4_ar_hc_combine_norm(
    const void* x_local,
    const void* res_in,
    const void* inj_in,
    const void* w_norm,
    void* hs_out,
    void* xn_out,
    void* recv_local,
    void* recv_peer,
    void* flags_local,
    void* flags_peer,
    void* epoch_p,
    void* done_p,
    int M, int TMAX, float eps,
    void* stream_ptr) {
  dim3 grid(HC, M);
  qwen4_ar_hc_combine_norm_kernel<<<grid, THREADS, 0, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
      reinterpret_cast<const uint4*>(x_local),
      reinterpret_cast<const uint4*>(res_in),
      reinterpret_cast<const __nv_bfloat16*>(inj_in),
      reinterpret_cast<const uint4*>(w_norm),
      reinterpret_cast<uint4*>(hs_out),
      reinterpret_cast<uint4*>(xn_out),
      reinterpret_cast<uint4*>(recv_local),
      reinterpret_cast<uint4*>(recv_peer),
      reinterpret_cast<uint32_t*>(flags_local),
      reinterpret_cast<uint32_t*>(flags_peer),
      reinterpret_cast<uint32_t*>(epoch_p),
      reinterpret_cast<uint32_t*>(done_p),
      M, TMAX, eps);
  return (int)cudaGetLastError();
}
