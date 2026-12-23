"""Fused TP2 PCIe P2P AllReduce + HyperConnection combine + Gemma RMSNorm (SM120)."""
from __future__ import annotations

import ctypes
import os

import torch
import torch.distributed as dist

ENABLED = os.getenv("VLLM_QWEN4_AR_HC", "0") == "1"
SO_PATH = os.getenv("VLLM_QWEN4_AR_HC_SO", "/opt/qwen4_v2/libqwen4_ar_hc.so")
TMAX = 128
H = 2048
HC = 4
RECV_BYTES = 2 * TMAX * H * 2
FLAG_BYTES = 2 * TMAX * HC * 4

_st = None


class _CudaIpcHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_byte * 64)]


class _State:
    pass


def _get_cudart():
    lib = ctypes.CDLL("libcudart.so")
    lib.cudaSetDevice.argtypes = [ctypes.c_int]
    lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    lib.cudaMemset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
    lib.cudaIpcGetMemHandle.argtypes = [ctypes.POINTER(_CudaIpcHandle), ctypes.c_void_p]
    lib.cudaIpcOpenMemHandle.argtypes = [ctypes.POINTER(ctypes.c_void_p), _CudaIpcHandle, ctypes.c_uint]
    lib.cudaDeviceEnablePeerAccess.argtypes = [ctypes.c_int, ctypes.c_uint]
    return lib


def _init(device: torch.device) -> _State:
    global _st
    from vllm.distributed import get_tp_group

    tp = get_tp_group()
    if tp.world_size != 2:
        raise RuntimeError("VLLM_QWEN4_AR_HC requires tensor_parallel_size == 2")

    st = _State()
    k = ctypes.CDLL(SO_PATH)
    k.launch_qwen4_ar_hc_combine_norm.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
    ]
    k.launch_qwen4_ar_hc_combine_norm.restype = ctypes.c_int
    st.k = k

    lib = _get_cudart()
    lib.cudaSetDevice(device.index)
    # Peer access may already be enabled by NCCL/FlashInfer (rc=704 is cudaErrorPeerAccessAlreadyEnabled).
    lib.cudaDeviceEnablePeerAccess(1 - device.index, 0)

    base = ctypes.c_void_p()
    assert lib.cudaMalloc(ctypes.byref(base), RECV_BYTES + FLAG_BYTES) == 0
    assert lib.cudaMemset(base, 0, RECV_BYTES + FLAG_BYTES) == 0
    h = _CudaIpcHandle()
    assert lib.cudaIpcGetMemHandle(ctypes.byref(h), base) == 0

    handles = [None, None]
    dist.all_gather_object(handles, (tp.rank_in_group, bytes(h.reserved)), group=tp.cpu_group)
    peer_bytes = [b for r, b in handles if r != tp.rank_in_group][0]
    peer_h = _CudaIpcHandle()
    ctypes.memmove(peer_h.reserved, peer_bytes, 64)
    peer_base = ctypes.c_void_p()
    assert lib.cudaIpcOpenMemHandle(ctypes.byref(peer_base), peer_h, 1) == 0

    st.recv_local = base.value
    st.flags_local = base.value + RECV_BYTES
    st.recv_peer = peer_base.value
    st.flags_peer = peer_base.value + RECV_BYTES
    st.epoch = torch.zeros((1,), dtype=torch.int32, device=device)
    st.done = torch.zeros((1,), dtype=torch.int32, device=device)
    st.lib = lib
    torch.cuda.synchronize(device)
    tp.barrier()
    _st = st
    return st


def usable(x: torch.Tensor, res: torch.Tensor, w: torch.Tensor) -> bool:
    return (
        ENABLED
        and isinstance(x, torch.Tensor)
        and x.dtype == torch.bfloat16
        and res.dtype == torch.bfloat16
        and w.dtype == torch.bfloat16
        and x.dim() == 2
        and 1 <= x.shape[0] <= TMAX
        and x.shape[1] == H
        and res.shape[1] == H * HC
        and w.numel() == H * HC
    )


def run(
    x_local: torch.Tensor,
    res_in: torch.Tensor,
    inj_in: torch.Tensor | None,
    w_norm: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    st = _st if _st is not None else _init(x_local.device)
    x_c = x_local.contiguous()
    res_c = res_in.contiguous()
    inj_c = inj_in.contiguous() if inj_in is not None else None
    w_c = w_norm.contiguous()
    hs_out = torch.empty_like(res_c)
    xn_out = torch.empty_like(res_c)
    rc = st.k.launch_qwen4_ar_hc_combine_norm(
        x_c.data_ptr(),
        res_c.data_ptr(),
        inj_c.data_ptr() if inj_c is not None else 0,
        w_c.data_ptr(),
        hs_out.data_ptr(),
        xn_out.data_ptr(),
        st.recv_local,
        st.recv_peer,
        st.flags_local,
        st.flags_peer,
        st.epoch.data_ptr(),
        st.done.data_ptr(),
        x_c.shape[0],
        TMAX,
        float(eps),
        torch.cuda.current_stream(x_c.device).cuda_stream,
    )
    if rc != 0:
        raise RuntimeError(f"launch_qwen4_ar_hc_combine_norm failed with CUDA error {rc}")
    return hs_out, xn_out
