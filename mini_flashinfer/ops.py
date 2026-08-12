"""Checked Python wrappers around the small Triton kernel surface."""

import torch
import triton

from .attention import BatchMetadata
from .kernels import kv_append_kernel, paged_attention_kernel


def _check_float_tensor(name: str, tensor: torch.Tensor) -> None:
    if not tensor.is_cuda or tensor.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"{name} must be a CUDA FP16/BF16 tensor")


def paged_kv_append(
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slots: torch.Tensor,
) -> None:
    """Scatter `[tokens, kv_heads, dim]` K/V into a page-size-one cache."""
    for name, tensor in (("k", k), ("v", v), ("k_cache", k_cache), ("v_cache", v_cache)):
        _check_float_tensor(name, tensor)
    if k.shape != v.shape or k_cache.shape != v_cache.shape:
        raise ValueError("K/V shapes must match")
    if k.shape[1:] != k_cache.shape[1:] or slots.numel() != k.shape[0]:
        raise ValueError("KV append shapes or slot count do not match")
    if not all(t.is_contiguous() for t in (k, v, k_cache, v_cache)):
        raise ValueError("The teaching KV append kernel requires contiguous tensors")
    row_elements = k.shape[1] * k.shape[2]
    block = min(triton.next_power_of_2(row_elements), 1024)
    kv_append_kernel[(k.shape[0], triton.cdiv(row_elements, block))](
        k, v, k_cache, v_cache, slots, k.numel(), row_elements, BLOCK=block
    )


def paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    req_to_token: torch.Tensor,
    metadata: BatchMetadata,
    sm_scale: float,
) -> torch.Tensor:
    """Causal paged MHA/GQA for packed prefill, extend, or decode queries."""
    for name, tensor in (("q", q), ("k_cache", k_cache), ("v_cache", v_cache)):
        _check_float_tensor(name, tensor)
    if q.ndim != 3 or k_cache.ndim != 3 or k_cache.shape != v_cache.shape:
        raise ValueError("Expected Q and cache tensors shaped [tokens, heads, dim]")
    if q.shape[2] != k_cache.shape[2] or q.shape[1] % k_cache.shape[1] != 0:
        raise ValueError("Unsupported head dimension or GQA ratio")
    if q.shape[2] > 256:
        raise ValueError("The teaching kernel supports head_dim <= 256")
    output = torch.empty_like(q)
    block_d = triton.next_power_of_2(q.shape[2])
    paged_attention_kernel[(q.shape[0], q.shape[1])](
        q,
        k_cache,
        v_cache,
        output,
        req_to_token,
        metadata.query_req,
        metadata.query_pos,
        metadata.req_pool_indices,
        metadata.seq_lens,
        *q.stride(),
        *k_cache.stride(),
        *v_cache.stride(),
        *output.stride(),
        req_to_token.stride(0),
        q.shape[1],
        k_cache.shape[1],
        q.shape[2],
        sm_scale,
        BLOCK_N=32,
        BLOCK_D=block_d,
        num_warps=4,
    )
    return output
