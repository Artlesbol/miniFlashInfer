"""Checked Python wrappers around the small Triton kernel surface."""

import torch
import triton

from .attention import BatchMetadata
from .kernels import (
    grouped_decode_kernel,
    grouped_split_decode_kernel,
    kv_append_kernel,
    merge_split_decode_kernel,
    paged_attention_kernel,
    split_decode_kernel,
    tiled_extend_attention_kernel,
)


# Triton autotune is used once per relevant shape. Hot calls launch the selected
# JIT function directly, avoiding Python autotuner dispatch in serving latency.
_AUTOTUNE_CONFIGS = {}
_WORKSPACES = {}


def _selected_config(kernel):
    return next(reversed(kernel.cache.values()))


def autotune_snapshot():
    """JSON-friendly record of the shape buckets and selected Triton configs."""
    return {
        repr(key): config.all_kwargs()
        for key, config in sorted(_AUTOTUNE_CONFIGS.items(), key=lambda item: repr(item[0]))
    }


def _check_float_tensor(name: str, tensor: torch.Tensor) -> None:
    if not tensor.is_cuda or tensor.dtype is not torch.bfloat16:
        raise ValueError(f"{name} must be a CUDA BF16 tensor")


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
    key = ("append", row_elements)
    config = _AUTOTUNE_CONFIGS.get(key)
    args = (k, v, k_cache, v_cache, slots, k.numel(), row_elements)
    grid = lambda meta: (k.shape[0], triton.cdiv(row_elements, meta["BLOCK"]))
    if config is None:
        kv_append_kernel[grid](*args)
        _AUTOTUNE_CONFIGS[key] = _selected_config(kv_append_kernel)
    else:
        kv_append_kernel.fn[grid](*args, **config.all_kwargs())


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
    if metadata.query_indptr is not None:
        key = (
            "extend",
            metadata.req_pool_indices.numel(),
            q.shape[1],
            k_cache.shape[1],
            q.shape[2],
            metadata.max_query_len,
            metadata.max_kv_len,
        )
        config = _AUTOTUNE_CONFIGS.get(key)
        grid = lambda meta: (
                metadata.req_pool_indices.numel(),
                q.shape[1],
                triton.cdiv(metadata.max_query_len, meta["BLOCK_M"]),
            )
        args = (
            q,
            k_cache,
            v_cache,
            output,
            req_to_token,
            metadata.query_indptr,
            metadata.prefix_lens,
            metadata.req_pool_indices,
            q.stride(0),
            q.stride(1),
            k_cache.stride(0),
            k_cache.stride(1),
            v_cache.stride(0),
            v_cache.stride(1),
            output.stride(0),
            output.stride(1),
            req_to_token.stride(0),
            q.shape[1],
            k_cache.shape[1],
            q.shape[2],
            sm_scale,
        )
        constants = {
            "BATCH_SIZE": metadata.req_pool_indices.numel(),
            "MAX_QUERY_LEN": metadata.max_query_len,
            "MAX_KV_LEN": metadata.max_kv_len,
            "BLOCK_D": block_d,
        }
        if config is None:
            tiled_extend_attention_kernel[grid](*args, **constants)
            _AUTOTUNE_CONFIGS[key] = _selected_config(tiled_extend_attention_kernel)
        else:
            tiled_extend_attention_kernel.fn[grid](
                *args, **constants, **config.all_kwargs()
            )
        return output
    group_size = q.shape[1] // k_cache.shape[1]
    grouped_single = (
        (group_size == 2 and metadata.num_kv_splits <= 5)
        or (group_size == 4 and metadata.num_kv_splits > 1 and metadata.max_kv_len <= 2048)
    )
    if grouped_single:
        key = (
            "decode_grouped_single",
            q.shape[0],
            q.shape[1],
            k_cache.shape[1],
            q.shape[2],
            metadata.max_kv_len,
        )
        config = _AUTOTUNE_CONFIGS.get(key)
        grid = (q.shape[0], k_cache.shape[1])
        args = (
            q,
            k_cache,
            v_cache,
            output,
            req_to_token,
            metadata.req_pool_indices,
            metadata.seq_lens,
            q.stride(0),
            q.stride(1),
            k_cache.stride(0),
            k_cache.stride(1),
            v_cache.stride(0),
            v_cache.stride(1),
            output.stride(0),
            output.stride(1),
            req_to_token.stride(0),
            q.shape[1],
            k_cache.shape[1],
            q.shape[2],
            sm_scale,
        )
        constants = {
            "BATCH_SIZE": q.shape[0],
            "MAX_KV_LEN": metadata.max_kv_len,
            "BLOCK_D": block_d,
            "GROUP_SIZE": group_size,
        }
        if config is None:
            grouped_decode_kernel[grid](*args, **constants)
            _AUTOTUNE_CONFIGS[key] = _selected_config(grouped_decode_kernel)
        else:
            grouped_decode_kernel.fn[grid](
                *args, **constants, **config.all_kwargs()
            )
        return output
    if metadata.num_kv_splits > 1:
        max_splits = 16
        partial_shape = (q.shape[0], q.shape[1], max_splits, q.shape[2])
        lse_shape = (q.shape[0], q.shape[1], max_splits)
        workspace_key = (q.device, partial_shape)
        workspace = _WORKSPACES.get(workspace_key)
        if workspace is None:
            workspace = (
                torch.empty(partial_shape, dtype=torch.float32, device=q.device),
                torch.empty(lse_shape, dtype=torch.float32, device=q.device),
            )
            _WORKSPACES[workspace_key] = workspace
        metadata.partial_output, metadata.partial_lse = workspace
        partial = metadata.partial_output
        partial_lse = metadata.partial_lse
        grouped = group_size in (2, 4)
        key = (
            "decode_grouped" if grouped else "decode_split",
            q.shape[0],
            q.shape[1],
            k_cache.shape[1],
            q.shape[2],
            metadata.max_kv_len,
        )
        config = _AUTOTUNE_CONFIGS.get(key)
        grid = lambda meta: (
            q.shape[0],
            k_cache.shape[1] if grouped else q.shape[1],
            meta["NUM_SPLITS"],
        )
        args = (
            q,
            k_cache,
            v_cache,
            partial,
            partial_lse,
            req_to_token,
            metadata.req_pool_indices,
            metadata.seq_lens,
            q.stride(0),
            q.stride(1),
            k_cache.stride(0),
            k_cache.stride(1),
            v_cache.stride(0),
            v_cache.stride(1),
            req_to_token.stride(0),
            partial.stride(1),
            partial.stride(2),
            partial_lse.stride(1),
            partial_lse.stride(2),
            q.shape[1],
            k_cache.shape[1],
            q.shape[2],
            sm_scale,
        )
        constants = {
            "BATCH_SIZE": q.shape[0],
            "MAX_KV_LEN": metadata.max_kv_len,
            "BLOCK_D": block_d,
        }
        kernel = grouped_split_decode_kernel if grouped else split_decode_kernel
        if grouped:
            constants["GROUP_SIZE"] = group_size
        if config is None:
            kernel[grid](*args, **constants)
            config = _selected_config(kernel)
            _AUTOTUNE_CONFIGS[key] = config
        else:
            kernel.fn[grid](*args, **constants, **config.all_kwargs())
        splits = config.kwargs["NUM_SPLITS"]
        merge_split_decode_kernel[(q.shape[0], q.shape[1])](
            partial,
            partial_lse,
            output,
            output.stride(0),
            output.stride(1),
            partial.stride(1),
            partial.stride(2),
            partial_lse.stride(1),
            partial_lse.stride(2),
            q.shape[2],
            q.shape[1],
            NUM_SPLITS=splits,
            BLOCK_D=block_d,
            num_warps=4,
        )
        return output
    key = (
        "decode_single",
        q.shape[0],
        q.shape[1],
        k_cache.shape[1],
        q.shape[2],
        metadata.max_kv_len,
    )
    config = _AUTOTUNE_CONFIGS.get(key)
    grid = (q.shape[0], q.shape[1])
    args = (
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
    )
    constants = {
        "BATCH_SIZE": q.shape[0],
        "MAX_KV_LEN": metadata.max_kv_len,
        "BLOCK_D": block_d,
    }
    if config is None:
        paged_attention_kernel[grid](*args, **constants)
        _AUTOTUNE_CONFIGS[key] = _selected_config(paged_attention_kernel)
    else:
        paged_attention_kernel.fn[grid](*args, **constants, **config.all_kwargs())
    return output
