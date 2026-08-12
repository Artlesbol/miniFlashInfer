"""Two readable Triton kernels: KV scatter and online-softmax paged attention."""

import triton
import triton.language as tl


@triton.jit
def kv_append_kernel(
    k,
    v,
    k_cache,
    v_cache,
    slots,
    n_elements: tl.constexpr,
    row_elements: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0)
    offset = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offset < row_elements
    slot = tl.load(slots + token)
    tl.store(k_cache + slot * row_elements + offset, tl.load(k + token * row_elements + offset, mask=mask), mask=mask)
    tl.store(v_cache + slot * row_elements + offset, tl.load(v + token * row_elements + offset, mask=mask), mask=mask)


@triton.jit
def paged_attention_kernel(
    q,
    k_cache,
    v_cache,
    out,
    req_to_token,
    query_req,
    query_pos,
    req_pool_indices,
    seq_lens,
    stride_qt: tl.constexpr,
    stride_qh: tl.constexpr,
    stride_qd: tl.constexpr,
    stride_ks: tl.constexpr,
    stride_kh: tl.constexpr,
    stride_kd: tl.constexpr,
    stride_vs: tl.constexpr,
    stride_vh: tl.constexpr,
    stride_vd: tl.constexpr,
    stride_ot: tl.constexpr,
    stride_oh: tl.constexpr,
    stride_od: tl.constexpr,
    req_stride: tl.constexpr,
    num_q_heads: tl.constexpr,
    num_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    sm_scale: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """One program per (query, query-head), with online softmax over paged KV."""
    query_id = tl.program_id(0)
    q_head = tl.program_id(1)
    kv_head = q_head // (num_q_heads // num_kv_heads)
    dims = tl.arange(0, BLOCK_D)
    dim_mask = dims < head_dim

    req = tl.load(query_req + query_id)
    req_pool = tl.load(req_pool_indices + req)
    query_position = tl.load(query_pos + query_id)
    kv_len = tl.minimum(tl.load(seq_lens + req), query_position + 1)
    q_vec = tl.load(
        q + query_id * stride_qt + q_head * stride_qh + dims * stride_qd,
        mask=dim_mask,
        other=0.0,
    ).to(tl.float32)

    running_max = -float("inf")
    running_sum = 0.0
    accumulator = tl.zeros((BLOCK_D,), tl.float32)

    for block_start in tl.range(0, kv_len, BLOCK_N):
        keys = block_start + tl.arange(0, BLOCK_N)
        key_mask = keys < kv_len
        slots = tl.load(
            req_to_token + req_pool * req_stride + keys,
            mask=key_mask,
            other=0,
        )
        key = tl.load(
            k_cache
            + slots[:, None] * stride_ks
            + kv_head * stride_kh
            + dims[None, :] * stride_kd,
            mask=key_mask[:, None] & dim_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        scores = tl.sum(key * q_vec[None, :], axis=1) * sm_scale
        scores = tl.where(key_mask, scores, -float("inf"))

        block_max = tl.max(scores, axis=0)
        new_max = tl.maximum(running_max, block_max)
        old_scale = tl.exp(running_max - new_max)
        probability = tl.exp(scores - new_max)
        probability = tl.where(key_mask, probability, 0.0)
        running_sum = running_sum * old_scale + tl.sum(probability, axis=0)

        value = tl.load(
            v_cache
            + slots[:, None] * stride_vs
            + kv_head * stride_vh
            + dims[None, :] * stride_vd,
            mask=key_mask[:, None] & dim_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        accumulator = accumulator * old_scale + tl.sum(
            probability[:, None] * value, axis=0
        )
        running_max = new_max

    tl.store(
        out + query_id * stride_ot + q_head * stride_oh + dims * stride_od,
        accumulator / running_sum,
        mask=dim_mask,
    )
