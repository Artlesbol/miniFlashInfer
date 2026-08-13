"""Two readable Triton kernels: KV scatter and online-softmax paged attention."""

import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK": 256}, num_warps=4),
        triton.Config({"BLOCK": 512}, num_warps=4),
        triton.Config({"BLOCK": 1024}, num_warps=4),
        triton.Config({"BLOCK": 1024}, num_warps=8),
    ],
    key=["row_elements"],
)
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


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_N": 16}, num_warps=2, num_stages=1),
        triton.Config({"BLOCK_N": 32}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_N": 64}, num_warps=4, num_stages=2),
    ],
    key=["BATCH_SIZE", "num_q_heads", "num_kv_heads", "head_dim", "MAX_KV_LEN"],
)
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
    BATCH_SIZE: tl.constexpr,
    MAX_KV_LEN: tl.constexpr,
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


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_N": 32}, num_warps=2, num_stages=1),
        triton.Config({"BLOCK_N": 64}, num_warps=2, num_stages=2),
        triton.Config({"BLOCK_N": 32}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 128}, num_warps=8, num_stages=2),
    ],
    key=["BATCH_SIZE", "num_q_heads", "num_kv_heads", "head_dim", "MAX_KV_LEN"],
)
@triton.jit
def grouped_decode_kernel(
    q,
    k_cache,
    v_cache,
    out,
    req_to_token,
    req_pool_indices,
    seq_lens,
    stride_qt: tl.constexpr,
    stride_qh: tl.constexpr,
    stride_ks: tl.constexpr,
    stride_kh: tl.constexpr,
    stride_vs: tl.constexpr,
    stride_vh: tl.constexpr,
    stride_ot: tl.constexpr,
    stride_oh: tl.constexpr,
    req_stride: tl.constexpr,
    num_q_heads: tl.constexpr,
    num_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    sm_scale: tl.constexpr,
    BATCH_SIZE: tl.constexpr,
    MAX_KV_LEN: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
):
    """Single-stage GQA decode: one K/V load serves a small query-head group."""
    req = tl.program_id(0)
    kv_head = tl.program_id(1)
    # Keep the dot-product tile four rows wide.  For 2:1 GQA the two inactive
    # rows are masked, which gives Triton a friendlier teaching-sized MMA tile.
    group = tl.arange(0, 4)
    group_mask = group < GROUP_SIZE
    dims = tl.arange(0, BLOCK_D)
    dim_mask = dims < head_dim
    kv_len = tl.load(seq_lens + req)
    req_pool = tl.load(req_pool_indices + req)
    q_heads = kv_head * GROUP_SIZE + group
    q_tile = tl.load(
        q
        + req * stride_qt
        + q_heads[:, None] * stride_qh
        + dims[None, :],
        mask=group_mask[:, None] & dim_mask[None, :],
        other=0.0,
    )
    running_max = tl.full((4,), -float("inf"), tl.float32)
    running_sum = tl.zeros((4,), tl.float32)
    accumulator = tl.zeros((4, BLOCK_D), tl.float32)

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
            + slots[None, :] * stride_ks
            + kv_head * stride_kh
            + dims[:, None],
            mask=dim_mask[:, None] & key_mask[None, :],
            other=0.0,
        )
        scores = tl.dot(q_tile, key) * sm_scale
        scores = tl.where(key_mask[None, :], scores, -float("inf"))
        new_max = tl.maximum(running_max, tl.max(scores, axis=1))
        old_scale = tl.exp(running_max - new_max)
        probability = tl.where(
            key_mask[None, :], tl.exp(scores - new_max[:, None]), 0.0
        )
        value = tl.load(
            v_cache
            + slots[:, None] * stride_vs
            + kv_head * stride_vh
            + dims[None, :],
            mask=key_mask[:, None] & dim_mask[None, :],
            other=0.0,
        )
        accumulator = accumulator * old_scale[:, None] + tl.dot(
            probability.to(value.dtype), value
        )
        running_sum = running_sum * old_scale + tl.sum(probability, axis=1)
        running_max = new_max

    tl.store(
        out
        + req * stride_ot
        + q_heads[:, None] * stride_oh
        + dims[None, :],
        accumulator / running_sum[:, None],
        mask=group_mask[:, None] & dim_mask[None, :],
    )


@triton.autotune(
    configs=[
        triton.Config({"NUM_SPLITS": 2, "BLOCK_N": 32}, num_warps=2, num_stages=1),
        triton.Config({"NUM_SPLITS": 2, "BLOCK_N": 64}, num_warps=2, num_stages=2),
        triton.Config({"NUM_SPLITS": 4, "BLOCK_N": 32}, num_warps=2, num_stages=1),
        triton.Config({"NUM_SPLITS": 4, "BLOCK_N": 64}, num_warps=2, num_stages=2),
        triton.Config({"NUM_SPLITS": 8, "BLOCK_N": 32}, num_warps=2, num_stages=1),
        triton.Config({"NUM_SPLITS": 8, "BLOCK_N": 64}, num_warps=2, num_stages=2),
        triton.Config({"NUM_SPLITS": 16, "BLOCK_N": 64}, num_warps=2, num_stages=2),
        triton.Config({"NUM_SPLITS": 16, "BLOCK_N": 128}, num_warps=4, num_stages=2),
    ],
    key=[
        "BATCH_SIZE",
        "num_q_heads",
        "num_kv_heads",
        "head_dim",
        "MAX_KV_LEN",
    ],
)
@triton.jit
def split_decode_kernel(
    q,
    k_cache,
    v_cache,
    partial,
    partial_lse,
    req_to_token,
    req_pool_indices,
    seq_lens,
    stride_qt: tl.constexpr,
    stride_qh: tl.constexpr,
    stride_ks: tl.constexpr,
    stride_kh: tl.constexpr,
    stride_vs: tl.constexpr,
    stride_vh: tl.constexpr,
    req_stride: tl.constexpr,
    partial_head_stride: tl.constexpr,
    partial_split_stride: tl.constexpr,
    lse_head_stride: tl.constexpr,
    lse_split_stride: tl.constexpr,
    num_q_heads: tl.constexpr,
    num_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    sm_scale: tl.constexpr,
    BATCH_SIZE: tl.constexpr,
    MAX_KV_LEN: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Decode stage 1: independent online-softmax state for each KV split."""
    req = tl.program_id(0)
    q_head = tl.program_id(1)
    split = tl.program_id(2)
    kv_head = q_head // (num_q_heads // num_kv_heads)
    dims = tl.arange(0, BLOCK_D)
    dim_mask = dims < head_dim
    kv_len = tl.load(seq_lens + req)
    req_pool = tl.load(req_pool_indices + req)
    split_size = tl.cdiv(tl.cdiv(kv_len, NUM_SPLITS), BLOCK_N) * BLOCK_N
    split_start = split * split_size
    split_end = tl.minimum(split_start + split_size, kv_len)

    q_vec = tl.load(
        q + req * stride_qt + q_head * stride_qh + dims,
        mask=dim_mask,
        other=0.0,
    ).to(tl.float32)
    running_max = -float("inf")
    running_sum = 0.0
    accumulator = tl.zeros((BLOCK_D,), tl.float32)

    for block_start in tl.range(split_start, split_end, BLOCK_N):
        keys = block_start + tl.arange(0, BLOCK_N)
        key_mask = keys < split_end
        slots = tl.load(
            req_to_token + req_pool * req_stride + keys,
            mask=key_mask,
            other=0,
        )
        key = tl.load(
            k_cache
            + slots[:, None] * stride_ks
            + kv_head * stride_kh
            + dims[None, :],
            mask=key_mask[:, None] & dim_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        scores = tl.sum(key * q_vec[None, :], axis=1) * sm_scale
        scores = tl.where(key_mask, scores, -float("inf"))
        new_max = tl.maximum(running_max, tl.max(scores, axis=0))
        old_scale = tl.exp(running_max - new_max)
        probability = tl.where(key_mask, tl.exp(scores - new_max), 0.0)
        value = tl.load(
            v_cache
            + slots[:, None] * stride_vs
            + kv_head * stride_vh
            + dims[None, :],
            mask=key_mask[:, None] & dim_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        accumulator = accumulator * old_scale + tl.sum(
            probability[:, None] * value, axis=0
        )
        running_sum = running_sum * old_scale + tl.sum(probability, axis=0)
        running_max = new_max

    valid = split_start < kv_len
    base = req * num_q_heads * partial_head_stride + q_head * partial_head_stride
    tl.store(
        partial + base + split * partial_split_stride + dims,
        tl.where(valid, accumulator / running_sum, 0.0),
        mask=dim_mask,
    )
    tl.store(
        partial_lse
        + req * num_q_heads * lse_head_stride
        + q_head * lse_head_stride
        + split * lse_split_stride,
        tl.where(valid, running_max + tl.log(running_sum), -float("inf")),
    )


@triton.autotune(
    configs=[
        triton.Config({"NUM_SPLITS": 4, "BLOCK_N": 32}, num_warps=2, num_stages=1),
        triton.Config({"NUM_SPLITS": 8, "BLOCK_N": 32}, num_warps=2, num_stages=1),
        triton.Config({"NUM_SPLITS": 8, "BLOCK_N": 64}, num_warps=2, num_stages=2),
        triton.Config({"NUM_SPLITS": 16, "BLOCK_N": 64}, num_warps=2, num_stages=2),
        triton.Config({"NUM_SPLITS": 4, "BLOCK_N": 32}, num_warps=4, num_stages=1),
        triton.Config({"NUM_SPLITS": 8, "BLOCK_N": 32}, num_warps=4, num_stages=1),
        triton.Config({"NUM_SPLITS": 8, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"NUM_SPLITS": 16, "BLOCK_N": 64}, num_warps=4, num_stages=2),
    ],
    key=[
        "BATCH_SIZE",
        "num_q_heads",
        "num_kv_heads",
        "head_dim",
        "MAX_KV_LEN",
    ],
)
@triton.jit
def grouped_split_decode_kernel(
    q,
    k_cache,
    v_cache,
    partial,
    partial_lse,
    req_to_token,
    req_pool_indices,
    seq_lens,
    stride_qt: tl.constexpr,
    stride_qh: tl.constexpr,
    stride_ks: tl.constexpr,
    stride_kh: tl.constexpr,
    stride_vs: tl.constexpr,
    stride_vh: tl.constexpr,
    req_stride: tl.constexpr,
    partial_head_stride: tl.constexpr,
    partial_split_stride: tl.constexpr,
    lse_head_stride: tl.constexpr,
    lse_split_stride: tl.constexpr,
    num_q_heads: tl.constexpr,
    num_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    sm_scale: tl.constexpr,
    BATCH_SIZE: tl.constexpr,
    MAX_KV_LEN: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
):
    """Decode stage 1 with one shared K/V tile per GQA head group."""
    req = tl.program_id(0)
    kv_head = tl.program_id(1)
    split = tl.program_id(2)
    group = tl.arange(0, 4)
    group_mask = group < GROUP_SIZE
    dims = tl.arange(0, BLOCK_D)
    dim_mask = dims < head_dim
    kv_len = tl.load(seq_lens + req)
    req_pool = tl.load(req_pool_indices + req)
    split_size = tl.cdiv(tl.cdiv(kv_len, NUM_SPLITS), BLOCK_N) * BLOCK_N
    split_start = split * split_size
    split_end = tl.minimum(split_start + split_size, kv_len)
    q_heads = kv_head * GROUP_SIZE + group
    q_tile = tl.load(
        q
        + req * stride_qt
        + q_heads[:, None] * stride_qh
        + dims[None, :],
        mask=group_mask[:, None] & dim_mask[None, :],
        other=0.0,
    )
    running_max = tl.full((4,), -float("inf"), tl.float32)
    running_sum = tl.zeros((4,), tl.float32)
    accumulator = tl.zeros((4, BLOCK_D), tl.float32)

    for block_start in tl.range(split_start, split_end, BLOCK_N):
        keys = block_start + tl.arange(0, BLOCK_N)
        key_mask = keys < split_end
        slots = tl.load(
            req_to_token + req_pool * req_stride + keys,
            mask=key_mask,
            other=0,
        )
        key = tl.load(
            k_cache
            + slots[None, :] * stride_ks
            + kv_head * stride_kh
            + dims[:, None],
            mask=dim_mask[:, None] & key_mask[None, :],
            other=0.0,
        )
        scores = tl.dot(q_tile, key) * sm_scale
        scores = tl.where(key_mask[None, :], scores, -float("inf"))
        new_max = tl.maximum(running_max, tl.max(scores, axis=1))
        old_scale = tl.exp(running_max - new_max)
        probability = tl.where(
            key_mask[None, :], tl.exp(scores - new_max[:, None]), 0.0
        )
        value = tl.load(
            v_cache
            + slots[:, None] * stride_vs
            + kv_head * stride_vh
            + dims[None, :],
            mask=key_mask[:, None] & dim_mask[None, :],
            other=0.0,
        )
        accumulator = accumulator * old_scale[:, None] + tl.dot(
            probability.to(value.dtype), value
        )
        running_sum = running_sum * old_scale + tl.sum(probability, axis=1)
        running_max = new_max

    valid = split_start < kv_len
    partial_base = (
        req * num_q_heads * partial_head_stride
        + q_heads[:, None] * partial_head_stride
        + split * partial_split_stride
    )
    tl.store(
        partial + partial_base + dims[None, :],
        tl.where(valid, accumulator / running_sum[:, None], 0.0),
        mask=group_mask[:, None] & dim_mask[None, :],
    )
    tl.store(
        partial_lse
        + req * num_q_heads * lse_head_stride
        + q_heads * lse_head_stride
        + split * lse_split_stride,
        tl.where(valid, running_max + tl.log(running_sum), -float("inf")),
        mask=group_mask,
    )


@triton.jit
def merge_split_decode_kernel(
    partial,
    partial_lse,
    out,
    stride_ot: tl.constexpr,
    stride_oh: tl.constexpr,
    partial_head_stride: tl.constexpr,
    partial_split_stride: tl.constexpr,
    lse_head_stride: tl.constexpr,
    lse_split_stride: tl.constexpr,
    head_dim: tl.constexpr,
    num_q_heads: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    req = tl.program_id(0)
    head = tl.program_id(1)
    dims = tl.arange(0, BLOCK_D)
    splits = tl.arange(0, NUM_SPLITS)
    dim_mask = dims < head_dim
    lse = tl.load(
        partial_lse
        + req * num_q_heads * lse_head_stride
        + head * lse_head_stride
        + splits * lse_split_stride
    )
    max_lse = tl.max(lse, axis=0)
    weight = tl.exp(lse - max_lse)
    weight_sum = tl.sum(weight, axis=0)
    partial_base = req * num_q_heads * partial_head_stride + head * partial_head_stride
    values = tl.load(
        partial
        + partial_base
        + splits[:, None] * partial_split_stride
        + dims[None, :],
        mask=dim_mask[None, :],
        other=0.0,
    )
    result = tl.sum(values * weight[:, None], axis=0) / weight_sum
    tl.store(
        out + req * stride_ot + head * stride_oh + dims,
        result,
        mask=dim_mask,
    )


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128}, num_warps=8, num_stages=2),
    ],
    key=[
        "BATCH_SIZE",
        "num_q_heads",
        "num_kv_heads",
        "head_dim",
        "MAX_QUERY_LEN",
        "MAX_KV_LEN",
    ],
)
@triton.jit
def tiled_extend_attention_kernel(
    q,
    k_cache,
    v_cache,
    out,
    req_to_token,
    query_indptr,
    prefix_lens,
    req_pool_indices,
    stride_qt: tl.constexpr,
    stride_qh: tl.constexpr,
    stride_ks: tl.constexpr,
    stride_kh: tl.constexpr,
    stride_vs: tl.constexpr,
    stride_vh: tl.constexpr,
    stride_ot: tl.constexpr,
    stride_oh: tl.constexpr,
    req_stride: tl.constexpr,
    num_q_heads: tl.constexpr,
    num_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    sm_scale: tl.constexpr,
    BATCH_SIZE: tl.constexpr,
    MAX_QUERY_LEN: tl.constexpr,
    MAX_KV_LEN: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Tensor-Core prefill: a query tile reuses each K/V tile."""
    req = tl.program_id(0)
    q_head = tl.program_id(1)
    q_block = tl.program_id(2)
    kv_head = q_head // (num_q_heads // num_kv_heads)
    q_start = tl.load(query_indptr + req)
    q_end = tl.load(query_indptr + req + 1)
    query_len = q_end - q_start
    prefix_len = tl.load(prefix_lens + req)
    req_pool = tl.load(req_pool_indices + req)

    rows = q_block * BLOCK_M + tl.arange(0, BLOCK_M)
    dims = tl.arange(0, BLOCK_D)
    row_mask = rows < query_len
    dim_mask = dims < head_dim
    q_tile = tl.load(
        q
        + (q_start + rows[:, None]) * stride_qt
        + q_head * stride_qh
        + dims[None, :],
        mask=row_mask[:, None] & dim_mask[None, :],
        other=0.0,
    )

    running_max = tl.full((BLOCK_M,), -float("inf"), tl.float32)
    running_sum = tl.zeros((BLOCK_M,), tl.float32)
    accumulator = tl.zeros((BLOCK_M, BLOCK_D), tl.float32)
    visible_end = tl.minimum(query_len, (q_block + 1) * BLOCK_M) + prefix_len

    for block_start in tl.range(0, visible_end, BLOCK_N):
        keys = block_start + tl.arange(0, BLOCK_N)
        key_mask = keys < visible_end
        slots = tl.load(
            req_to_token + req_pool * req_stride + keys,
            mask=key_mask,
            other=0,
        )
        key = tl.load(
            k_cache
            + slots[None, :] * stride_ks
            + kv_head * stride_kh
            + dims[:, None],
            mask=dim_mask[:, None] & key_mask[None, :],
            other=0.0,
        )
        scores = tl.dot(q_tile, key) * sm_scale
        causal = keys[None, :] <= (prefix_len + rows[:, None])
        score_mask = row_mask[:, None] & key_mask[None, :] & causal
        scores = tl.where(score_mask, scores, -float("inf"))
        block_max = tl.max(scores, axis=1)
        new_max = tl.maximum(running_max, block_max)
        old_scale = tl.exp(running_max - new_max)
        probability = tl.where(score_mask, tl.exp(scores - new_max[:, None]), 0.0)
        value = tl.load(
            v_cache
            + slots[:, None] * stride_vs
            + kv_head * stride_vh
            + dims[None, :],
            mask=key_mask[:, None] & dim_mask[None, :],
            other=0.0,
        )
        accumulator = accumulator * old_scale[:, None] + tl.dot(
            probability.to(value.dtype), value
        )
        running_sum = running_sum * old_scale + tl.sum(probability, axis=1)
        running_max = new_max

    tl.store(
        out
        + (q_start + rows[:, None]) * stride_ot
        + q_head * stride_oh
        + dims[None, :],
        accumulator / running_sum[:, None],
        mask=row_mask[:, None] & dim_mask[None, :],
    )
