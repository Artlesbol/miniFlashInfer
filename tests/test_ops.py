import math

import pytest
import torch

from mini_flashinfer import (
    build_decode_metadata,
    build_extend_metadata,
    paged_attention,
    paged_kv_append,
)


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _reference(q, k_cache, v_cache, req_to_token, metadata, scale):
    outputs = []
    for query_id in range(q.shape[0]):
        req = int(metadata.query_req[query_id])
        req_pool = int(metadata.req_pool_indices[req])
        length = min(int(metadata.seq_lens[req]), int(metadata.query_pos[query_id]) + 1)
        slots = req_to_token[req_pool, :length].long()
        key = k_cache[slots]
        value = v_cache[slots]
        repeats = q.shape[1] // key.shape[1]
        key = key.repeat_interleave(repeats, dim=1)
        value = value.repeat_interleave(repeats, dim=1)
        score = torch.einsum("hd,lhd->hl", q[query_id].float(), key.float()) * scale
        outputs.append(torch.einsum("hl,lhd->hd", score.softmax(-1), value.float()))
    return torch.stack(outputs).to(q.dtype)


def test_rejects_fp16():
    q = torch.empty(1, 1, 64, device="cuda", dtype=torch.float16)
    cache = torch.empty_like(q)
    req_to_token = torch.zeros(1, 1, device="cuda", dtype=torch.int64)
    metadata = build_decode_metadata(
        torch.zeros(1, device="cuda", dtype=torch.int32),
        torch.ones(1, device="cuda", dtype=torch.int32),
        max_seq_len=1,
    )
    with pytest.raises(ValueError, match="BF16"):
        paged_attention(q, cache, cache, req_to_token, metadata, 0.125)


def test_kv_append():
    torch.manual_seed(0)
    dtype = torch.bfloat16
    k = torch.randn(7, 4, 64, device="cuda", dtype=dtype)
    v = torch.randn_like(k)
    kc = torch.zeros(31, 4, 64, device="cuda", dtype=dtype)
    vc = torch.zeros_like(kc)
    slots = torch.tensor([17, 2, 29, 5, 11, 23, 7], device="cuda")
    paged_kv_append(k, v, kc, vc, slots)
    torch.cuda.synchronize()
    torch.testing.assert_close(kc[slots], k, rtol=0, atol=0)
    torch.testing.assert_close(vc[slots], v, rtol=0, atol=0)


@pytest.mark.parametrize("q_heads,kv_heads,head_dim", [(8, 8, 64), (16, 4, 128)])
def test_decode_attention(q_heads, kv_heads, head_dim):
    torch.manual_seed(1)
    dtype = torch.bfloat16
    lengths = torch.tensor([1, 37, 79], device="cuda", dtype=torch.int32)
    req_pool_indices = torch.tensor([2, 0, 3], device="cuda", dtype=torch.int32)
    req_to_token = torch.zeros(4, 96, device="cuda", dtype=torch.int64)
    permutation = torch.randperm(4 * 96, device="cuda").reshape(4, 96)
    req_to_token.copy_(permutation)
    k = torch.randn(4 * 96, kv_heads, head_dim, device="cuda", dtype=dtype)
    v = torch.randn_like(k)
    q = torch.randn(3, q_heads, head_dim, device="cuda", dtype=dtype)
    metadata = build_decode_metadata(req_pool_indices, lengths)
    scale = 1 / math.sqrt(head_dim)
    actual = paged_attention(q, k, v, req_to_token, metadata, scale)
    expected = _reference(q, k, v, req_to_token, metadata, scale)
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("q_heads,length", [(16, 1056), (16, 2050), (32, 1056), (32, 2050)])
def test_long_grouped_decode_attention(q_heads, length):
    """Exercise Qwen 2:1 and Llama 4:1 grouped decode paths."""
    torch.manual_seed(3)
    dtype = torch.bfloat16
    lengths = torch.tensor([length], device="cuda", dtype=torch.int32)
    req_pool_indices = torch.tensor([0], device="cuda", dtype=torch.int32)
    req_to_token = torch.arange(length, device="cuda").reshape(1, length)
    k = torch.randn(length, 8, 128, device="cuda", dtype=dtype)
    v = torch.randn_like(k)
    q = torch.randn(1, q_heads, 128, device="cuda", dtype=dtype)
    metadata = build_decode_metadata(req_pool_indices, lengths)
    scale = 1 / math.sqrt(q.shape[-1])
    actual = paged_attention(q, k, v, req_to_token, metadata, scale)
    expected = _reference(q, k, v, req_to_token, metadata, scale)
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


def test_extend_attention():
    torch.manual_seed(2)
    dtype = torch.bfloat16
    prefix = torch.tensor([3, 11, 0], device="cuda", dtype=torch.int32)
    extend = torch.tensor([5, 2, 7], device="cuda", dtype=torch.int32)
    lengths = prefix + extend
    req_pool_indices = torch.tensor([1, 3, 0], device="cuda", dtype=torch.int32)
    req_to_token = torch.randperm(4 * 32, device="cuda").reshape(4, 32)
    k = torch.randn(4 * 32, 4, 128, device="cuda", dtype=dtype)
    v = torch.randn_like(k)
    q = torch.randn(int(extend.sum()), 16, 128, device="cuda", dtype=dtype)
    metadata = build_extend_metadata(
        req_pool_indices, lengths, prefix, extend, q.shape[0]
    )
    scale = 1 / math.sqrt(q.shape[-1])
    actual = paged_attention(q, k, v, req_to_token, metadata, scale)
    expected = _reference(q, k, v, req_to_token, metadata, scale)
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
