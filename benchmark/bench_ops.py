"""Matched microbenchmarks: same inputs, stream, warmup, and timer."""

import argparse
import json
import math
import platform
import time

import torch
from flashinfer import (
    BatchDecodeWithPagedKVCacheWrapper,
    BatchPrefillWithPagedKVCacheWrapper,
    append_paged_kv_cache,
)

from mini_flashinfer import (
    build_decode_metadata,
    build_extend_metadata,
    paged_attention,
    paged_kv_append,
)


def measure(fn, warmup: int, iterations: int) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(iterations):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000.0)
    values = torch.tensor(samples)
    return {
        "mean_us": values.mean().item(),
        "p50_us": values.quantile(0.50).item(),
        "p90_us": values.quantile(0.90).item(),
        "min_us": values.min().item(),
    }


def bench_decode(batch, kv_len, q_heads, kv_heads, head_dim, dtype, warmup, iterations):
    torch.manual_seed(0)
    device = "cuda"
    q = torch.randn(batch, q_heads, head_dim, dtype=dtype, device=device)
    k = torch.randn(batch * kv_len, kv_heads, head_dim, dtype=dtype, device=device)
    v = torch.randn_like(k)
    req_to_token = torch.arange(batch * kv_len, device=device).reshape(batch, kv_len)
    req_pool = torch.arange(batch, dtype=torch.int32, device=device)
    seq_lens = torch.full((batch,), kv_len, dtype=torch.int32, device=device)
    metadata = build_decode_metadata(req_pool, seq_lens)
    scale = 1 / math.sqrt(head_dim)

    workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=device)
    wrapper = BatchDecodeWithPagedKVCacheWrapper(workspace, "NHD")
    indptr = torch.arange(0, (batch + 1) * kv_len, kv_len, dtype=torch.int32, device=device)
    indices = torch.arange(batch * kv_len, dtype=torch.int32, device=device)
    last_page_len = torch.ones(batch, dtype=torch.int32, device=device)
    wrapper.plan(
        indptr,
        indices,
        last_page_len,
        q_heads,
        kv_heads,
        head_dim,
        1,
        q_data_type=dtype,
        kv_data_type=dtype,
    )

    mini = lambda: paged_attention(q, k, v, req_to_token, metadata, scale)
    flash = lambda: wrapper.run(q, (k[:, None], v[:, None]))
    return {
        "shape": {"batch": batch, "kv_len": kv_len, "q_heads": q_heads, "kv_heads": kv_heads, "head_dim": head_dim},
        "mini_flashinfer": measure(mini, warmup, iterations),
        "flashinfer": measure(flash, warmup, iterations),
    }


def bench_append(tokens, kv_heads, head_dim, dtype, warmup, iterations):
    k = torch.randn(tokens, kv_heads, head_dim, dtype=dtype, device="cuda")
    v = torch.randn_like(k)
    slots = torch.randperm(tokens, device="cuda", dtype=torch.int64)
    kc = torch.empty_like(k)
    vc = torch.empty_like(v)
    mini = lambda: paged_kv_append(k, v, kc, vc, slots)

    # With page_size=1, give every appended token its own logical request/page.
    # This maps exactly to the same randomized physical slots as miniFlashinfer.
    batch_indices = torch.arange(tokens, device="cuda", dtype=torch.int32)
    positions = torch.zeros(tokens, device="cuda", dtype=torch.int32)
    kv_indices = slots.to(torch.int32)
    kv_indptr = torch.arange(tokens + 1, device="cuda", dtype=torch.int32)
    last_page_len = torch.ones(tokens, device="cuda", dtype=torch.int32)
    flash = lambda: append_paged_kv_cache(
        k,
        v,
        batch_indices,
        positions,
        (kc[:, None], vc[:, None]),
        kv_indices,
        kv_indptr,
        last_page_len,
        "NHD",
    )
    return {
        "shape": {"tokens": tokens, "kv_heads": kv_heads, "head_dim": head_dim},
        "mini_flashinfer": measure(mini, warmup, iterations),
        "flashinfer": measure(flash, warmup, iterations),
    }


def bench_extend(batch, prefix_len, extend_len, q_heads, kv_heads, head_dim, dtype, warmup, iterations):
    total_len = prefix_len + extend_len
    q = torch.randn(batch * extend_len, q_heads, head_dim, dtype=dtype, device="cuda")
    k = torch.randn(batch * total_len, kv_heads, head_dim, dtype=dtype, device="cuda")
    v = torch.randn_like(k)
    req_to_token = torch.arange(batch * total_len, device="cuda").reshape(batch, total_len)
    req_pool = torch.arange(batch, dtype=torch.int32, device="cuda")
    seq_lens = torch.full((batch,), total_len, dtype=torch.int32, device="cuda")
    prefix_lens = torch.full((batch,), prefix_len, dtype=torch.int32, device="cuda")
    extend_lens = torch.full((batch,), extend_len, dtype=torch.int32, device="cuda")
    metadata = build_extend_metadata(req_pool, seq_lens, prefix_lens, extend_lens, q.shape[0])
    scale = 1 / math.sqrt(head_dim)

    workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    wrapper = BatchPrefillWithPagedKVCacheWrapper(workspace, "NHD", backend="fa2")
    qo_indptr = torch.arange(0, (batch + 1) * extend_len, extend_len, dtype=torch.int32, device="cuda")
    kv_indptr = torch.arange(0, (batch + 1) * total_len, total_len, dtype=torch.int32, device="cuda")
    indices = torch.arange(batch * total_len, dtype=torch.int32, device="cuda")
    last_page_len = torch.ones(batch, dtype=torch.int32, device="cuda")
    wrapper.plan(
        qo_indptr,
        kv_indptr,
        indices,
        last_page_len,
        q_heads,
        kv_heads,
        head_dim,
        1,
        causal=True,
        q_data_type=dtype,
        kv_data_type=dtype,
    )
    mini = lambda: paged_attention(q, k, v, req_to_token, metadata, scale)
    flash = lambda: wrapper.run(q, (k[:, None], v[:, None]))
    return {
        "shape": {"batch": batch, "prefix_len": prefix_len, "extend_len": extend_len, "q_heads": q_heads, "kv_heads": kv_heads, "head_dim": head_dim},
        "mini_flashinfer": measure(mini, warmup, iterations),
        "flashinfer": measure(flash, warmup, iterations),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--output", default="benchmark/results/operator.json")
    args = parser.parse_args()
    dtype = torch.bfloat16
    records = []
    for batch in (1, 8, 32):
        for kv_len in (128, 1024, 4096):
            records.append({"operator": "decode", **bench_decode(batch, kv_len, 16, 4, 128, dtype, args.warmup, args.iterations)})
    for tokens in (1, 16, 256, 2048):
        records.append({"operator": "kv_append", **bench_append(tokens, 4, 128, dtype, args.warmup, args.iterations)})
    for batch, prefix_len, extend_len in ((1, 0, 128), (1, 1024, 128), (8, 0, 128), (8, 1024, 128)):
        records.append({"operator": "extend", **bench_extend(batch, prefix_len, extend_len, 16, 4, 128, dtype, args.warmup, args.iterations)})
    payload = {
        "metadata": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(),
            "python": platform.python_version(),
            "time_unix": time.time(),
            "warmup": args.warmup,
            "iterations": args.iterations,
        },
        "records": records,
    }
    with open(args.output, "w") as file:
        json.dump(payload, file, indent=2)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
