# 2. 三个算子的实现

## 2.1 Paged KV append

输入 K/V 的形状为 `[new_tokens, kv_heads, head_dim]`，`slots[t]` 是第 `t` 个
token 的物理 cache 位置。kernel 的二维 grid 是 `(token, row_chunk)`，每个 program
把一段连续 K 和 V 写到 `cache[slots[token]]`。实现见
`mini_flashinfer/kernels.py::kv_append_kernel`，Python 侧检查见
`mini_flashinfer/ops.py::paged_kv_append`。

它没有融合量化、layout 转换或 RoPE。这样 cache 写入的语义仅为一个 GPU scatter，
便于与 `index_copy_` 基线单独比较。

## 2.2 Decode attention

一个 Triton program 处理一个 `(query, q_head)`。GQA 的 KV head 映射为：

```text
kv_head = q_head // (num_q_heads // num_kv_heads)
```

kernel 每次读取 32 个历史 token，通过 `req_to_token` 找到物理 K/V。为了不保存整行
attention score，它使用 online softmax。对当前 block 的最大值 `b` 和旧状态
`m, l, acc`，更新为：

```text
m_new = max(m, b)
l_new = l * exp(m - m_new) + sum(exp(score - m_new))
acc_new = acc * exp(m - m_new) + sum(exp(score - m_new) * V)
output = acc / l
```

中间计算用 FP32，输出回到 Q 的 BF16/FP16 dtype。这个循环非常直观，但没有生产
FlashInfer 的跨 warp 分块、向量化、调度与长序列并行，所以长度增长后会明显变慢。

## 2.3 Prefill/extend attention

教学版刻意复用同一个 kernel。`build_extend_metadata` 把 packed queries 映射到请求，
并计算绝对位置：

```text
query_pos = prefix_len + local_extend_position
kv_len = min(seq_len, query_pos + 1)
```

后一个式子同时实现了 causal mask。复用使代码短小、语义统一，也是 benchmark 中
长 prefix prefill 落后最大的根因：每个 query 都会独立重读其可见 KV，未使用
FlashAttention 式 query tiling。

## 2.4 正确性测试

`tests/test_ops.py` 用 PyTorch FP32 reference 覆盖 FP16/BF16 KV append、MHA/GQA
decode、非连续 slot 映射、无 prefix 与带 prefix 的 extend，并检查有限值和误差。

```bash
docker exec miniflashinfer-a100 sh -lc \
  'cd /workspace/miniFlashinfer && pytest -q tests/test_ops.py'
```

A100 实测为 `7 passed`。这应当先于任何性能测试执行；性能数字不能替代正确性。
