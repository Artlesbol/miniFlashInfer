# 2. 三个算子的实现

## 2.1 Paged KV append

输入 K/V 的形状为 `[new_tokens, kv_heads, head_dim]`，`slots[t]` 是第 `t` 个
token 的物理 cache 位置。kernel 的二维 grid 是 `(token, row_chunk)`，每个 program
把一段连续 K 和 V 写到 `cache[slots[token]]`。实现见
`mini_flashinfer/kernels.py::kv_append_kernel`，Python 侧检查见
`mini_flashinfer/ops.py::paged_kv_append`。

它没有融合量化、layout 转换或 RoPE。这样 cache 写入的语义仅为一个 GPU scatter，
便于与 `index_copy_` 基线单独比较。

## 2.2 Decode attention：GQA 复用与 split-KV

一个 Triton program 处理一个 `(query, q_head)`。GQA 的 KV head 映射为：

```text
kv_head = q_head // (num_q_heads // num_kv_heads)
```

decode 根据 shape 走三条易读路径：短序列每个 `(query, q_head)` 串行扫描 KV；
2:1/4:1 GQA 让一个 program 同时处理共享 KV head 的 Q heads，K/V tile 只加载一次
并直接写最终输出；更长序列再把 KV 拆成 4/8/16 段，stage 1
按 GQA group 计算 online-softmax 状态，stage 2 用 log-sum-exp 权重合并。后者在 batch
很小时产生足够 CTA 占满 A100。为了不保存整行 attention score，每段只保存输出
向量和 LSE。对当前 block 的最大值 `b` 和旧状态
`m, l, acc`，更新为：

```text
m_new = max(m, b)
l_new = l * exp(m - m_new) + sum(exp(score - m_new))
acc_new = acc * exp(m - m_new) + sum(exp(score - m_new) * V)
output = acc / l
```

中间计算和 split 状态用 FP32，输出回到 Q 的 BF16 dtype。split 数、KV tile、warps
和 pipeline stages 由有限 Triton autotune 搜索；KV 长度按 2 的幂桶化，避免 decode
每增加一个 token 都触发新搜索。

2:1 GQA 仍采用同一份 kernel，而不是复制一个专用实现。为了让 A100 上的 `tl.dot`
保持规则的小 tile，Q 维固定为 4 行：2:1 时后两行用 mask 补零，也不写回；4:1 时
四行都有效。这是少量冗余计算换取更友好的 Tensor Core tile，同时保持实现容易讲解。

## 2.3 Prefill/extend attention：Tensor Core query tiling

`build_extend_metadata` 把 packed queries 映射到请求，
并计算绝对位置：

```text
query_pos = prefix_len + local_extend_position
kv_len = min(seq_len, query_pos + 1)
```

后一个式子同时实现 causal mask。优化前每个 query 独立重读 prefix，最差慢 111x；
现在一个 program 处理 `BLOCK_M × BLOCK_N` query/KV tile，用 `tl.dot` 运行 QK 和 PV，
同一 K/V tile 被多个 queries 复用并进入 A100 Tensor Core。autotune 在 16/32/64 的
query tile 与 64/128 的 KV tile 之间搜索。

## 2.4 Autotune 与热路径

`@triton.autotune` 只在首次遇到一个 shape bucket 时搜索。选定后，Python 侧缓存
`shape -> Config` 并直接调用底层 JIT kernel；否则 autotuner wrapper 的 host dispatch
会污染十几微秒级 kernel 测量。decode workspace 同样按 shape 复用。

这一设计仍然容易教学：核心概念只有 query tiling、GQA KV 复用、split-KV 和
online-softmax merge；没有引入 FlashInfer 的代码生成模板矩阵。

## 2.5 正确性测试

`tests/test_ops.py` 用 PyTorch FP32 reference 覆盖 BF16 KV append、MHA/GQA
decode、非连续 slot 映射、无 prefix 与带 prefix 的 extend，并检查有限值和误差。

```bash
docker exec miniflashinfer-a100 sh -lc \
  'cd /workspace/miniFlashinfer && pytest -q tests/test_ops.py'
```

A100 实测为 `9 passed`，其中包含单阶段和 split-KV 的 Qwen 2:1、Llama 4:1 GQA 路径，以及“FP16
必须拒绝”的负向测试。当前实现仅支持
BF16；这应当先于任何性能测试执行，性能数字不能替代正确性。
