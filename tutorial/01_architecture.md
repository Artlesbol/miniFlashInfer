# 1. 架构与最小支持面

## 为什么只实现三个操作

一次普通 dense Transformer 推理中，SGLang 已经负责模型加载、请求调度、RoPE、
RMSNorm、线性层/MLP、采样以及 KV cache 的内存池。attention backend 真正需要
替换的只有：

1. 把当前 token 的 K/V 写到 SGLang 指定的 cache slot；
2. prefill/extend 阶段让每个新 query 看见已有 prefix 与自己之前的 token；
3. decode 阶段让单 token query 读取整段历史。

Qwen3-0.6B 和 Llama-3.1-8B 都是 GQA：query head 数量多于 KV head 数量，但
`q_heads % kv_heads == 0`。因此这三个操作已足以运行两者，而 RoPE 等算子并不属于
attention backend 的公平替换范围。

## 数据如何流动

```text
SGLang scheduler
  ├─ req_pool_indices / seq_lens / out_cache_loc
  ├─ Q, K, V from the model
  └─ MiniFlashInferAttnBackend
       ├─ build metadata        (prepare/plan 风格)
       ├─ paged_kv_append       (K/V -> token pool)
       └─ paged_attention       (token pool -> attention output)
```

SGLang 的 `req_to_token[request, logical_position]` 保存逻辑 token 到物理 cache slot
的映射。v0.1 固定 `page_size=1`，所以一个 slot 就是一页；这会牺牲生产性能，却把
地址计算简化成一次数组索引，适合教学。

## 沿用 FlashInfer 的设计方式

FlashInfer wrapper 通常把 `plan/prepare` 与 `run` 分开。miniFlashinfer 同样先用
`BatchMetadata` 准备每个 packed query 所属请求和绝对位置，再由 kernel 执行。
不同之处是这里不用 workspace planner、模板生成矩阵和多种 kernel backend；元数据
只是四个 PyTorch tensor。

## 明确不支持的能力

v0.1 仅支持单 GPU、eager、BF16/FP16、NHD cache、MHA/GQA、`head_dim <= 256`。
它会主动拒绝 CUDA Graph、量化 KV、speculative decoding、sliding window、MLA、
cross attention、decode context parallelism、attention sink 和 score modifier。
显式报错比悄悄走错误路径更适合作为参考实现。
