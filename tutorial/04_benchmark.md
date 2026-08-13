# 4. Benchmark：先算子，后端到端

## 4.1 公平性与环境

测试机为 A100-SXM4-40GB，容器为 `miniflashinfer-a100`。软件栈是 PyTorch
2.13.0+cu130、CUDA 13.0、FlashInfer 0.6.17 和固定提交的 SGLang。miniFlashinfer
仅支持 BF16。

三个算子各有独立入口：

```bash
python benchmark/bench_kv_append.py --model-shape qwen3_0_6b
python benchmark/bench_decode.py --model-shape qwen3_0_6b
python benchmark/bench_extend.py --model-shape qwen3_0_6b
```

每条记录让 mini 和 FlashInfer 共享输入、CUDA stream、warmup、CUDA Event 和 shape；
plan/metadata 均在双方计时区间外。脚本先用 BF16 GEMM 稳定 GPU 时钟，并把 Triton
autotune 实际选中的配置写进 JSON。倍率定义为 `mini p50 / FlashInfer p50`。

## 4.2 为什么初版很慢

初版 KV append 已接近基线，但 attention 只有一个“每 query/head 串行扫 KV”的
kernel：长 decode 没有 split-KV，prefill 没有 query tiling，也没有 `tl.dot` Tensor
Core。结果是长 decode 最差约 26x，带 prefix extend 最差 111x。

优化版本仍保持教学结构，只加入三点：

1. prefill 使用 Tensor Core 的 query/KV 二维 tile；
2. decode 先复用 GQA 的 K/V，再按长度选择单阶段或 split-KV + state merge；
3. 有限 Triton autotune 搜索 tile、splits、warps 和 stages，热路径直调选中 kernel。

## 4.3 优化后的逐算子结果

完整逐点数据和选中配置位于 `benchmark/results/final-*.json`。下面汇总所有 shape 的
倍率范围与几何平均：

| 模型 shape | 算子 | 单点范围 | 几何平均 |
|---|---|---:|---:|
| Qwen3-0.6B，16Q/8KV/128 | KV append | 1.17–1.20x | 1.18x |
| Qwen3-0.6B | decode | 0.98–1.58x | 1.21x |
| Qwen3-0.6B | extend | 0.83–1.79x | 1.20x |
| Llama-3.1-8B，32Q/8KV/128 | KV append | 1.15–1.17x | 1.16x |
| Llama-3.1-8B | decode | 0.99–1.40x | 1.12x |
| Llama-3.1-8B | extend | 0.86–1.55x | 1.06x |

因此“每个单点都等于或快于 FlashInfer”尚未实现，但六组矩阵都已到同一性能量级；
相对初版的数量级差距已经消失。Llama batch=2/kv=1024 的 decode 已由 1.36x 降至
1.00x，真实生成边界 kv=1056 为 1.03x。剩余最差点主要是 Qwen 的中等 batch decode、
极小 batch 的纯 prefill，以及更长 KV；进一步优化需要 warp-specialized pipeline 或
把 KV append 与 attention 相邻工作融合。

## 4.4 严格单变量端到端结果

### 2:1 GQA 增量验证（2026-08-13）

Qwen3-0.6B 实际 decode shape（BF16、batch 8、16Q/8KV/128D）先单独测量；KV 长度
128/256/384/512/768/1024/1152/1280 各进行 5 轮，并交错 backend 顺序。八点
`mini p50 / FlashInfer p50` 几何平均为 **0.978x**，范围为 0.767–1.157x，因此先通过
“整体打平”门槛，再运行模型。

端到端使用 128 输入、1024 输出、16 请求、batch 8。两套 engine 严格串行运行，除
attention backend 外 invariants hash 相同：

| 口径 | FlashInfer | miniFlashInfer | mini / FlashInfer |
|---|---:|---:|---:|
| 完整 output tok/s | 257.63 | 248.66 | 0.965x |
| 排除双方首批后的稳态 output tok/s | 252.29 | 248.12 | 0.983x |

这表明 2:1 教学 kernel 在长 decode 的稳态端到端已基本持平；完整口径仍落后 3.5%，
不能表述成全面更快。

`bench_sglang.py` 对模型路径及除 backend 外所有 engine 参数计算 SHA-256；比较脚本
要求 hash、workload 和完整 invariants 相同。两组都使用 BF16、TP=1、page size 1、
固定请求 token/seed，并关闭 CUDA Graph、radix cache、overlap schedule 和 chunked
prefill。warmup 使用与计时相同的 batch shape，确保两边 JIT/plan/autotune 都不进入
计时区间。

| 模型/工作负载 | FlashInfer output tok/s | mini output tok/s | mini / FlashInfer |
|---|---:|---:|---:|
| Qwen3-0.6B，128 in / 64 out，16 请求，batch 8 | 232.09 | 237.63 | 1.024x |
| Qwen3-0.6B，1024 in / 32 out，8 请求，batch 4 | 107.58 | 119.37 | 1.110x |
| Llama-3.1-8B，128 in / 32 out，4 请求，batch 2 | 42.51 | 57.68 | 1.357x |
| Llama-3.1-8B，1024 in / 32 out，8 请求，batch 2 | 51.17 | 47.13 | 0.921x |

Llama 使用相同 `mem_fraction_static=0.75`；0.55 不能在 40GB A100 上同时容纳权重和
KV cache。前三组已经打平或更快；Llama 中等长度的完整 wall-clock 仍落后 7.9%，
因此不能笼统声称所有端到端 workload 都已打平。该组 mini 的首批为 1.70s，随后三批
为 1.22–1.26s；双方都排除首批后的稳态吞吐为 FlashInfer 50.91、mini 51.47 output
tok/s，即 1.011x。benchmark 同时保存完整与稳态指标以及每批原始耗时，避免用稳态
数字掩盖一次性开销。这里也不表示 mini 的 attention 全面强于 FlashInfer：GEMM、
MLP、采样和调度完全相同，会摊薄 attention 的差异；另外 FlashInfer 的能力面远大于
这个 BF16/page-size-one 教学特化实现。

## 4.5 测量陷阱

- Triton autotune key 不能使用逐 token 变化的精确 KV 长度，否则生成每一步都会重搜；
  本项目使用 2 的幂长度桶。
- warmup batch 必须与 measured batch 相同，否则第一批计时会包含新 shape 搜索。
- 应同时报告完整 wall-clock 与排除双方首批的稳态值；前者反映残余一次性开销，后者
  检查持续服务是否打平。不能只选择其中更好看的一个。
- autotuner wrapper 的 Python dispatch 会污染微秒级测量；搜索完成后应直调 JIT kernel。
- A100 动态时钟会使不同进程的绝对微秒数出现档位变化；同进程 ratio 更可信。
- BF16 reduction order 可能让 greedy token 后续分叉。算子正确性由 FP32 reference 和
  容差判定，端到端固定 `ignore_eos` 保证工作 token 数一致，并保存 output IDs 审计。
