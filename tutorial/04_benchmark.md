# 4. Benchmark：先算子，后端到端

## 4.1 环境与方法

测试机为 NVIDIA A100-SXM4-40GB，容器固定为 `miniflashinfer-a100`。逐算子结果使用
PyTorch 2.13.0+cu130、CUDA 13.0、FlashInfer Python 0.6.17；Llama 结果 JSON 还记录
SGLang `0.0.0.dev1+gb501311fa.d20260812`。两边共享输入、当前 CUDA stream、预热
次数与 CUDA Event 计时器。原始结果在
`benchmark/results/operator.json`。本次记录使用 5 次预热、20 次计时迭代；复现命令
的默认值提高为 20/100，以得到更稳定的分位数。

下面均为 BF16、16 个 Q heads、4 个 KV heads、head dim 128；单位为 p50 微秒，
`倍率 = mini / FlashInfer`，小于 1 才表示 mini 更快。

### Decode attention

| batch | KV 长度 | mini | FlashInfer | 倍率 |
|---:|---:|---:|---:|---:|
| 1 | 128 | 42.5 | 27.6 | 1.54x |
| 1 | 1024 | 236.5 | 32.8 | 7.22x |
| 1 | 4096 | 850.4 | 32.8 | 25.95x |
| 8 | 128 | 43.0 | 26.6 | 1.62x |
| 8 | 1024 | 241.7 | 42.0 | 5.76x |
| 8 | 4096 | 874.5 | 89.1 | 9.82x |
| 32 | 128 | 60.4 | 31.7 | 1.90x |
| 32 | 1024 | 351.2 | 93.7 | 3.75x |
| 32 | 4096 | 1304.1 | 257.0 | 5.07x |

短序列下固定开销占比较高，差距相对较小；KV 变长后，FlashInfer 的分块并行优势
迅速出现，才是更有代表性的趋势。

### KV append

这里直接调用 FlashInfer 的 `append_paged_kv_cache` 公共 API。为与 page-size-one
随机物理 slots 严格对应，每个新 token 构造成一个单 token 逻辑请求。

| 新 token 数 | mini | FlashInfer append | 倍率 |
|---:|---:|---:|---:|
| 1 | 11.3 | 15.4 | 0.73x |
| 16 | 12.8 | 14.3 | 0.89x |
| 256 | 13.3 | 15.4 | 0.87x |
| 2048 | 18.4 | 20.5 | 0.90x |

教学 kernel 在这个特化场景略快，因为它直接接收物理 slot；FlashInfer API 支持通用
page size、batch/position 与 page table，额外地址语义更完整。不能把此结果外推到
通用 paged append。

### Prefill/extend attention

| batch | prefix | extend | mini | FlashInfer | 倍率 |
|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 128 | 137.2 | 34.8 | 3.94x |
| 1 | 1024 | 128 | 1286.1 | 67.1 | 19.18x |
| 8 | 0 | 128 | 782.8 | 51.2 | 15.29x |
| 8 | 1024 | 128 | 20139.0 | 180.7 | 111.43x |

这组结果直接揭示教学复用 kernel 的代价：prefill 没有 query tiling，已有 prefix
越长，重复读取越严重。

## 4.2 端到端公平性合同

`benchmark/bench_sglang.py` 把除 backend 外的 engine 参数、模型路径和 workload
一起计算 SHA-256。`benchmark/compare_e2e.py` 只有在两个 hash 与 workload 完全相同
时才输出比较。共同参数包括 BF16、TP=1、page size 1、固定 seed、关闭 CUDA Graph、
radix cache、overlap schedule 和 chunked prefill；请求 token IDs 也由固定公式生成。
每组先 warmup，计时区间不包含模型加载和首轮 JIT。

复现 Qwen 短上下文：

```bash
python benchmark/bench_sglang.py --model Qwen/Qwen3-0.6B \
  --backend flashinfer --input-len 128 --output-len 64 \
  --requests 16 --warmup-requests 4 --batch-size 8 \
  --output benchmark/results/qwen-short-flash.json
python benchmark/bench_sglang.py --model Qwen/Qwen3-0.6B \
  --backend mini_flashinfer --input-len 128 --output-len 64 \
  --requests 16 --warmup-requests 4 --batch-size 8 \
  --output benchmark/results/qwen-short-mini.json
python benchmark/compare_e2e.py \
  benchmark/results/qwen-short-flash.json \
  benchmark/results/qwen-short-mini.json
```

### A100 端到端结果

| 模型/工作负载 | FlashInfer output tok/s | mini output tok/s | mini / FlashInfer |
|---|---:|---:|---:|
| Qwen3-0.6B，128 in / 64 out，16 请求，batch 8 | 238.92 | 228.92 | 0.958 |
| Qwen3-0.6B，1024 in / 32 out，8 请求，batch 4 | 109.73 | 59.10 | 0.539 |
| Llama-3.1-8B，128 in / 32 out，4 请求，batch 2 | 45.30 | 57.52 | 1.270 |

Llama 8B 两组统一使用 `--mem-fraction-static 0.75`；`0.55` 无法在 40GB A100 上
同时容纳权重和 KV cache。脚本把这个值纳入 invariant hash，因此不能误把不同内存
配置拿来比较。

Qwen 结果符合微基准：短上下文仅慢约 4%，到 1024-token prefill 后降为 FlashInfer
的约 54%。Llama 的短序列、小 batch 点中教学 kernel 快 27%，与 decode 微基准的某些
短点一致，反映固定规划/launch 开销；它不是长上下文优势，不能外推。端到端差距通常
小于最差单算子倍率，因为线性层、MLP、采样和调度在两组完全相同，且仍占总时间。

这些端到端数字是固定 trace 的单次完整测量（内部包含多个 request batch），用于本
项目的功能与趋势验证，不应作为严肃发布 benchmark 的置信区间。若要发布结果，应让
两种 backend 交替运行多轮，报告中位数和 p10/p90，并保持相同 invariant hash。

## 4.3 正确解读数值一致性

单算子测试以 FP32 reference 和 dtype 容差判定正确。端到端 smoke test 的 greedy
序列在前段一致，之后可能因 BF16 reduction order 产生接近的 logits 并走向不同 token；
固定 `ignore_eos` 保证两组仍执行相同 output token 数。benchmark 不以生成文本是否逐
token 相等作为性能公平性的条件，但保存 `output_ids` 供审计。

不要把第一次模型加载/JIT 时间当吞吐；不要比较不同 page size、radix cache 命中、
CUDA Graph 或请求 trace；也不要只报短序列上偶然有利的单个点。
