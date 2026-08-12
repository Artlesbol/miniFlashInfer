# miniFlashinfer 教程

这个项目用约 1200 行核心 Python/Triton 代码（含 SGLang adapter 与参数校验），说明
FlashInfer 一类算子库如何接入
LLM serving engine。它已经在一张 A100-SXM4-40GB 上接入固定版本 SGLang，并以
Qwen3-0.6B 与 Llama-3.1-8B 做实际推理。

建议按下面顺序阅读：

1. [00_plan.md](00_plan.md)：v0.2 的边界、算子选择与公平实验约束。
2. [01_architecture.md](01_architecture.md)：SGLang、paged KV cache 与算子库的分工。
3. [02_operators.md](02_operators.md)：KV append、prefill/extend、decode 的实现。
4. [03_sglang_integration.md](03_sglang_integration.md)：如何把 backend 接入 SGLang。
5. [04_benchmark.md](04_benchmark.md)：A100 正确性、逐算子与端到端结果。
6. [05_exercises.md](05_exercises.md)：从教学实现继续优化的路线。

## 一键复现路径

```bash
./scripts/fetch_upstreams.sh
./scripts/setup_remote_container.sh
./scripts/setup_sglang.sh
```

远端环境及容器名持久化在项目根目录的 `AGENTS.md`。后两条脚本都复用
`miniflashinfer-a100`，不会每次创建新容器。代码和上游版本分别记录在
`third_party/UPSTREAM_COMMITS.md`。

在容器中先验证算子，再跑 benchmark：

```bash
cd /workspace/miniFlashinfer
pytest -q tests/test_ops.py
python benchmark/bench_kv_append.py --model-shape all
python benchmark/bench_decode.py --model-shape all
python benchmark/bench_extend.py --model-shape all
```

三个入口分别落盘，具体 shape 和计时合同见 `benchmark/README.md`。

端到端命令与公平性检查见 [04_benchmark.md](04_benchmark.md)。
