# 5. 下一步练习

建议每次只改一项，并先扩充 reference test，再跑逐算子，最后跑相同端到端 trace。

1. **Prefill query tiling**：一个 program 同时处理多个 query，复用 K/V；这是当前最
   明显的性能缺口。
2. **长序列 split-KV**：把 KV 维拆给多个 program，最后归并 online-softmax 的
   `(max, sum, accumulator)` 状态，改善 decode 长度扩展性。
3. **真正的 page size > 1**：把 page id 与 page 内 offset 分开，测试最后一页不满。
4. **融合 KV append**：研究 SGLang 中 RoPE、cache layout 转换和写入的融合边界。
5. **CUDA Graph**：设计固定地址 metadata buffer，让 graph replay 时只更新内容。
6. **FP8/量化 KV**：加入 scale、反量化，并把误差门槛与带宽收益分别报告。
7. **autotune**：按 head dim、KV 长度、batch 选择 `BLOCK_N`、warps 与 split 数，但
   保留一个简单默认路径供教学阅读。

生产 FlashInfer 的价值并不只是某条 attention 公式，而是大量 shape、dtype、layout、
硬件和调度组合下的规划、代码生成与稳定性能。miniFlashinfer 的作用是先建立正确的
接口和算法心智模型，再用实验理解这些复杂度为什么存在。
