# 5. 下一步练习

建议每次只改一项，并先扩充 reference test，再跑逐算子，最后跑相同端到端 trace。

1. **融合 2:1 GQA 的空行**：当前用固定四行 tile 和 mask 支持 Qwen 2:1；尝试把两个
   KV heads 合入一个 program，比较减少空行与增加地址计算的取舍。
2. **融合 split merge**：研究 cooperative launch 或 persistent CTA，减少长 decode 的
   第二次 kernel launch，同时保持 online-softmax 状态容易验证。
3. **真正的 page size > 1**：把 page id 与 page 内 offset 分开，测试最后一页不满。
4. **融合 KV append**：研究 SGLang 中 RoPE、cache layout 转换和写入的融合边界。
5. **CUDA Graph**：设计固定地址 metadata buffer，让 graph replay 时只更新内容。
6. **FP8/量化 KV**：本教学版本刻意只支持 BF16；可作为独立分支加入 scale、反量化，
   并把误差门槛与带宽收益分别报告。
7. **离线固化 autotune**：把 A100 的已选配置生成静态表，比较首次启动时间与稳态性能。

生产 FlashInfer 的价值并不只是某条 attention 公式，而是大量 shape、dtype、layout、
硬件和调度组合下的规划、代码生成与稳定性能。miniFlashinfer 的作用是先建立正确的
接口和算法心智模型，再用实验理解这些复杂度为什么存在。
