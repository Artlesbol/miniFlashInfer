# Three-model A100 summary

All operator ratios are `mini p50 / FlashInfer p50`; lower is better. The
stable protocol uses BF16, 100 warmups, 200 samples, and 20 launches inside each
CUDA Event. Each backend is clock-warmed immediately before measurement.

| Model | Operator | Points | Ratio range | Geometric mean |
|---|---|---:|---:|---:|
| Qwen3-0.6B | KV append | 4 | 1.61–2.17x | 1.78x |
| Qwen3-0.6B | decode | 20 | 1.10–3.09x | 1.44x |
| Qwen3-0.6B | extend | 5 | 0.65–1.44x | 0.92x |
| Qwen3-8B | KV append | 4 | 1.31–1.35x | 1.33x |
| Qwen3-8B | decode | 20 | 0.67–2.50x | 1.10x |
| Qwen3-8B | extend | 5 | 0.88–1.87x | 1.09x |
| Llama-3.1-8B | KV append | 4 | 1.29–1.52x | 1.37x |
| Llama-3.1-8B | decode | 20 | 0.54–1.70x | 1.09x |
| Llama-3.1-8B | extend | 5 | 0.74–2.44x | 1.11x |

The A100 was shared with an unrelated idle `hypre_solver_runner`, and the user
cannot lock SM clocks. The 32Q/8KV/128 duplicate runs (Qwen3-8B and Llama)
therefore provide a useful repeatability check: their decode geometric means
are 1.10x and 1.09x despite noisier individual points.

End-to-end uses identical BF16 SGLang invariants within each pair; only the
attention backend changes. Full throughput includes every measured batch.
Steady throughput removes the first measured batch from both sides.

| Model/workload | Flash tok/s | mini tok/s | Full ratio | Steady ratio |
|---|---:|---:|---:|---:|
| Qwen3-0.6B, 128/64, batch 8 | 232.09 | 237.63 | 1.024x | 0.908x |
| Qwen3-0.6B, 1024/32, batch 4 | 107.58 | 119.37 | 1.110x | 1.068x |
| Qwen3-8B, 128/32, batch 2 | 38.55 | 42.49 | 1.102x | 1.048x |
| Qwen3-8B, 1024/32, batch 2 | 41.90 | 40.71 | 0.971x | 0.967x |
| Llama-3.1-8B, 128/32, batch 2 | 42.51 | 57.68 | 1.357x | 1.407x |
| Llama-3.1-8B, 1024/32, batch 2 | 51.17 | 47.13 | 0.921x | 1.011x |

The Qwen3-0.6B short result predates the stricter per-batch warmup fix, so its
full wall-clock number is the primary recorded result and the derived steady
ratio should be treated as diagnostic only.
