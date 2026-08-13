# Latest full A100 rerun (2026-08-13)

This directory contains a fresh run of commit `0f9c595` in the persistent
`miniflashinfer-a100` container. Correctness passed first: `9 passed` with BF16.

## Environment and caveat

- GPU: NVIDIA A100-SXM4-40GB
- Operator protocol: 100 warmups, 200 samples, 20 launches per CUDA Event
- Ratio for operators: mini p50 / FlashInfer p50 (lower is better)
- E2E invariant: only the SGLang attention backend differs within a pair
- An unrelated process continuously used roughly 20--31% of the shared GPU.
  Several operator points consequently show implausible clock/contention
  outliers. The raw results are retained, but individual extreme points must not
  be interpreted as kernel speedups.

## Operator matrix summary

| Model shape | Operator | Points | Ratio range | Geometric mean |
|---|---|---:|---:|---:|
| Qwen3-0.6B (16Q/8KV/128D) | KV append | 4 | 1.263--1.737x | 1.590x |
| Qwen3-0.6B | decode | 20 | 0.436--2.790x | 1.144x |
| Qwen3-0.6B | extend | 5 | 0.828--1.801x | 1.008x |
| Qwen3-8B (32Q/8KV/128D) | KV append | 4 | 1.089--9.535x | 2.733x |
| Qwen3-8B | decode | 20 | 0.645--3.489x | 1.156x |
| Qwen3-8B | extend | 5 | 0.820--1.909x | 1.025x |
| Llama-3.1-8B (32Q/8KV/128D) | KV append | 4 | 0.961--1.716x | 1.374x |
| Llama-3.1-8B | decode | 20 | 0.420--2.731x | 1.195x |
| Llama-3.1-8B | extend | 5 | 0.726--2.346x | 1.233x |

The matrices cover KV append token counts 1/16/256/2048, decode batches
1/2/8/32 crossed with KV lengths 128/1024/1056/2048/4096, and extend shapes
`(batch,prefix,new)`: `(1,0,128)`, `(1,1024,128)`, `(2,1024,128)`,
`(8,0,128)`, `(8,1024,128)`. Each JSON contains the absolute p50/p90/min
latencies for every point and selected Triton autotune configurations.

## End-to-end results

Throughput ratio is mini / FlashInfer (higher is better). All workloads generate
256 tokens per request. Runs in each pair are strictly serial.

| Model | Input/output | Requests/batch | Flash tok/s | mini tok/s | Full ratio | Steady ratio |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 128/256 | 16/8 | 236.41 | 231.77 | 0.980x | 1.018x |
| Qwen3-0.6B | 1024/256 | 16/8 | 250.20 | 240.04 | 0.959x | 0.929x |
| Qwen3-8B | 128/256 | 4/2 | 51.01 | 49.05 | 0.962x | 0.965x |
| Qwen3-8B | 1024/256 | 4/2 | 47.60 | 49.71 | 1.044x | 1.026x |
| Llama-3.1-8B | 128/256 | 4/2 | 60.63 | 55.15 | 0.910x | 0.900x |
| Llama-3.1-8B | 1024/256 | 4/2 | 57.53 | 55.34 | 0.962x | 0.976x |

All six pairs have matching invariant hashes and completion-token counts. Output
IDs may diverge after small BF16 reduction-order differences; operator accuracy
is checked separately against the FP32 reference.
