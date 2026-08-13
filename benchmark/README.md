# Operator benchmarks

Each supported operator has an independently runnable entry point. Every entry
uses the same input tensors, CUDA stream, warmup count, CUDA Event timer, dtype,
and shape for miniFlashinfer and the corresponding FlashInfer public API.
Planning/metadata construction is outside both timed regions.

```bash
python benchmark/bench_kv_append.py --model-shape all
python benchmark/bench_decode.py --model-shape all
python benchmark/bench_extend.py --model-shape all
```

The default output files are respectively `kv_append.json`, `decode.json`, and
`extend.json` under `benchmark/results/`. A single target shape can be selected
with `--model-shape teaching`, `qwen3_0_6b`, or `llama3_1_8b`.

The target TP=1 attention shapes are encoded in `bench_ops.py`:

| Model shape | Q heads | KV heads | head dim |
|---|---:|---:|---:|
| Qwen3-0.6B | 16 | 8 | 128 |
| Qwen3-8B | 32 | 8 | 128 |
| Llama-3.1-8B | 32 | 8 | 128 |

`bench_ops.py --operator all` remains available for a full matrix. It is an
orchestrator, not the only way to run the individual operator measurements.

The end-to-end script stores both complete wall-clock throughput and a steady-
state throughput that excludes the first measured batch from both backends.
Raw `batch_wall_seconds` and `batch_completion_tokens` remain in each JSON, so
the startup/steady-state distinction is auditable rather than hidden.
