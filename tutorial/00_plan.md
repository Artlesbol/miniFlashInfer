# miniFlashinfer v0.2 implementation plan

## Goal

Build the smallest readable attention-operator backend that can run unmodified
Qwen3-0.6B and Llama-3.1-8B model graphs in SGLang on one NVIDIA A100. The
project teaches the boundary between a serving scheduler, a paged KV cache, and
GPU attention kernels. It is not a drop-in replacement for all FlashInfer APIs.

## Deliberate v0.2 scope

The backend replaces only the attention path used by dense MHA/GQA models:

1. **Paged KV-cache append**: scatter newly produced K/V states into SGLang's
   paged token pool using `out_cache_loc`.
2. **Extend/prefill attention**: causal attention for one or more variable-length
   sequences, including an existing prefix in the paged cache.
3. **Decode attention**: one-token-query GQA over each request's paged KV cache.
4. **SGLang adapter**: expose those operations through SGLang's attention backend
   lifecycle and select it explicitly as `mini_flashinfer`.

Qwen3-0.6B and Llama-3.1-8B both use RoPE, RMSNorm, gated MLPs, and GQA, but those
operations are outside an SGLang attention-backend swap. They remain on the same
SGLang implementations in both experiment arms. This both reduces teaching code
and enforces a meaningful controlled benchmark.

## API and implementation shape

- A small Python package owns public wrappers and validation.
- Triton kernels own paged KV writes and online-softmax attention. No generated
  template matrix, JIT cache manager, workspace planner, CUDA graphs, quantized
  KV cache, speculative decoding, sliding window, MLA, or distributed attention
  is included in v0.2.
- Like FlashInfer, the public layer separates metadata preparation from execution
  and operates directly on paged KV storage. Unlike production FlashInfer, the
  metadata is intentionally plain PyTorch tensors and Python dataclasses.

## Correctness gates

- Compare every operator with a PyTorch float32 reference over multiple lengths,
  batch sizes, head dimensions, MHA/GQA ratios, and non-contiguous page mappings.
- Test BF16 with an explicit tolerance against an FP32 reference; fail on NaN/Inf.
- Compare greedy token IDs and logits between SGLang FlashInfer and
  miniFlashinfer for fixed prompts before performance measurement.

## Benchmark order

1. Operator microbenchmarks for KV append, extend/prefill, and decode. Report
   latency distributions and effective token or memory throughput for every
   supported shape, against FlashInfer in the same process.
2. End-to-end offline/online SGLang benchmarks for Qwen3-0.6B and
   Llama-3.1-8B. Use fixed request traces covering short decode-heavy and long
   prefill-heavy workloads.
3. Run warmups before timed samples, synchronize CUDA around measurements, save
   raw JSON, and record GPU/software metadata.

The end-to-end experiment changes exactly one setting: `--attention-backend`
(`flashinfer` versus `mini_flashinfer`). All remaining server and client options,
request traces, seeds, and dependency versions are identical.

## Milestones

1. Pin upstream source and create the persistent A100 Docker environment.
2. Map the pinned SGLang backend interface and FlashInfer call semantics.
3. Implement and validate the three operators independently.
4. Add the SGLang adapter and smoke-test both target models.
5. Run microbenchmarks, then controlled end-to-end benchmarks.
6. Publish the implementation walkthrough, reproducibility commands, results,
   interpretation, limitations, and extension exercises under `tutorial/`.
