# miniFlashinfer workspace

## Reproducible remote test environment

- SSH host: `A100-llb`
- Docker container: `miniflashinfer-a100`
- Model path in container: `/models` (host source `/rjs/data`; current container
  keeps the selected checkpoints under the same path).
- Qwen3-8B validated model path: `/models/Qwen3-8B-complete` (five BF16
  safetensors shards copied from host `/rjs/data/Qwen3-8B`).
- GPU: NVIDIA A100-SXM4-40GB
- The same named container must be reused for all correctness and benchmark runs.
- Do not compare results collected from different containers or dependency stacks.

## Benchmark invariant

For SGLang end-to-end comparisons, only `--attention-backend` may differ between
the FlashInfer baseline and miniFlashinfer runs. Model, dtype, tensor parallelism,
KV-cache dtype, memory fraction, request set, random seed, warmup, concurrency,
and all other server/client flags must remain identical.

## Upstream source policy

Upstream repositories live under `third_party/`, are pinned by
`third_party/UPSTREAM_COMMITS.md`, and are not part of this repository's source.
