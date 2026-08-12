# Saved A100 results

- `operator.json`: all 17 matched operator points after 7/7 correctness tests;
  FlashInfer public APIs are used for attention and KV append baselines.
- `qwen-short-{flash,mini}.json`: 128 input / 64 output tokens.
- `qwen-medium-{flashinfer,mini}.json`: 1024 input / 32 output tokens.
- `llama-short-{flashinfer,mini}.json`: 128 input / 32 output tokens with
  `mem_fraction_static=0.75` on A100-40GB.

The E2E pairs embed a SHA-256 over every model/engine invariant except the
backend name. Use `../compare_e2e.py` to reject mismatched comparisons. JSONL
smoke-test output and logs are intentionally ignored because they contain
verbose request metadata and first-run JIT timing.
