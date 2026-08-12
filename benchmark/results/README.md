# Saved A100 results

- `final-{kv-append,decode,extend}-{qwen,llama}.json`: six independently
  launched BF16 operator runs after `7 passed` correctness tests. Each JSON
  contains every measured point and the Triton autotune configurations chosen
  on A100. FlashInfer public APIs are the baselines.
- `qwen-short-{flash,mini}-v4.json`: 128 input / 64 output tokens.
- `qwen-medium-{flash,mini}-v4.json`: 1024 input / 32 output tokens.
- `llama-short-{flash,mini}-v2.json`: 128 input / 32 output tokens with
  `mem_fraction_static=0.75` on A100-40GB.
- `llama-medium-{flash,mini}-final.json`: 1024 input / 32 output tokens, 8
  requests and batch 2 with the same Llama memory setting. Per-batch raw times
  support both full wall-clock and steady-state comparisons.

The older files without a final/v2/v4 suffix preserve the unoptimized teaching
baseline used in the performance investigation.

The E2E pairs embed a SHA-256 over every model/engine invariant except the
backend name. Use `../compare_e2e.py` to reject mismatched comparisons. JSONL
smoke-test output and logs are intentionally ignored because they contain
verbose request metadata and first-run JIT timing.
