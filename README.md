# miniFlashinfer

miniFlashinfer is a deliberately small implementation of the paged-attention
operator boundary used by LLM serving engines. Version 0.2 supports BF16-only
dense MHA/GQA models on one NVIDIA GPU and integrates with SGLang. It is meant
to be read and modified, not used as a production kernel library.

The validated target models are Qwen3-0.6B, Qwen3-8B, and Llama-3.1-8B. Start with the
Chinese tutorial at [`tutorial/README.md`](tutorial/README.md); the original
scope and experiment contract are in [`tutorial/00_plan.md`](tutorial/00_plan.md).

The implementation has three operations: page-size-one KV append, causal
prefill/extend attention, and decode attention. Extend uses a tiled Tensor Core
kernel; decode uses a short-sequence path plus split-KV online-softmax merging.
Small Triton autotune spaces choose the launch configuration for BF16/A100.
The SGLang change is kept as a small patch under `patches/` so the
serving-engine boundary remains visible.

miniFlashinfer is released under the [MIT License](LICENSE).

## Quick start

Requirements: Linux, an NVIDIA Ampere-or-newer GPU (BF16/SM80+), a working
NVIDIA driver, `git`, and `curl`. The 8B BF16 checkpoints normally need at
least 24 GiB of GPU memory. Model downloads also require roughly 35 GiB of disk
cache. Llama-3.1-8B is gated; accept its Hugging Face license and export
`HF_TOKEN`, or point `LLAMA_MODEL` at a local checkpoint.

The command below installs `uv` if necessary, downloads Python 3.12, creates
and activates `.venv` inside the script, runs `uv sync`, installs the pinned
CUDA/SGLang stack, applies the miniFlashInfer SGLang patch, checks the kernels,
and benchmarks both attention backends on all three models:

```bash
HF_TOKEN=hf_... bash scripts/quick_start.sh smoke
```

Two modes are available:

```bash
# 2 requests/model/backend: installation and end-to-end smoke timing
bash scripts/quick_start.sh smoke

# 8 requests/model/backend: a less noisy end-to-end comparison
bash scripts/quick_start.sh benchmark
```

Each model is run once with FlashInfer and once with miniFlashInfer while all
other SGLang arguments remain identical. JSON results and comparisons are
written under `benchmark/results/quick-start-<timestamp>/`. `uv run --no-sync`
is used after the pinned runtime is installed, so every command stays in the
isolated environment without a later sync removing SGLang's CUDA packages.
Each result records the GPU model, compute capability, VRAM, CUDA version, and
package versions, which makes results from non-A100 machines identifiable.

Models and memory settings can be overridden without editing the script:

```bash
QWEN_SMALL_MODEL=/models/Qwen3-0.6B \
QWEN_8B_MODEL=/models/Qwen3-8B \
LLAMA_MODEL=/models/Llama-3.1-8B-Instruct \
MEM_FRACTION=0.85 \
bash scripts/quick_start.sh benchmark
```
