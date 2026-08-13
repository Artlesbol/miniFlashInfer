# miniFlashinfer

miniFlashinfer is a deliberately small implementation of the paged-attention
operator boundary used by LLM serving engines. Version 0.2 supports BF16-only
dense MHA/GQA models on one NVIDIA GPU and integrates with SGLang. It is meant
to be read and modified, not used as a production kernel library.

The initial target models are Qwen3-0.6B and Llama-3.1-8B. Start with the
Chinese tutorial at [`tutorial/README.md`](tutorial/README.md); the original
scope and experiment contract are in [`tutorial/00_plan.md`](tutorial/00_plan.md).

The implementation has three operations: page-size-one KV append, causal
prefill/extend attention, and decode attention. Extend uses a tiled Tensor Core
kernel; decode uses a short-sequence path plus split-KV online-softmax merging.
Small Triton autotune spaces choose the launch configuration for BF16/A100.
The SGLang change is kept as a small patch under `patches/` so the
serving-engine boundary remains visible.

miniFlashinfer is released under the [MIT License](LICENSE).
