"""The thin SGLang adapter; all attention math stays in miniFlashinfer."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .attention import build_decode_metadata, build_extend_metadata
from .ops import paged_attention, paged_kv_append

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.model_runner import ModelRunner


def _attention_backend_base():
    from sglang.srt.layers.attention.base_attn_backend import AttentionBackend

    return AttentionBackend


class MiniFlashInferAttnBackend(_attention_backend_base()):
    """Minimal page-size-one MHA/GQA backend for eager single-GPU inference."""

    needs_cpu_seq_lens = False

    def __init__(self, model_runner: ModelRunner):
        super().__init__()
        from sglang.srt.runtime_context import get_parallel

        args = model_runner.server_args
        unsupported = []
        if model_runner.dtype is not torch.bfloat16:
            unsupported.append("dtype != bfloat16")
        if (getattr(model_runner, "page_size", 1) or 1) != 1:
            unsupported.append("page_size != 1")
        if not args.disable_cuda_graph:
            unsupported.append("CUDA graph enabled")
        if args.speculative_algorithm is not None:
            unsupported.append("speculative decoding")
        if model_runner.sliding_window_size is not None:
            unsupported.append("sliding-window attention")
        if model_runner.use_mla_backend:
            unsupported.append("MLA")
        if model_runner.model_config.is_encoder_decoder:
            unsupported.append("cross attention")
        if get_parallel().attn_dcp_size != 1:
            unsupported.append("decode context parallelism")
        if unsupported:
            raise ValueError(
                "mini_flashinfer v0.2 does not support: " + ", ".join(unsupported)
            )

        self.req_to_token_pool = model_runner.req_to_token_pool
        self.token_to_kv_pool = model_runner.token_to_kv_pool
        kv_quant_method = self.token_to_kv_pool.get_kv_cache_quant_method()
        if kv_quant_method is None or getattr(kv_quant_method, "name", None) != "unquantized":
            raise ValueError("mini_flashinfer requires an unquantized BF16 KV cache")
        self.forward_metadata = None

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        if forward_batch.forward_mode.is_decode():
            seq_lens_cpu = forward_batch.seq_lens_cpu
            max_seq_len = (
                int(seq_lens_cpu.max().item()) if seq_lens_cpu is not None else None
            )
            self.forward_metadata = build_decode_metadata(
                forward_batch.req_pool_indices,
                forward_batch.seq_lens,
                max_seq_len=max_seq_len,
            )
        else:
            if forward_batch.extend_seq_lens is None:
                raise ValueError(
                    "mini_flashinfer v0.2 supports normal extend/prefill only"
                )
            self.forward_metadata = build_extend_metadata(
                forward_batch.req_pool_indices,
                forward_batch.seq_lens,
                forward_batch.extend_prefix_lens,
                forward_batch.extend_seq_lens,
                forward_batch.extend_num_tokens,
                max_query_len=(
                    max(forward_batch.extend_seq_lens_cpu)
                    if forward_batch.extend_seq_lens_cpu is not None
                    else None
                ),
                max_kv_len=(
                    int(forward_batch.seq_lens_cpu.max().item())
                    if forward_batch.seq_lens_cpu is not None
                    else None
                ),
            )

    def _append_kv(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
    ) -> None:
        k_cache = self.token_to_kv_pool.get_key_buffer(layer.layer_id)
        v_cache = self.token_to_kv_pool.get_value_buffer(layer.layer_id)
        if k_cache.ndim != 3 or v_cache.ndim != 3:
            raise ValueError("mini_flashinfer v0.2 requires an NHD page-size-one cache")
        paged_kv_append(
            k.contiguous(),
            v.contiguous(),
            k_cache,
            v_cache,
            forward_batch.out_cache_loc,
        )

    def _run(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool,
        **kwargs,
    ) -> torch.Tensor:
        if kwargs.get("sinks") is not None or kwargs.get("score_mod") is not None:
            raise ValueError("mini_flashinfer v0.2 does not support sinks/score_mod")
        if layer.qk_head_dim != layer.v_head_dim:
            raise ValueError("mini_flashinfer v0.2 requires qk_head_dim == v_head_dim")
        if layer.k_scale is not None or layer.v_scale is not None:
            raise ValueError("mini_flashinfer v0.2 does not support scaled KV cache")
        if save_kv_cache:
            self._append_kv(k, v, layer, forward_batch)
        q = q.reshape(-1, layer.tp_q_head_num, layer.qk_head_dim)
        output = paged_attention(
            q,
            self.token_to_kv_pool.get_key_buffer(layer.layer_id),
            self.token_to_kv_pool.get_value_buffer(layer.layer_id),
            self.req_to_token_pool.req_to_token,
            self.forward_metadata,
            layer.scaling,
        )
        return output.reshape(output.shape[0], -1)

    def forward_extend(self, q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs):
        return self._run(q, k, v, layer, forward_batch, save_kv_cache, **kwargs)

    def forward_decode(self, q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs):
        return self._run(q, k, v, layer, forward_batch, save_kv_cache, **kwargs)

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        raise NotImplementedError("mini_flashinfer v0.2 requires --disable-cuda-graph")

    def get_cuda_graph_seq_len_fill_value(self):
        return 1

    def support_triton(self):
        return True
