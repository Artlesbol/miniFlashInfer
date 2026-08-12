"""Metadata preparation, separated from kernels as in FlashInfer wrappers."""

from dataclasses import dataclass

import torch


def _length_bucket(length: int) -> int:
    """Power-of-two bucket prevents decode from autotuning once per token."""
    return max(128, 1 << (max(length, 1) - 1).bit_length())


@dataclass
class BatchMetadata:
    """Maps each packed query to a request and its absolute token position."""

    query_req: torch.Tensor
    query_pos: torch.Tensor
    req_pool_indices: torch.Tensor
    seq_lens: torch.Tensor
    query_indptr: torch.Tensor | None = None
    prefix_lens: torch.Tensor | None = None
    max_query_len: int = 1
    max_kv_len: int = 1
    num_kv_splits: int = 1
    partial_output: torch.Tensor | None = None
    partial_lse: torch.Tensor | None = None


def build_decode_metadata(
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    max_seq_len: int | None = None,
) -> BatchMetadata:
    batch_size = req_pool_indices.numel()
    if max_seq_len is None:
        max_seq_len = int(seq_lens.max().item())
    return BatchMetadata(
        query_req=torch.arange(batch_size, device=seq_lens.device, dtype=torch.int32),
        query_pos=seq_lens.to(torch.int32) - 1,
        req_pool_indices=req_pool_indices,
        seq_lens=seq_lens,
        max_kv_len=_length_bucket(max_seq_len),
        # Enough independent CTAs to occupy A100 on long, small-batch decode.
        num_kv_splits=min(16, max(1, (max_seq_len + 255) // 256)),
    )


def build_extend_metadata(
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    prefix_lens: torch.Tensor,
    extend_lens: torch.Tensor,
    num_queries: int,
    max_query_len: int | None = None,
    max_kv_len: int | None = None,
) -> BatchMetadata:
    """Build packed-query metadata without a CPU round trip."""
    batch_size = req_pool_indices.numel()
    request = torch.arange(batch_size, device=seq_lens.device, dtype=torch.int32)
    query_req = torch.repeat_interleave(
        request, extend_lens.to(torch.int64), output_size=num_queries
    )
    starts = torch.cumsum(extend_lens, dim=0) - extend_lens
    packed_index = torch.arange(num_queries, device=seq_lens.device, dtype=torch.int32)
    local_pos = packed_index - torch.repeat_interleave(
        starts.to(torch.int32), extend_lens.to(torch.int64), output_size=num_queries
    )
    query_pos = local_pos + torch.repeat_interleave(
        prefix_lens.to(torch.int32),
        extend_lens.to(torch.int64),
        output_size=num_queries,
    )
    query_indptr = torch.cat(
        [
            torch.zeros(1, device=seq_lens.device, dtype=torch.int32),
            torch.cumsum(extend_lens.to(torch.int32), dim=0),
        ]
    )
    if max_query_len is None:
        max_query_len = int(extend_lens.max().item())
    if max_kv_len is None:
        max_kv_len = int(seq_lens.max().item())
    return BatchMetadata(
        query_req,
        query_pos,
        req_pool_indices,
        seq_lens,
        query_indptr=query_indptr,
        prefix_lens=prefix_lens,
        max_query_len=_length_bucket(max_query_len),
        max_kv_len=_length_bucket(max_kv_len),
    )
