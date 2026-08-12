"""Metadata preparation, separated from kernels as in FlashInfer wrappers."""

from dataclasses import dataclass

import torch


@dataclass
class BatchMetadata:
    """Maps each packed query to a request and its absolute token position."""

    query_req: torch.Tensor
    query_pos: torch.Tensor
    req_pool_indices: torch.Tensor
    seq_lens: torch.Tensor


def build_decode_metadata(
    req_pool_indices: torch.Tensor, seq_lens: torch.Tensor
) -> BatchMetadata:
    batch_size = req_pool_indices.numel()
    return BatchMetadata(
        query_req=torch.arange(batch_size, device=seq_lens.device, dtype=torch.int32),
        query_pos=seq_lens.to(torch.int32) - 1,
        req_pool_indices=req_pool_indices,
        seq_lens=seq_lens,
    )


def build_extend_metadata(
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    prefix_lens: torch.Tensor,
    extend_lens: torch.Tensor,
    num_queries: int,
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
    return BatchMetadata(query_req, query_pos, req_pool_indices, seq_lens)
