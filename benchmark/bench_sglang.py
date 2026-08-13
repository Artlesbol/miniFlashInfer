"""Controlled SGLang E2E benchmark: the backend name is the only variable."""

import argparse
import hashlib
import json
import statistics
import time
import importlib.metadata
from pathlib import Path

import sglang as sgl
import torch


BASE_INVARIANTS = {
    "dtype": "bfloat16",
    "tp_size": 1,
    "page_size": 1,
    "disable_cuda_graph": True,
    "random_seed": 20260813,
    "trust_remote_code": False,
    "disable_radix_cache": True,
    "disable_overlap_schedule": True,
    "chunked_prefill_size": -1,
    "log_level": "error",
}


def make_requests(count: int, input_len: int, vocab_size: int) -> list[list[int]]:
    # Model-independent, deterministic, valid ordinary token IDs. Radix cache is
    # disabled, but distinct starts also prevent accidental prefix sharing.
    safe_vocab = max(vocab_size - 1024, 1)
    return [
        [1024 + ((request * 997 + token * 37) % safe_vocab) for token in range(input_len)]
        for request in range(count)
    ]


def percentile(values: list[float], fraction: float) -> float:
    values = sorted(values)
    return values[min(round((len(values) - 1) * fraction), len(values) - 1)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--backend", choices=("flashinfer", "mini_flashinfer"), required=True)
    parser.add_argument("--input-len", type=int, required=True)
    parser.add_argument("--output-len", type=int, required=True)
    parser.add_argument("--requests", type=int, default=32)
    parser.add_argument("--warmup-requests", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--mem-fraction-static", type=float, default=0.55)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    invariants = {**BASE_INVARIANTS, "mem_fraction_static": args.mem_fraction_static}
    engine_args = {"model_path": args.model, "attention_backend": args.backend, **invariants}
    invariant_hash = hashlib.sha256(
        json.dumps({"model_path": args.model, **invariants}, sort_keys=True).encode()
    ).hexdigest()
    engine = sgl.Engine(**engine_args)
    try:
        vocab_size = int(engine.tokenizer_manager.tokenizer.vocab_size)
        # Autotuned kernels key on batch shape. Warm up at the exact measured
        # batch size so compilation/search is never charged to the timed region.
        effective_warmup = max(args.warmup_requests, args.batch_size)
        all_ids = make_requests(effective_warmup + args.requests, args.input_len, vocab_size)
        sampling = {"temperature": 0, "max_new_tokens": args.output_len, "ignore_eos": True}

        # Warm up with the exact measured batch shape. A single larger generate
        # call would autotune BATCH_SIZE=effective_warmup, then charge the first
        # measured BATCH_SIZE=args.batch_size call for a second search.
        for start in range(0, effective_warmup, args.batch_size):
            engine.generate(
                input_ids=all_ids[start : start + args.batch_size],
                sampling_params=sampling,
            )

        outputs = []
        batch_wall_seconds = []
        batch_completion_tokens = []
        measured = all_ids[effective_warmup:]
        benchmark_start = time.perf_counter()
        for start in range(0, len(measured), args.batch_size):
            batch = measured[start : start + args.batch_size]
            begin = time.perf_counter()
            result = engine.generate(input_ids=batch, sampling_params=sampling)
            batch_wall_seconds.append(time.perf_counter() - begin)
            batch_outputs = result if isinstance(result, list) else [result]
            batch_completion_tokens.append(
                sum(x["meta_info"]["completion_tokens"] for x in batch_outputs)
            )
            outputs.extend(batch_outputs)
        wall_seconds = time.perf_counter() - benchmark_start

        completion_tokens = sum(x["meta_info"]["completion_tokens"] for x in outputs)
        prompt_tokens = sum(x["meta_info"]["prompt_tokens"] for x in outputs)
        request_latencies = [x["meta_info"]["e2e_latency"] for x in outputs]
        payload = {
            "model": args.model,
            "backend": args.backend,
            "invariants": invariants,
            "environment": {
                "torch": importlib.metadata.version("torch"),
                "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(0),
                "compute_capability": list(torch.cuda.get_device_capability(0)),
                "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
                "sglang": importlib.metadata.version("sglang"),
                "flashinfer_python": importlib.metadata.version("flashinfer-python"),
            },
            "invariant_hash_excluding_backend": invariant_hash,
            "workload": {
                "input_len": args.input_len,
                "output_len": args.output_len,
                "requests": args.requests,
                "warmup_requests": effective_warmup,
                "batch_size": args.batch_size,
            },
            "metrics": {
                "wall_seconds": wall_seconds,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens_per_second": (prompt_tokens + completion_tokens) / wall_seconds,
                "output_tokens_per_second": completion_tokens / wall_seconds,
                "request_latency_mean_seconds": statistics.mean(request_latencies),
                "request_latency_p50_seconds": percentile(request_latencies, 0.50),
                "request_latency_p90_seconds": percentile(request_latencies, 0.90),
                "batch_wall_seconds": batch_wall_seconds,
                "batch_completion_tokens": batch_completion_tokens,
                "steady_state_output_tokens_per_second": (
                    sum(batch_completion_tokens[1:]) / sum(batch_wall_seconds[1:])
                    if len(batch_wall_seconds) > 1
                    else completion_tokens / wall_seconds
                ),
            },
            "output_ids": [x["output_ids"] for x in outputs],
        }
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2))
        print(json.dumps({
            "model": payload["model"],
            "backend": payload["backend"],
            "workload": payload["workload"],
            "environment": payload["environment"],
            "metrics": payload["metrics"],
            "output": str(path),
        }, indent=2))
    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()
