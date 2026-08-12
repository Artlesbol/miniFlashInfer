"""Model-level correctness smoke test for one selected attention backend."""

import argparse
import json

import sglang as sgl


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--backend", choices=("flashinfer", "mini_flashinfer"), required=True)
    args = parser.parse_args()
    engine = sgl.Engine(
        model_path=args.model,
        attention_backend=args.backend,
        dtype="bfloat16",
        tp_size=1,
        page_size=1,
        disable_cuda_graph=True,
        random_seed=20260813,
        mem_fraction_static=0.55,
        trust_remote_code=False,
        log_level="info",
    )
    try:
        prompts = [
            "The capital of France is",
            "Write one sentence explaining paged attention:",
        ]
        output = engine.generate(
            prompts,
            {"temperature": 0, "max_new_tokens": 16},
            return_logprob=True,
        )
        print(json.dumps({"backend": args.backend, "output": output}, ensure_ascii=False))
    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()
