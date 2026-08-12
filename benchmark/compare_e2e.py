import argparse
import json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    args = parser.parse_args()
    baseline = json.load(open(args.baseline))
    candidate = json.load(open(args.candidate))
    assert baseline["backend"] == "flashinfer"
    assert candidate["backend"] == "mini_flashinfer"
    assert baseline["model"] == candidate["model"]
    assert baseline["invariants"] == candidate["invariants"]
    assert baseline["invariant_hash_excluding_backend"] == candidate["invariant_hash_excluding_backend"]
    assert baseline["workload"] == candidate["workload"]
    b = baseline["metrics"]
    c = candidate["metrics"]
    b_steady = b.get("steady_state_output_tokens_per_second")
    c_steady = c.get("steady_state_output_tokens_per_second")
    print(json.dumps({
        "model": baseline["model"],
        "workload": baseline["workload"],
        "output_ids_equal": baseline["output_ids"] == candidate["output_ids"],
        "flashinfer_output_tok_s": b["output_tokens_per_second"],
        "mini_flashinfer_output_tok_s": c["output_tokens_per_second"],
        "mini_over_flashinfer": c["output_tokens_per_second"] / b["output_tokens_per_second"],
        "flashinfer_steady_state_output_tok_s": b_steady,
        "mini_flashinfer_steady_state_output_tok_s": c_steady,
        "steady_state_mini_over_flashinfer": (
            c_steady / b_steady if b_steady is not None and c_steady is not None else None
        ),
    }, indent=2))


if __name__ == "__main__":
    main()
