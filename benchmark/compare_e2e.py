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
    print(json.dumps({
        "model": baseline["model"],
        "workload": baseline["workload"],
        "output_ids_equal": baseline["output_ids"] == candidate["output_ids"],
        "flashinfer_output_tok_s": b["output_tokens_per_second"],
        "mini_flashinfer_output_tok_s": c["output_tokens_per_second"],
        "mini_over_flashinfer": c["output_tokens_per_second"] / b["output_tokens_per_second"],
    }, indent=2))


if __name__ == "__main__":
    main()
