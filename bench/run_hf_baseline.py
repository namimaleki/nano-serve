# run_hf_baseline.py
#
# Times Hugging Face on my workload, one request at a time, and saves the
# result. Plug the laptop in and close other GPU apps first.
#
# Run: python -m bench.run_hf_baseline

import argparse

from bench.harness import run_benchmark, write_csv
from bench.hf_engine import load_hf_engine
from bench.workloads import make_workload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=int, default=20)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--out", default="results/00_hf_baseline.csv")
    args = parser.parse_args()

    engine = load_hf_engine()
    workload = make_workload(args.requests)
    numbers = run_benchmark(engine, workload, num_runs=args.runs)
    numbers["num_requests"] = args.requests

    for name, value in numbers.items():
        print(f"{name:22} {value:10.2f}")
    write_csv(args.out, "hf_generate", numbers)
    print("saved to", args.out)


if __name__ == "__main__":
    main()
