# trace_hf.py
#
# Runs one Hugging Face request for Nsight Systems to record. I add labels
# (called NVTX ranges) so I can find each part on the timeline:
#   prefill  reading the whole prompt and making the first token
#   decode   making one more token
#
# Run: nsys profile -t cuda,nvtx -f true -o hf_trace python -m bench.trace_hf
# (-f true replaces the old trace file)

import random

import torch
from torch.cuda import nvtx

from bench.harness import sync
from bench.hf_engine import load_hf_engine
from bench.workloads import NUM_NORMAL_TOKENS, Request

PROMPT_TOKENS = 512
NEW_TOKENS = 32


def main():
    rng = random.Random(0)
    prompt = [rng.randrange(NUM_NORMAL_TOKENS) for _ in range(PROMPT_TOKENS)]
    request = Request(0, prompt, NEW_TOKENS)
    engine = load_hf_engine()

    # Warm up without labels, so setup work isn't in the part I look at.
    for _ in range(2):
        engine(request, lambda: None)
    sync()

    made = 0

    # Each new token ends one label and starts the next.
    def on_token():
        nonlocal made
        made += 1
        nvtx.range_pop()
        if made < NEW_TOKENS:
            nvtx.range_push("decode")

    nvtx.range_push("generate")
    nvtx.range_push("prefill")
    engine(request, on_token)
    sync()
    nvtx.range_pop()  # ends "generate"
    print("tokens made:", made)


if __name__ == "__main__":
    main()
