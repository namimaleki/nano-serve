# workloads.py
#
# Makes the fake requests I benchmark with. Every engine gets the exact same
# requests, so if the numbers change, it's because the engine changed.
#
# A request = a prompt (a list of token ids) + how many tokens to generate.
# The ids are random. The text is nonsense, but the GPU does the same work.
#
# Print a summary: python -m bench.workloads

import math
import random
from dataclasses import dataclass

# Prompt and output lengths, in tokens. Both ends are allowed.
PROMPT_MIN, PROMPT_MAX = 32, 1024
OUTPUT_MIN, OUTPUT_MAX = 16, 512

# Qwen2.5's special tokens (like "end of text") start here. I only pick normal
# tokens, so ids go from 0 to 151642.
NUM_NORMAL_TOKENS = 151_643


@dataclass(frozen=True)  # frozen = can't be changed after it's made
class Request:
    id: int
    prompt_ids: list[int]
    max_new_tokens: int


def sample_length(rng, low, high):
    """Pick a random whole number from low to high, favoring small ones."""
    # Real traffic has many short requests and a few long ones. Picking on a
    # log scale copies that: 32-64 comes up as often as 512-1024.
    log_length = rng.uniform(math.log(low), math.log(high))

    # exp undoes the log. Lengths must be whole numbers, so I round.
    return round(math.exp(log_length))


def make_workload(num_requests, seed=0):
    """Make a list of requests. Same seed -> same list, every time."""
    # My own random generator, so other code can't disturb my numbers.
    rng = random.Random(seed)

    workload = []
    for i in range(num_requests):
        prompt_length = sample_length(rng, PROMPT_MIN, PROMPT_MAX)
        output_length = sample_length(rng, OUTPUT_MIN, OUTPUT_MAX)

        # Fill the prompt with random token ids.
        prompt_ids = [rng.randrange(NUM_NORMAL_TOKENS)
                      for _ in range(prompt_length)]

        workload.append(Request(i, prompt_ids, output_length))
    return workload


def main():
    workload = make_workload(1000)
    prompts = sorted(len(r.prompt_ids) for r in workload)
    outputs = sorted(r.max_new_tokens for r in workload)
    for name, lengths in [("prompt", prompts), ("output", outputs)]:
        middle = lengths[len(lengths) // 2]
        print(f"{name}: min {lengths[0]}, middle {middle}, max {lengths[-1]}")


if __name__ == "__main__":
    main()
