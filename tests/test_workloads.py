"""Tests for bench/workloads.py.

Run: pytest tests/test_workloads.py
"""

import random
import statistics

import pytest

from bench import workloads as w


# --- sample_length ---

def test_lengths_stay_in_range():
    rng = random.Random(0)
    lengths = [w.sample_length(rng, 32, 1024) for _ in range(5000)]
    assert min(lengths) >= 32
    assert max(lengths) <= 1024
    assert all(isinstance(n, int) for n in lengths)


def test_short_lengths_are_more_common():
    # Plain random picks would have a middle value near 528.
    # Picking on the log scale gives sqrt(32 * 1024), about 181.
    rng = random.Random(0)
    lengths = [w.sample_length(rng, 32, 1024) for _ in range(5000)]
    assert 160 < statistics.median(lengths) < 205


# --- make_workload ---

def test_makes_the_right_number_of_requests():
    workload = w.make_workload(10)
    assert [r.id for r in workload] == list(range(10))


def test_request_values_are_valid():
    for r in w.make_workload(200):
        assert w.PROMPT_MIN <= len(r.prompt_ids) <= w.PROMPT_MAX
        assert w.OUTPUT_MIN <= r.max_new_tokens <= w.OUTPUT_MAX
        assert all(0 <= t < w.NUM_NORMAL_TOKENS for t in r.prompt_ids)


def test_prompts_are_random():
    workload = w.make_workload(2)
    assert len(set(workload[0].prompt_ids)) > 10
    assert workload[0].prompt_ids[:10] != workload[1].prompt_ids[:10]


@pytest.mark.parametrize("other_seed", [1, 2, 42])
def test_different_seed_gives_different_requests(other_seed):
    assert w.make_workload(5, seed=0) != w.make_workload(5, seed=other_seed)


def test_same_seed_gives_same_requests():
    first = w.make_workload(5, seed=7)
    random.random()  # using Python's shared generator must not matter
    assert first == w.make_workload(5, seed=7)
