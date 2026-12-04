"""Tests for bench/harness.py.

I use fake engines that just sleep, so I know what the right answer is.

Run: pytest tests/test_harness.py
"""

import csv
import time

import pytest
import torch

from bench import harness as h
from bench.workloads import Request


def make_request(num_tokens=5, id=0):
    return Request(id=id, prompt_ids=[1, 2, 3], max_new_tokens=num_tokens)


def instant_engine(request, on_token):
    for _ in range(request.max_new_tokens):
        on_token()


# --- percentile ---

@pytest.mark.parametrize("p, expected", [
    (0, 10), (25, 17.5), (50, 25), (99, 39.7), (100, 40),
])
def test_percentile(p, expected):
    values = [40, 10, 30, 20]
    assert h.percentile(values, p) == pytest.approx(expected)
    assert values == [40, 10, 30, 20]  # my list must not get reordered


def test_percentile_one_value():
    assert h.percentile([7], 99) == 7


# --- time_request ---

def test_time_request_measures_ttft_and_latency():
    def engine(request, on_token):
        time.sleep(0.05)
        on_token()
        for _ in range(request.max_new_tokens - 1):
            time.sleep(0.02)
            on_token()

    r = h.time_request(engine, make_request(5))
    assert r.output_tokens == 5
    assert 0.05 <= r.ttft_s < 0.10
    assert 0.13 <= r.latency_s < 0.25


def test_time_request_syncs_in_the_right_places(monkeypatch):
    # Each fake sync takes 0.05 s. The first is before the clock starts, so it
    # shouldn't count. The last is before the clock stops, so it should.
    calls = []

    def slow_sync():
        calls.append("sync")
        time.sleep(0.05)

    def engine(request, on_token):
        calls.append("engine")
        instant_engine(request, on_token)

    monkeypatch.setattr(h, "sync", slow_sync)
    r = h.time_request(engine, make_request())
    assert calls == ["sync", "engine", "sync"]
    assert 0.05 <= r.latency_s < 0.095


# --- summarize ---

def test_summarize():
    runs = [
        h.Run([h.RequestResult(11, 0.1, 1.1), h.RequestResult(1, 0.2, 0.2)], 2.0),
        h.Run([h.RequestResult(11, 0.3, 2.3), h.RequestResult(1, 0.4, 0.4)], 4.0),
        h.Run([h.RequestResult(11, 0.5, 3.5), h.RequestResult(1, 0.6, 0.6)], 1.0),
    ]
    s = h.summarize(runs)
    # 12 tokens per run: 12/2 = 6, 12/4 = 3, 12/1 = 12. The median is 6.
    assert s["output_tokens_per_s"] == pytest.approx(6)
    assert s["ttft_p50_ms"] == pytest.approx(350)
    assert s["latency_p50_ms"] == pytest.approx(850)
    # TPOTs: 100, 200 and 300 ms. The 1-token requests are skipped.
    assert s["tpot_p50_ms"] == pytest.approx(200)
    assert s["tpot_p99_ms"] == pytest.approx(298)


# --- run_benchmark ---

def test_run_benchmark_counts(monkeypatch):
    seen = []

    def engine(request, on_token):
        seen.append(request.id)
        instant_engine(request, on_token)

    workload = [make_request(id=i) for i in range(3)]
    s = h.run_benchmark(engine, workload, num_runs=4, warmup_requests=2)
    assert seen == [0, 1] + [0, 1, 2] * 4
    assert s["num_runs"] == 4
    assert "peak_memory_mib" in s
    assert "output_tokens_per_s" in s


def test_warmup_is_not_timed():
    calls = []

    def engine(request, on_token):
        calls.append(request.id)
        if len(calls) <= 2:
            time.sleep(0.2)  # slow only during warmup
        instant_engine(request, on_token)

    workload = [make_request(id=i) for i in range(2)]
    s = h.run_benchmark(engine, workload, num_runs=2, warmup_requests=2)
    assert s["latency_p99_ms"] < 100


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_peak_memory_is_reset_after_warmup():
    calls = []

    def engine(request, on_token):
        calls.append(request.id)
        mib = 256 if len(calls) == 1 else 16  # big only during warmup
        x = torch.empty(mib * 2**20, dtype=torch.uint8, device="cuda")
        instant_engine(request, on_token)
        del x

    before = torch.cuda.memory_allocated() / 2**20
    s = h.run_benchmark(engine, [make_request()], num_runs=2, warmup_requests=1)
    assert before + 16 <= s["peak_memory_mib"] < before + 64


# --- Plumbing ---

def test_run_once_rejects_missing_tokens():
    def lazy_engine(request, on_token):
        on_token()  # only 1 token, no matter how many were asked for

    with pytest.raises(RuntimeError, match="wanted 5 tokens, got 1"):
        h.run_once(lazy_engine, [make_request(5)])


def test_write_csv_adds_rows(tmp_path):
    path = tmp_path / "results" / "test.csv"
    h.write_csv(path, "first", {"speed": 1})
    h.write_csv(path, "second", {"speed": 2})
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert [r["name"] for r in rows] == ["first", "second"]
    assert [r["speed"] for r in rows] == ["1", "2"]
    assert rows[0]["git_hash"]
