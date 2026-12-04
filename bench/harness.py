# harness.py
#
# Times an engine on a workload and saves the numbers to a CSV file.
#
# An "engine" is any function I can call like this:
#     engine(request, on_token)
# It generates request.max_new_tokens tokens and calls on_token() each time one
# is ready. Hugging Face and my own engine both fit this shape, so the same
# code times both.
#
# What I measure:
#   TTFT     time to first token: how long until the first token shows up
#   TPOT     time per output token: the average wait for each token after that
#   latency  total time for one request
#   tokens/s how many tokens come out per second, over the whole workload
#
# Order of calls:
#   run_benchmark -> run_once -> time_request, then summarize -> write_csv

import csv
import statistics
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import torch


@dataclass
class RequestResult:
    output_tokens: int
    ttft_s: float
    latency_s: float


@dataclass
class Run:
    """One pass over the whole workload."""
    results: list[RequestResult]
    wall_s: float  # total time for the pass


# --- Small helpers ---

def sync():
    """Wait until the GPU has finished all its work."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def reset_peak_memory():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def peak_memory_mib():
    """Most GPU memory used by tensors since the last reset."""
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / 2**20


def git_hash():
    """Current commit, so I know which code made each result."""
    def git(*args):
        return subprocess.run(["git", *args], capture_output=True, text=True,
                              check=True).stdout.strip()
    commit = git("rev-parse", "--short", "HEAD")
    # "-dirty" = there were uncommitted changes. New result files don't count.
    changes = git("status", "--porcelain", "--", ":/", ":(top,exclude)results")
    return commit + ("-dirty" if changes else "")


# --- Measuring ---

def percentile(values, p):
    """The value that p percent of the list is at or below. p50 = the middle."""
    ordered = sorted(values)  # makes a copy, so the original isn't changed

    # Where the answer sits in the sorted list. It can land between two values:
    # p50 of [10, 20, 30, 40] is at position 1.5, halfway from 20 to 30.
    position = (p / 100) * (len(ordered) - 1)
    lower = int(position)  # int() drops the decimal part
    upper = min(lower + 1, len(ordered) - 1)  # don't go past the end
    fraction = position - lower

    # Start at the lower value and move part of the way to the upper one.
    return ordered[lower] + fraction * (ordered[upper] - ordered[lower])


def time_request(engine, request):
    """Run one request and return a RequestResult."""
    token_times = []

    # The engine calls this each time a token is ready.
    def on_token():
        token_times.append(time.perf_counter())

    sync()  # finish leftover GPU work so it doesn't count against this request
    start = time.perf_counter()
    engine(request, on_token)
    sync()  # wait for the GPU to really finish before I stop the clock
    end = time.perf_counter()

    # No tokens means there's no first token to time.
    if not token_times:
        raise RuntimeError(f"request {request.id}: engine made no tokens")

    return RequestResult(
        output_tokens=len(token_times),
        ttft_s=token_times[0] - start,
        latency_s=end - start,
    )


def summarize(runs):
    """Turn a list of Runs into one dict of numbers (times in ms)."""
    # One flat list with every request from every run.
    results = [r for run in runs for r in run.results]

    # Times are in seconds, so * 1000 turns them into ms.
    latencies = [r.latency_s * 1000 for r in results]
    ttfts = [r.ttft_s * 1000 for r in results]

    # Time after the first token, split over the tokens that came after it.
    # I skip 1-token requests because they would divide by 0.
    tpots = [(r.latency_s - r.ttft_s) * 1000 / (r.output_tokens - 1)
             for r in results if r.output_tokens > 1]

    # One speed per run. The median keeps one odd run from spoiling the result.
    speeds = [sum(r.output_tokens for r in run.results) / run.wall_s
              for run in runs]
    tokens_per_s = statistics.median(speeds)

    return {
        "output_tokens_per_s": tokens_per_s,
        "latency_p50_ms": percentile(latencies, 50),
        "latency_p99_ms": percentile(latencies, 99),
        "ttft_p50_ms": percentile(ttfts, 50),
        "ttft_p99_ms": percentile(ttfts, 99),
        "tpot_p50_ms": percentile(tpots, 50),
        "tpot_p99_ms": percentile(tpots, 99),
    }


def run_benchmark(engine, workload, num_runs=5, warmup_requests=2):
    """Warm up, time the workload num_runs times, return a dict of numbers."""
    # First runs are slow because things are still being set up, so I do a few
    # requests and throw the result away.
    run_once(engine, workload[:warmup_requests])

    # Forget the memory used in warmup. I only want the timed runs.
    reset_peak_memory()

    runs = [run_once(engine, workload) for _ in range(num_runs)]

    numbers = summarize(runs)
    numbers["peak_memory_mib"] = peak_memory_mib()
    numbers["num_runs"] = num_runs
    return numbers


# --- Plumbing ---

def run_once(engine, workload):
    """Send every request, one after another, and return a Run."""
    sync()
    start = time.perf_counter()
    results = []
    for request in workload:
        result = time_request(engine, request)
        # If an engine stops early, it did less work and the test isn't fair.
        if result.output_tokens != request.max_new_tokens:
            raise RuntimeError(
                f"request {request.id}: wanted {request.max_new_tokens} tokens, "
                f"got {result.output_tokens}")
        results.append(result)
    return Run(results, time.perf_counter() - start)


def write_csv(path, name, numbers):
    """Add one row to a CSV file, making the file if it doesn't exist."""
    row = {
        "name": name,
        "git_hash": git_hash(),
        "time": datetime.now().isoformat(timespec="seconds"),
        **numbers,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if is_new:
            writer.writeheader()
        writer.writerow(row)
