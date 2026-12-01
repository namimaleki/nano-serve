"""Phase 0: GPU sanity check and hardware ceilings.

Prints the environment, then measures the two numbers every later
benchmark is compared against:
  - matmul throughput (TFLOPS) in FP16 and BF16: the compute ceiling
  - copy bandwidth (GB/s): the memory ceiling (decode is bound by this)
It also shows why GPU timing needs torch.cuda.synchronize().

Run plugged in, OMEN Performance mode, background apps closed.
"""

import statistics
import sys
import time

import torch

WARMUP = 3   # untimed runs first: cuBLAS picks algorithms and allocates on the first calls
REPEATS = 5  # report the median of this many timed batches


def time_cuda(fn, iters):
    """Median milliseconds per call of fn, timed with CUDA events."""
    for _ in range(WARMUP):
        fn()
    torch.cuda.synchronize()

    times = []
    for _ in range(REPEATS):
        # Events are timestamps recorded by the GPU itself, in its own queue,
        # so they measure when the work actually ran, not when Python queued it.
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        end.synchronize()  # block the CPU until the GPU has reached `end`
        times.append(start.elapsed_time(end) / iters)
    return statistics.median(times)


def report_environment():
    props = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info()  # what's actually free right now, not the box spec
    print("Environment")
    print(f"  torch           {torch.__version__}")
    print(f"  CUDA (torch)    {torch.version.cuda}")
    print(f"  device          {props.name}")
    print(f"  capability      {props.major}.{props.minor}")
    print(f"  SMs             {props.multi_processor_count}")
    print(f"  VRAM total      {total / 2**30:.2f} GiB")
    print(f"  VRAM free       {free / 2**30:.2f} GiB")
    print(f"  BF16 supported  {torch.cuda.is_bf16_supported()}")


def matmul_tflops():
    print("\nMatmul throughput, N x N @ N x N (median TFLOPS)")
    print(f"  {'N':>6}  {'fp16':>7}  {'bf16':>7}")
    for n in (1024, 2048, 4096, 8192):
        flops = 2 * n**3  # each of the N*N outputs is N multiplies + N adds
        # Small matmuls finish in microseconds; batch enough of them that each
        # timed batch does ~4 TFLOP of work and the timer resolution doesn't matter.
        iters = max(10, round(4e12 / flops))
        row = []
        for dtype in (torch.float16, torch.bfloat16):
            a = torch.randn(n, n, device="cuda", dtype=dtype)
            b = torch.randn(n, n, device="cuda", dtype=dtype)
            ms = time_cuda(lambda: a @ b, iters)
            row.append(flops / (ms / 1e3) / 1e12)
            del a, b
        print(f"  {n:>6}  {row[0]:>7.1f}  {row[1]:>7.1f}")


def copy_bandwidth():
    # 512 MiB is far bigger than the L2 cache, so this measures real DRAM traffic.
    n_bytes = 512 * 2**20
    src = torch.empty(n_bytes, dtype=torch.uint8, device="cuda")
    dst = torch.empty_like(src)
    ms = time_cuda(lambda: dst.copy_(src), iters=20)
    # A copy reads every byte once and writes it once.
    gbps = 2 * n_bytes / (ms / 1e3) / 1e9
    print(f"\nCopy bandwidth (512 MiB, read + write): {gbps:.0f} GB/s")
    del src, dst


def sync_demo():
    """Same loop timed two ways, to show the GPU runs asynchronously."""
    n, iters = 4096, 50
    a = torch.randn(n, n, device="cuda", dtype=torch.float16)
    b = torch.randn(n, n, device="cuda", dtype=torch.float16)
    for _ in range(WARMUP):
        a @ b
    torch.cuda.synchronize()

    # Wrong: `a @ b` only queues a kernel and returns immediately, so this
    # measures how fast Python can enqueue work, not how fast the GPU does it.
    t0 = time.perf_counter()
    for _ in range(iters):
        a @ b
    no_sync = time.perf_counter() - t0
    torch.cuda.synchronize()  # let the queued work drain before the next measurement

    # Right: wait for the GPU to finish before stopping the timer.
    t0 = time.perf_counter()
    for _ in range(iters):
        a @ b
    torch.cuda.synchronize()
    with_sync = time.perf_counter() - t0

    flops = 2 * n**3 * iters
    print("\nWhy timing needs synchronize (fp16, N=4096, 50 matmuls)")
    print(f"  no sync:   {no_sync * 1e3:8.2f} ms  -> {flops / no_sync / 1e12:8.1f} TFLOPS (impossible)")
    print(f"  with sync: {with_sync * 1e3:8.2f} ms  -> {flops / with_sync / 1e12:8.1f} TFLOPS (real)")


def main():
    if not torch.cuda.is_available():
        sys.exit("CUDA is not available: check nvidia-smi and that torch is a CUDA build")
    report_environment()
    matmul_tflops()
    copy_bandwidth()
    sync_demo()


if __name__ == "__main__":
    main()
