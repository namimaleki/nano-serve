# nano-serve learning notes

Beginner notes, added as the project moves along. Each section explains what we did and the ideas behind it.
These are *concept* notes. `docs/log.md` is your own dev log (what you tried, your numbers, what surprised you).

---

## Phase 0, part 1: the setup

### Linux

An **operating system** is the base software that runs a computer: it manages files, memory and programs. Windows and macOS are operating systems; so is **Linux**.

Why this project uses Linux:
- Almost every server, GPU cluster and ML tool runs on Linux. Tools like Triton, vLLM and NVIDIA's profilers support Linux first (some *only* Linux).
- Compilers and build tools (gcc, cmake, ninja) are native there.
- What you learn transfers directly to real ML infrastructure jobs.

**Ubuntu** is a *distribution* of Linux: Linux plus a bundle of tools and a package manager. Yours is Ubuntu 26.04 (released April 2026; "LTS" = long-term support).

Things you'll use constantly:

| Thing | What it is |
|---|---|
| **Terminal / shell** | A text window where you type commands. Your shell is **bash**. |
| `~` | Your home folder, `/home/namim`. `~/nano-serve` = `/home/namim/nano-serve`. |
| `/` | The root of the whole filesystem. Linux has no `C:\`; everything hangs off `/`. |
| `apt` | Ubuntu's package manager: installs software from Ubuntu's (or NVIDIA's) servers. Like an app store you drive with commands. |
| `sudo` | "Run this as administrator." Needed for installing system software. Asks for your Linux password. |
| `cd`, `ls`, `mkdir` | Change folder, list files, make a folder. |

### WSL (Windows Subsystem for Linux)

WSL runs a real Linux system *inside* Windows, in a lightweight virtual machine. You get both: Windows for everyday use, Linux for development.

Two filesystems exist side by side:
- **Linux files**: `~/nano-serve` lives here. Fast for Linux tools.
- **Windows files** are visible from Linux under `/mnt/c/...` (that's your `C:` drive). Linux tools reading through `/mnt/c` are slow, which is why the code lives in `~/nano-serve` and not on OneDrive.

**How the GPU gets into Linux:** you installed the NVIDIA driver once, on Windows. WSL shares that driver into Linux (the files in `/usr/lib/wsl/lib/`, like `libcuda.so`). That's why you must **never** install a Linux NVIDIA driver inside WSL: it would replace the shared one and break GPU access.

### Other setup terms

- **Package**: a bundle of software you install. `apt` installs system packages; `pip` installs Python packages.
- **venv (virtual environment)**: a private folder of Python packages for one project (`~/nano-serve/.venv`). Keeps this project's torch version from clashing with anything else. `source .venv/bin/activate` turns it on; you see `(.venv)` in the prompt.
- **PATH**: a list of folders the shell searches when you type a command. `nvcc` wasn't found at first because `/usr/local/cuda/bin` wasn't on PATH (and wasn't installed yet).
- **`~/.bashrc`**: a script bash runs every time a terminal opens. Putting `export PATH=...` there makes the setting permanent instead of lasting one terminal.
- **Compiler**: turns source code (C++, CUDA) into machine code the CPU or GPU can run. `gcc`/`g++` compile C/C++; `nvcc` compiles CUDA.
- **git**: version control. Saves snapshots ("commits") of your project so you can see what changed and go back.

---

## GPUs and CUDA

### CPU vs GPU

- A **CPU** has a few very capable cores (your i7 shows 24 threads). Great at complicated, step-by-step logic.
- A **GPU** has thousands of simple cores, grouped into **SMs** (streaming multiprocessors; your 4070 has 36). Each core is weak, but together they do the *same* math on huge amounts of data at once.

An LLM is mostly **matrix multiplication**: millions of multiply-and-add operations that don't depend on each other. That's exactly the work a GPU is built for.

**VRAM** is the GPU's own memory (8 GB on yours), separate from your normal RAM. Data must be copied into VRAM before the GPU can use it. In PyTorch, `device="cuda"` means "put this tensor in VRAM."

### CUDA

**CUDA** is NVIDIA's platform for programming their GPUs. It's several layers:

| Layer | What it does | Where yours comes from |
|---|---|---|
| **Driver** | Talks to the GPU hardware | Windows NVIDIA driver (610.91), shared into WSL |
| **Runtime + libraries** | Launch work on the GPU; ready-made fast kernels (cuBLAS for matmul, etc.) | Bundled inside PyTorch's pip install |
| **Toolkit (`nvcc`)** | Compiler so *you* can write your own GPU code | `cuda-toolkit-13-2` from NVIDIA's apt repo |

A **kernel** is a function that runs on the GPU, executed by thousands of threads in parallel. When you write `a @ b` on CUDA tensors, PyTorch launches a cuBLAS kernel for you. Later (M7) you'll write your own kernels.

**Why versions must match:** PyTorch was built with CUDA 13.2. When you compile your own CUDA code against PyTorch, your `nvcc` must be the same version or the build breaks. That's why we installed toolkit 13.2 and skipped Ubuntu's own 12.4 package.

### Number formats (dtypes)

A number on a computer takes a fixed number of bits:
- **FP32** (32 bits): the normal "float." Precise, but uses more memory and is slower.
- **FP16** (16 bits): half the memory, much faster on GPUs, but a small range (very large/small values overflow).
- **BF16** (16 bits): same memory as FP16, but keeps FP32's *range* with less *precision*. The standard for LLMs. Your model runs in BF16.

GPUs have special hardware, **tensor cores**, that do FP16/BF16 matmuls far faster than FP32.

### Throughput units

- **FLOP**: one floating-point operation (one multiply or one add).
- **TFLOPS**: trillion FLOPs per second. Measures *compute* speed.
- **GB/s**: gigabytes per second moved to/from memory. Measures *memory bandwidth*.

---

## check_gpu.py: what it does

Goal: measure the **two ceilings** of your GPU, the fastest it can possibly compute and the fastest it can move memory. Every later benchmark gets compared to these.

### `report_environment()`
Prints versions and hardware facts: torch and CUDA versions, GPU name, compute capability (8.9 = the "Ada" architecture generation), number of SMs, and free VRAM. **Free VRAM (6.89 GiB) is your real budget**, not the 8 GB on the box: Windows and the display already use some.

### `time_cuda(fn, iters)`: how to time GPU work correctly
1. **Warmup**: run the function a few times untimed. First calls pay one-time costs (cuBLAS choosing an algorithm, memory allocation).
2. **CUDA events**: timestamps recorded *by the GPU*, in its own work queue, so they mark when the work actually ran.
3. **`synchronize()`**: makes the CPU wait until the GPU has caught up. Without it you read the timer too early.
4. **Median of 5**: one run can be thrown off by something else on the computer; the median ignores outliers.

### `matmul_tflops()`: compute ceiling
Multiplies two N×N matrices. Each output cell is a row times a column: N multiplies + N adds ≈ 2N operations. There are N×N cells, so one matmul ≈ **2·N³ FLOPs**. Divide by the time → TFLOPS.

Small matrices (N=1024) finish in microseconds, so the loop runs them many times to get a measurable duration.

### `copy_bandwidth()`: memory ceiling
Copies 512 MB from one VRAM buffer to another. Every byte is read once and written once, so bytes moved = 2 × 512 MB. 512 MB is far bigger than the GPU's **L2 cache** (a small, fast memory near the cores), so this measures real VRAM speed.

### `sync_demo()`: why timing needs synchronize
**The GPU runs asynchronously.** When Python runs `a @ b`, it doesn't wait for the answer: it drops the job in the GPU's queue and moves on immediately. Like ordering at a restaurant: placing the order is instant, the food arrives later.

Timing without `synchronize` measures how fast you *ordered*, not how fast the kitchen *cooked*.

### Your results (first run, Nov 28, 2026)

| Measurement | Value | Meaning |
|---|---|---|
| Matmul FP16 / BF16 (N=8192) | 36.6 / 37.9 TFLOPS | Compute ceiling |
| Copy bandwidth | 225 GB/s | Memory ceiling (~88% of the card's ~256 GB/s spec) |
| Sync demo | 9491 vs 38.7 TFLOPS | Without sync the number is nonsense |

TFLOPS grows with N (31.8 → 36.6) because small matmuls don't give all 36 SMs enough work.

### Why these two numbers matter: the key insight of this whole project

Generating **one token** with Qwen2.5-0.5B (batch size 1) means reading all of the model's weights from VRAM, about **1 GB**, and doing about **1 GFLOP** of math (2 FLOPs per parameter × ~0.5 billion parameters).

- Memory limit: 225 GB/s ÷ 1 GB per token ≈ **~225 tokens/s at most**
- Compute limit: 37 TFLOPS ÷ 1 GFLOP per token ≈ **~37,000 tokens/s**

Memory is ~150× more limiting. Generating one token at a time is **memory-bound**: the GPU's cores sit mostly idle, waiting for weights to arrive.

The fix: serve many users at once (**batching**). The weights are read once and used for every request in the batch, so you get more tokens per byte read. Batching (M4), continuous batching (M5) and the paged KV cache (M6) all exist to do this well.

---

## Phase 0, part 2: your first CUDA extension

**Goal:** write a tiny GPU function in CUDA C++ (add two tensors), compile it, and call it from Python. The math is trivial on purpose. What you're really testing is the *toolchain*: compiler, CUDA, PyTorch and Python all working together. Later milestones (the C++ scheduler in M5, the block allocator in M6, the kernels in M7) all depend on this working, so you want to find problems now, in week 1.

Pre-check (Nov 28): a throwaway version of this built in ~31 s with **GCC 15.2 + nvcc 13.2 + Python 3.14** and no warnings, so the "new GCC" worry is gone. You don't need gcc-14.

### Interpreted vs compiled

- **Python is interpreted**: a program (the Python interpreter) reads your `.py` file and runs it line by line. Easy, but slow for heavy loops.
- **C++ and CUDA are compiled**: a compiler translates your source code into machine code *ahead of time*. You build once, then it runs at full hardware speed.

Most fast Python libraries (PyTorch, NumPy) are really C++/CUDA underneath, with a thin Python layer on top. You're about to build the same kind of thing, just tiny.

### How a C++ program gets built

1. **Compile**: each source file (`.cpp`, `.cu`) is turned into an *object file* (`.o`) of machine code. `g++` compiles `.cpp`; `nvcc` compiles `.cu` (it splits off the GPU part, compiles it for the GPU, and hands the CPU part to `g++`).
2. **Link**: the object files plus libraries (PyTorch's, CUDA's) are joined into one output file.
3. The output here is a **shared library** (`.so` on Linux, like a `.dll` on Windows): a file of compiled code another program loads at runtime. Python can import a specially built `.so` as if it were a module. That's a **Python extension module**.

Other C++ basics you'll see:
- `#include <...>`: pulls in a **header file**, which *declares* functions and types defined elsewhere (like importing in Python).
- **Declaration vs definition**: a declaration says "this function exists, with these inputs and outputs." The definition is the actual body. `bindings.cpp` only needs the declaration of `add`; its body lives in the `.cu` file. The linker connects them.
- Types are explicit: `float` (FP32 number), `int`, `int64_t` (a 64-bit integer), `float*` (a **pointer**: the memory address where floats are stored).

### The pieces of a PyTorch extension

| File | Job |
|---|---|
| `csrc/add_kernel.cu` | The GPU kernel, plus a C++ "launcher" function that checks inputs, allocates the output and starts the kernel |
| `csrc/bindings.cpp` | Uses **pybind11** to expose the C++ function to Python under a name |
| `setup.py` | Build recipe: which files, what module name. PyTorch's `CUDAExtension` fills in all the compiler flags, include paths and libraries for you |
| `nanoserve/__init__.py` | Empty file that makes `nanoserve/` a Python **package** (a folder you can import from) |
| `tests/test_ext.py` | Checks your result matches PyTorch's own `a + b` |

**pybind11** is a C++ library that generates the glue between C++ and Python: converting Python objects to C++ types and back. PyTorch bundles it, and `torch::Tensor` converts automatically, so a Python tensor goes in and a Python tensor comes out.

### Anatomy of a CUDA kernel

A **kernel** is a function marked `__global__`. The CPU launches it, and the GPU runs it **once per thread**, with thousands of threads at the same time. Every thread runs the *same code*, so each thread needs to figure out which piece of data is *its* job.

Threads are organized in two levels:
- A **block** is a group of threads (here 256). A block runs on one SM.
- The **grid** is all the blocks for one launch.

Built-in variables each thread can read:
- `threadIdx.x`: my position inside my block (0 to 255)
- `blockIdx.x`: which block I'm in
- `blockDim.x`: threads per block (256)

So each thread's global index is:

```
i = blockIdx.x * blockDim.x + threadIdx.x

block 0: threads 0..255     -> i = 0..255
block 1: threads 0..255     -> i = 256..511
block 2: threads 0..255     -> i = 512..767
```

Thread `i` computes `out[i] = a[i] + b[i]`.

**The bounds check.** Blocks come in whole units of 256. For 1000 elements you need `ceil(1000 / 256)` = 4 blocks = 1024 threads, so 24 threads have no element. Without `if (i < n)` they'd write past the end of the array: a memory bug that may crash, or worse, silently corrupt other data. The block count formula `(n + 255) / 256` is integer division that rounds up.

**The launch syntax** `add_kernel<<<blocks, threads>>>(...)` is CUDA's special syntax: "run this kernel with this many blocks of this many threads." Like `a @ b` in Python, the launch is **asynchronous**: it queues the work and returns immediately.

**Why 256 threads per block?** The GPU schedules threads in groups of 32 called **warps**, so block sizes should be multiples of 32. 128 to 256 is a common, safe default. You'll tune this in M7.

### What the launcher function does

Before launching, the C++ launcher should:
1. **Check inputs** (`TORCH_CHECK`): on the GPU, same shape, float32. A clear Python error is much better than a mystery crash.
2. **Make inputs contiguous**: a tensor can be a "view" with gaps or a strange element order (like a transpose). `.contiguous()` guarantees element `i` sits at position `i` in memory, which the kernel assumes.
3. **Allocate the output** with `torch::empty_like(a)`: same shape, dtype and device, contents uninitialized (the kernel fills every element).
4. **Pass raw pointers**: `a.data_ptr<float>()` is the VRAM address where the tensor's numbers start. Kernels work on raw memory, not Tensor objects.
5. **Check the launch** with `C10_CUDA_KERNEL_LAUNCH_CHECK()` (from `<c10/cuda/CUDAException.h>`) so a bad launch raises an error right away instead of failing silently.

### Building it

- `TORCH_CUDA_ARCH_LIST=8.9` tells nvcc to compile only for your GPU's architecture. That builds faster than compiling for every GPU generation.
- `python setup.py build_ext --inplace` compiles everything and drops the `.so` into `nanoserve/`, so `from nanoserve import _core` works from the project folder.
- **ninja** runs the compile steps in parallel and only rebuilds files that changed.
- The `.so` filename (like `_core.cpython-314-x86_64-linux-gnu.so`) encodes the Python version and platform it was built for. Your `.gitignore` excludes it because build outputs don't belong in git: anyone can rebuild them from source.

**Reading compiler errors:** always read the *first* error. Later errors are often side effects of the first one. Example from the pre-check: `identifier "C10_CUDA_KERNEL_LAUNCH_CHECK" is undefined` meant a header was missing an `#include`.

### Testing it

Compare against PyTorch: `torch.testing.assert_close(_core.add(a, b), a + b)`. Test sizes that are **not multiples of 256** (1, 255, 257, a big odd number). Those exercise the bounds check and the round-up block count, which is exactly where off-by-one bugs live.

### Your results (Dec 1, 2026)

- **Build:** 36 s, no warnings. Output: `nanoserve/_core.cpython-314-x86_64-linux-gnu.so`.
- **Smoke test:** `_core.add(ones(3), ones(3))` → `tensor([2., 2., 2.], device='cuda:0')`.
- **Tests:** 11/11 passed in about 1.5 s.

**Why the build takes 36 s for 100 lines:** almost all of that time is the compiler reading PyTorch's headers. `#include <torch/extension.h>` pulls in hundreds of thousands of lines of C++, and nvcc has to process them for the `.cu` file. Your own code is a tiny fraction. That's why ninja's "only rebuild what changed" matters: as `csrc/` grows, editing one file only recompiles that file.

### Things in the code that the earlier notes didn't cover

**The empty-tensor case (`n == 0`).** With 0 elements, `(0 + 255) / 256 = 0` blocks, and launching a kernel with 0 blocks is a CUDA *error*, not a no-op. So the launcher returns early. The `test_add_matches_torch[0]` test covers this. It's a good example of the bugs that edge-case tests catch.

**Streams.** A **stream** is a queue of GPU work. Everything in one stream runs in order, while separate streams can run at the same time. PyTorch puts its ops on the "current stream". The launcher gets that stream with `at::cuda::getCurrentCUDAStream()` and launches the kernel on it (the 4th thing inside `<<< >>>`). That way the kernel always runs after the PyTorch op that produced `a` and `b`, and before anything that reads `out`. It makes no difference today, but in M8 you'll use several streams to overlap work. A kernel on the wrong stream is then a race condition: it can read data before it's finished being written.

**Why returning `out` right after an async launch is safe.** When `add()` returns, the GPU may not have finished adding. That's fine: anything that reads `out` later (printing it, `a + b`, `assert_close`) is queued on the same stream, so it waits its turn. Printing a tensor copies it to the CPU, and that copy waits for the GPU. This is the same async idea as in `check_gpu.py`'s `sync_demo()`.

**`TORCH_EXTENSION_NAME`.** In `bindings.cpp`, `PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)` names the module. `setup.py` says `nanoserve._core`, and PyTorch's build passes `_core` to the compiler as that name. It has to match the `.so` filename, or Python says `dynamic module does not define module export function`.

**`.contiguous()` in action.** `x.t()` (transpose) doesn't move any data. It just changes the *strides*: how far to jump in memory to reach the next row or column. Our kernel assumes element `i` is at `start + i`, which isn't true for a transposed view.

**Correction (Dec 3):** the first version of `test_add_non_contiguous` couldn't catch a missing `.contiguous()`. It transposed both `a` and `b`, so their numbers were out of order in the same way. The kernel still paired up the right numbers, and all 11 tests passed with `.contiguous()` deleted. Now only `a` is transposed, so the orders don't match and the test fails if `.contiguous()` is missing. **Lesson:** to trust a test, break the code on purpose and check that the test fails.

**`pytest.ini`.** Plain `pytest` adds `tests/` to Python's import path, but not the project folder, so `import nanoserve` would fail. `pythonpath = .` fixes that. (`python -m pytest` adds the current folder automatically, which is why some guides use it.)

**`TORCH_CHECK` errors become Python `RuntimeError`s.** PyTorch catches the C++ exception at the pybind11 boundary and re-raises it in Python. The `test_rejects_*` tests check this with `pytest.raises(RuntimeError, match="...")`.

### Exercise: add `scale(x, k)` without looking

Close `add_kernel.cu`, then:
1. Write `csrc/scale_kernel.cu` with a kernel that computes `out[i] = x[i] * k`, where `k` is a `float` argument, plus a launcher with input checks.
2. Declare it in `bindings.cpp` and add an `m.def("scale", ...)` line.
3. Add the new file to `sources` in `setup.py`.
4. Write `tests/test_scale.py` using the same sizes as the add test.
5. Rebuild and run `pytest`.

If you get stuck, note *where* (which step, which error) before looking. That's the gap to study.

Bonus: what happens if you change `threads` to 2048? (Hint: the max is 1024 threads per block. Which line catches it?)

---

## Phase 0, part 3: measuring speed

**Goal:** build a fair speed test. `bench/workloads.py` makes the requests. `bench/harness.py` times them.

### What an engine does with a request

A **token** is a small piece of text, often a word or part of a word. The model sees each token as a number, called its id.

A request has two parts: a prompt (a list of token ids) and how many new tokens to make. The engine reads the whole prompt first, then makes new tokens one at a time.

### The workload

- **Same requests every time.** If the requests changed between tests, I couldn't tell whether a speedup came from my code or from easier requests.
- **Seed.** A computer's "random" numbers come from a formula. The seed is its starting point, so the same seed gives the same numbers.
- **My own generator.** `random.Random(seed)` makes a private generator. The shared one can be moved forward by any other code, which would change my numbers.
- **More short requests than long ones.** I pick lengths on a log scale. This makes 32 to 64 as likely as 512 to 1024, because both are a doubling. Prompt lengths end up with a middle value near 181. Without the log it would be about 528.

### The four numbers

| Name | What it tells me | What the user feels |
|---|---|---|
| TTFT (time to first token) | How long until the first token | "Is it working?" |
| TPOT (time per output token) | Average wait for each token after the first | How fast the text appears |
| Latency | Total time for one request | How long until it's done |
| Tokens/s | Tokens made per second, over the whole workload | How much work the GPU gets done |

Example: the first token comes at 0.1 s and the 11th and last at 1.1 s. TTFT = 0.1 s and latency = 1.1 s. TPOT = (1.1 - 0.1) / 10 = 0.1 s. I divide by 10, not 11, because there are 10 gaps after the first token.

### p50 and p99

- **p50** is the middle value: half the requests were faster.
- **p99** is the slow end: 99% of requests were at least this fast.

An average can hide problems. If 98 requests take 1 s and 2 take 30 s, the average is about 1.6 s, which looks fine. p99 is 30 s, so it shows the problem.

p99 needs lots of requests. With only 20, it's nearly the same as the slowest one.

### How to time fairly

- **Wait for the GPU** (`sync()`). Python hands work to the GPU and moves on. If I stop the clock without waiting, I only time the handing over.
- **Sync before starting too.** Otherwise leftover work from the last request counts against this one.
- **Warm up.** The first runs are slow because things are being set up, so I throw them away.
- **Run it several times and use the median.** One odd run can't spoil a median.
- **Check the token count.** An engine that stops early did less work, so it looks faster than it is.

### Callbacks

`on_token` is a **callback**: a function I hand to another function, for it to call later. The engine calls it each time a token is ready, and mine writes down the time. The harness doesn't need to know how the engine works, so it can time Hugging Face and my own engine.

---

## Phase 0, part 4: looking inside Hugging Face

**Goal:** use Nsight Systems to see what the GPU does while Hugging Face makes text. Nsight records when each GPU job (kernel) started and ended. The script is `bench/trace_hf.py`.

### Two stages

- **Prefill:** read the whole prompt at once and make the first token.
- **Decode:** make one more token. This repeats until the answer is done.

### What I found (Dec 3, 2026; prompt of 512 tokens, 32 new tokens)

| | Prefill | One decode step (median) |
|---|---|---|
| Total time | 30.0 ms | 25.5 ms |
| GPU busy | 17.2 ms (57%) | 6.2 ms (24%) |
| Kernels launched | 1,002 | 1,017 |

**In decode, the GPU sits idle about three quarters of the time.** Most kernels are tiny (the middle one takes 1.5 millionths of a second). Python can't launch them fast enough, so the GPU keeps waiting for work.

Recording slows things down a little. Without it, a decode step took about 21.6 ms in a short trial, so the GPU was probably busy closer to 29% of the time.

### Where the GPU time goes in decode

- **57%: 168 matrix multiplies.** That's 24 layers x 7 each: 4 in attention (Q, K, V, output) and 3 in the MLP.
- **18%: 1 big kernel.** It's most likely the last step, which scores all 151,936 possible next tokens.
- **14%: about 645 small elementwise kernels** (adds, multiplies and similar). They're over 60% of the launches but only 14% of the GPU time.
- **3%: 97 kernels that join tensors.** At least 48 look like the KV cache being copied to a bigger tensor every step (24 layers x keys and values). My M3 cache sets aside the space up front, so it won't need them.

### How fast could it go?

To make one token, the GPU must read all the weights once: about 0.99 GB. At 225 GB/s (from `check_gpu.py`) that takes about 4.4 ms, or at most about 228 tokens/s for one request. Hugging Face got 47 in the short trial. So there's a lot of room to improve.

### What this means for my engine

- **Launch fewer kernels.** Fusing small steps into one kernel helps (M7 and the compiler track).
- **Batch requests.** Launching a kernel costs the CPU about the same for 1 request or 32, so batching shares that cost (M4).
- **Set aside the KV cache up front** (M3).

---

## Phase 0, part 5: the baseline

**Goal:** get the numbers my own engine has to beat. I timed Hugging Face on 20 requests, one at a time, and ran the whole set 5 times.

### Results (Dec 3, 2026)

| | Typical (p50) | Slow end (p99) |
|---|---|---|
| Time to first token | 20.1 ms | 40.4 ms |
| Time per token after that | 18.3 ms | 24.8 ms |
| Total time for a request | 2.6 s | 9.5 s |

- **Speed:** 51.9 tokens per second
- **Commit:** `86b1dcf`
- **Most GPU memory used:** 997 MiB

### What the numbers mean

- **There's a lot of room to improve.** 51.9 is about 23% of the 228 tokens/s limit from part 4.
- **The first token comes quickly. Most of the wait is for the rest.** So speeding up decode helps most when there's one request at a time.
- **The 9.5 s at the slow end mostly comes from long answers.** Each token takes about 18 ms, so an answer with 500 tokens takes about 9 s.
- **Memory is almost all weights.** They take about 943 MiB of the 997. One request needs very little extra, so there's plenty of space for batching later.

### Small differences are just noise

I ran the same test twice. My first run wasn't committed, so I deleted its result and ran it again.

| | First run | Second run | Change |
|---|---|---|---|
| Tokens per second | 54.5 | 51.9 | 4.7% slower |
| Time per token (p50) | 18.07 ms | 18.26 ms | 1.0% slower |
| Time to first token (p99) | 34.7 ms | 40.4 ms | 16% slower |

The engine didn't change, so these differences are noise: the laptop's heat, other programs and so on.

- **I shouldn't trust a speedup under about 5%** from a single run.
- **p99 jumps around more than p50**, because it depends on just a few slow requests.
- Epic Games Launcher and OMEN Command Center were open during the second run. My plan says to close them, so I'll do that next time.

---

## M1, part 1: settings and RMSNorm

**Goal of M1:** build the Qwen2 transformer myself and get the same answers as Hugging Face.

### The big picture

1. Text is cut into tokens. Each token becomes a list of 896 numbers.
2. The lists go through 24 layers. Each layer has the same parts, but its own weights.
3. At the end, the model gives a score to every token that could come next.

**Weights** are the numbers the model learned in training. Qwen2.5-0.5B has about 494 million. Each takes 2 bytes, so that's 0.99 GB.

### The settings (`nanoserve/model/config.py`)

| Setting | Value | Meaning |
|---|---|---|
| Layers | 24 | How many times the same set of parts repeats |
| Hidden size | 896 | How many numbers describe each token |
| Query heads | 14 | Attention is split into 14 heads that work side by side |
| Key/value heads | 2 | Shared by the 14 query heads, to save memory |
| Head dim | 64 | Numbers per head (896 / 14) |
| MLP size | 4,864 | How wide the MLP gets in the middle |
| Vocab size | 151,936 | How many tokens the model can score |

I checked these against the shapes of the real weights, not just the settings file.

### RMSNorm (`nanoserve/model/rms_norm.py`)

**The problem:** numbers go through 24 layers. If each layer made them twice as big, they'd end up about 17 million times bigger (2^24).

**The fix:** before each main part of a layer, scale every token back to a normal size.

**RMS** (root mean square) measures how big a list of numbers is:
1. Square each number.
2. Take the mean.
3. Take the square root.

Example with [3, 4]:
- The squares are 9 and 16, and their mean is 12.5.
- The square root of 12.5 is 3.54, so RMS = 3.54.
- Dividing by it gives [0.85, 1.13].

[300, 400] gives the same answer. The size is gone, but the pattern stays.

**What goes in and out:** `x` is the tokens partway through the model. Each one is a list of 896 numbers that hold what the model knows about that token so far. `out` is the same tokens, rescaled.

**Where it's used:** twice in each layer (before attention and before the MLP), and once after the last layer. That's 24 x 2 + 1 = 49 times each time the model runs.

Inside one layer:

```
x = x + attention(RMSNorm(x))
x = x + mlp(RMSNorm(x))
```

The `x +` is called a **residual connection**. It keeps the original `x` and adds the new information to it. Only the copy going into attention or the MLP is rescaled.

**Why I write my own:** Qwen's weights were trained with RMSNorm, so I need the same math to get the same answers. In M7 I'll replace it with one fast GPU kernel, and use this version to check it.

**The learned weight:** after dividing, each of the 896 positions is multiplied by its own learned number. The model uses this to make some positions matter more.

**eps** is a tiny number (0.000001) added before the square root. It stops a token of all zeros from dividing by 0.

**Why use float32 inside:** squaring makes numbers much bigger. float16 only goes up to 65,504, and 300 x 300 = 90,000 doesn't fit. So I change to float32, do the math, and change back.

### Python and PyTorch I need here

- **`nn.Module`:** the base class for a piece of a model. `__init__` makes its weights, and `forward` does the math.
- **`nn.Parameter`:** marks a tensor as a learned weight, so PyTorch keeps track of it.
- **Shape `[batch, tokens, size]`:** how many prompts, how many tokens in each, and how many numbers per token.
- **`mean(-1, keepdim=True)`:** `-1` means the last dimension, so each token gets its own mean. `keepdim=True` keeps that dimension with length 1. Without it, the shapes wouldn't line up for the division.

---

## M1, part 2: RoPE

**The problem:** attention compares every token with the tokens before it, but on its own it can't tell what order they're in. "Dog bites man" and "man bites dog" would look the same.

**The fix:** RoPE (rotary position embedding) rotates each token's numbers by an angle that depends on where the token is. Token 0 isn't rotated, token 1 a little, token 2 a bit more, and so on.

### What goes in and out

- `positions`: where each token is in the text (0, 1, 2, ...). Shape `[batch, tokens]`.
- `x`: the queries or keys, 64 numbers per attention head. Shape `[batch, heads, tokens, 64]`.
- Out: the same numbers, rotated. Same shape.

(Queries and keys are explained properly with attention, next. For now: they're the numbers attention uses to score how much each token should look at each other token.)

### How the rotation works

1. The 64 numbers are used as **32 pairs**: number 0 with number 32, 1 with 33, and so on.
2. Each pair is a point on a flat plane, like (x, y) on a graph.
3. Each pair turns by `angle = position x speed`.
4. Each pair has its own **speed**. The first turns 1 radian per position, and the last only 0.0000015.

Like the hands of a clock: the fast hands tell nearby tokens apart, and the slow ones tell far-apart tokens apart.

Turning a point (a, b) by an angle gives:

```
new a = a * cos(angle) - b * sin(angle)
new b = b * cos(angle) + a * sin(angle)
```

`rotate_half` turns (a, b) into (-b, a), so `x * cos + rotate_half(x) * sin` does both lines for all 32 pairs at once.

### Why rotating works so well

Attention scores a query against a key by multiplying them together and adding up the results (a **dot product**). If the query is turned by its position and the key by its position, the score only depends on **how far apart they are**. A word 3 tokens back scores the same at the start of the text as 200 tokens in. `test_only_the_distance_between_tokens_matters` checks exactly this.

Rotating also never changes the length of a pair, so RoPE adds position without making numbers bigger or smaller.

### Details that matter

- **Which numbers are paired.** The original RoPE paper pairs neighbours (0 with 1, 2 with 3). Qwen's weights were trained pairing 0 with 32. Pairing them any other way gives wrong answers, even though the math still "works".
- **Angles in float32.** bfloat16 has so few digits that it stores 1001 as 1000. Positions go up to 32,768, so the angles must be worked out in float32.
- **Worked out once.** The angles only depend on positions, so cos and sin are worked out once per model run and shared by all 24 layers.
- **Only queries and keys.** The values (the information that gets passed along) aren't rotated.

### Results

My code gives exactly the same answers as Hugging Face's, digit for digit, on CPU and GPU, in float32 and bfloat16.

---

## M1, part 3: attention

**What it does:** attention is how tokens share information. Each token looks back at the tokens before it (and at itself), decides which ones matter, and takes a mix of their information. This is how the word "it" can pick up what "it" refers to.

### Query, key and value

Each token makes three lists of numbers:

| Name | Meaning | Library analogy |
|---|---|---|
| Query | What this token is looking for | What you type into the search box |
| Key | What this token has, so others can find it | The title on each book |
| Value | The information this token passes on | What's inside the book |

1. **Score:** for each pair of tokens, multiply the query by the key and add it all up (a dot product). A high score means "this token is useful to me".
2. **Weights:** softmax turns each token's scores into weights that add up to 1.
3. **Mix:** each token's output is the values, mixed by those weights.

### The steps in `attention.py`

| Step | What happens | Shape afterwards |
|---|---|---|
| 1 | Make q, k, v and split into heads | q: `[batch, 14, tokens, 64]`, k and v: `[batch, 2, tokens, 64]` |
| 2 | Rotate q and k with RoPE | same |
| 3 | Copy each k/v head 7 times (GQA) | k and v: `[batch, 14, tokens, 64]` |
| 4 | Score every query against every key, divide by 8 | `[batch, 14, tokens, tokens]` |
| 5 | Hide the future (causal mask) | same |
| 6 | Softmax into weights | same |
| 7 | Mix the values | `[batch, 14, tokens, 64]` |
| 8 | Join the heads, then `o_proj` | `[batch, tokens, 896]` |

### Heads

The work is done 14 times side by side. Each **head** has its own 64 numbers, so different heads can look for different things, like one for grammar and one for names. `o_proj` mixes the heads' results back together.

### GQA (grouped-query attention)

Qwen has 14 query heads but only 2 key/value heads. Each group of 7 query heads shares one key/value head. Keys and values are 7 times smaller, which matters for the KV cache in M3. That's where the keys and values are saved, and on an 8 GB GPU memory runs out fast.

`repeat_interleave` makes the copies in the right order: query heads 0-6 use key/value head 0, and 7-13 use head 1. `repeat` would give 0,1,0,1,... which is wrong.

### Why divide by 8

Each score adds up 64 products, so scores can get big. Big scores make softmax put almost all the weight on one token. Dividing by sqrt(64) = 8 keeps them in a good range.

### The causal mask

When the model writes text, later tokens don't exist yet. So token i may only look at tokens 0 to i. Scores for later tokens are set to -infinity, and softmax turns those into weights of exactly 0.

A side effect: token 0 can only look at itself, so its output is just its own value. `test_first_token_only_sees_itself` checks this.

### Shape tricks

- **`view`** changes how numbers are grouped without moving them: `[batch, tokens, 896]` becomes `[batch, tokens, 14, 64]`.
- **`transpose(1, 2)`** swaps two dimensions, so heads come before tokens. Then each head is its own `[tokens, 64]` block for matrix math.
- **`@`** is matrix multiply. On 4-dimensional tensors, it does one matrix multiply per (batch, head) pair.

### Results

My attention gives exactly the same answers as Hugging Face's plain ("eager") version, digit for digit, on CPU and GPU, in float32 and bfloat16.

**What the tests can't catch:** doing softmax in bfloat16 instead of float32. The answers are only slightly less accurate, so they stay within the test's tolerance. Small mistakes like this can add up over 24 layers, which is why M1 ends with a test of the whole model.

---

## Glossary

| Term | Meaning |
|---|---|
| Async execution | CPU queues GPU work and continues without waiting |
| Bandwidth | How many bytes per second memory can move |
| BF16 | 16-bit float with FP32's range; standard for LLMs |
| Block | A group of GPU threads (e.g. 256) that runs on one SM |
| Compiler | Translates source code into machine code ahead of time |
| Compute-bound | Limited by math speed (TFLOPS) |
| Contiguous | Tensor elements stored in order with no gaps |
| CUDA | NVIDIA's GPU programming platform |
| Extension module | A compiled `.so` file Python can import |
| Grid | All the blocks in one kernel launch |
| Header file | Declares functions/types; pulled in with `#include` |
| Kernel | A function that runs on the GPU in many parallel threads |
| Linker | Joins compiled object files and libraries into one output |
| Memory-bound | Limited by memory speed (GB/s) |
| Pointer | A memory address (`float*` = address of floats) |
| pybind11 | C++ library that connects C++ functions to Python |
| Shared library (`.so`) | Compiled code loaded by a program at runtime |
| SM | Streaming multiprocessor, a group of GPU cores (you have 36) |
| Stream | A queue of GPU work; ops in one stream run in order |
| Strides | How far to jump in memory to reach the next element along each dimension |
| Tensor | An n-dimensional array of numbers (a matrix is a 2-D tensor) |
| Tensor cores | GPU hardware for fast FP16/BF16 matmul |
| VRAM | The GPU's own memory |
| Warp | 32 GPU threads that execute together |
| WSL | Windows Subsystem for Linux |
