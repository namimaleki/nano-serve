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
| Tensor | An n-dimensional array of numbers (a matrix is a 2-D tensor) |
| Tensor cores | GPU hardware for fast FP16/BF16 matmul |
| VRAM | The GPU's own memory |
| Warp | 32 GPU threads that execute together |
| WSL | Windows Subsystem for Linux |
