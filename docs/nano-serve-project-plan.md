# nano-serve: LLM Inference Engine — Project Plan

Nov 13, 2026

## Overview

Build a small LLM inference engine from scratch over about 16 weeks at 8–10 hours a week. It runs Qwen2.5-0.5B on your laptop GPU and serves many concurrent users. Every milestone is built, checked against a reference, and benchmarked.

- **Hardware:** HP OMEN 16, RTX 4070 Laptop GPU (8 GB, compute capability 8.9), Intel Core i7. Plan around ~7.5 GB of usable VRAM.
- **OS:** Windows + WSL2 (Ubuntu 24.04). All code lives in the Linux filesystem (`~/nano-serve`).
- **Stack:** Python + PyTorch for the model; C++17 for the engine core (scheduler, KV cache allocator, queues), connected with pybind11; Triton and CUDA C++ for custom kernels; FastAPI for the HTTP layer.
- **Model:** Qwen2.5-0.5B in BF16. That's ~1 GB of weights, which leaves ~5–6 GB for KV cache and activations.
- **Reused, not rebuilt:** the Hugging Face tokenizer and safetensors loading. Writing those yourself teaches little about performance, so they're out of scope.

**Done means:**

1. Greedy output token-for-token identical to Hugging Face `transformers`.
2. A continuous-batching server with a paged KV cache, streaming tokens to many concurrent clients.
3. At least one custom GPU kernel, faster than the PyTorch version it replaces.
4. A benchmark report comparing your engine at every milestone against Hugging Face `generate` and vLLM: throughput (tokens/s), TTFT, time per output token, p50/p99 latency, and max concurrent requests.
5. A public repo with a README, an architecture diagram, and one-command reproducible benchmarks.

## Ground rules that keep it doable

These rules are what make the project finishable. Most side projects die from scope creep or from breaking something with no way to tell what broke.

1. **Build → verify → measure, every milestone.** Nothing counts until it matches the reference output and has a benchmark row in `results/`.
2. **Python first, then C++.** Every C++ component starts as a working Python version. That version becomes the test oracle for the C++ port.
3. **One change per benchmark.** Never stack two optimizations before measuring. Commit each result with the git hash.
4. **Tests guard every milestone.** `pytest` runs the logit-match and greedy-match tests on each change, so later work can't silently break earlier work.
5. **Time box.** If a task overruns its week by more than 50%, cut it to its simplest version and move on. Stretch goals live in the backlog, not in the plan.
6. **Weekly rhythm (~8–10 h):** two weekday sessions of 2 h (build), one weekend block of 4–6 h (finish, test, benchmark, write notes).
7. **Keep a dev log** (`docs/log.md`): what you tried, the numbers, what surprised you. It becomes your write-up and your interview stories.
8. **Benchmark hygiene:** plugged in, OMEN Performance mode, Epic Games Launcher and OMEN Command Center closed, warmup runs, `torch.cuda.synchronize()` before stopping timers, median of 5+ runs.

## Repo structure

One repo, split by language. The Python package calls into a compiled C++ extension (`nanoserve._core`) for the engine core and into custom kernels for hot ops.

```
nano-serve/
├── nanoserve/              # Python package
│   ├── model/              # transformer from scratch: rmsnorm, rope, attention, mlp, qwen2
│   ├── loader.py           # safetensors → your modules
│   ├── sampling.py         # greedy, temperature, top-k, top-p
│   ├── kv_cache.py         # contiguous cache, later the paged cache wrapper
│   ├── engine.py           # engine loop: schedule → forward → sample → stream
│   ├── scheduler_py.py     # Python reference scheduler (test oracle)
│   └── server.py           # FastAPI + streaming
├── csrc/                   # C++ / CUDA
│   ├── scheduler.{h,cpp}   # continuous-batching scheduler
│   ├── block_allocator.{h,cpp}  # paged KV block pool, ref counts
│   ├── request_queue.h     # thread-safe MPSC queue
│   ├── kernels/            # rmsnorm.cu, paged_attention.cu
│   └── bindings.cpp        # pybind11 module
├── kernels_triton/         # Triton kernels
├── tests/                  # pytest (Python) + GoogleTest (C++)
├── bench/                  # harness, load generator, workloads
├── results/                # CSV per run, tagged with git hash
├── docs/                   # log.md, architecture.md, final report
└── setup.py                # builds csrc/ via torch.utils.cpp_extension
```

## Phase 0 — Setup and benchmark harness (week 1)

By the end of week 1, your GPU works inside WSL2, a C++ "hello world" extension builds, and you have a baseline measured with Hugging Face.

- [ ] Install WSL2 + Ubuntu 24.04; confirm `nvidia-smi` shows the RTX 4070 inside WSL (no Linux driver install)
- [ ] Install build-essential, cmake, ninja, gdb, python3-venv; create the venv
- [ ] Install PyTorch from the pytorch.org selector, then `transformers`, `safetensors`, `pytest`, `fastapi`, `uvicorn`, `triton`
- [ ] Install the CUDA toolkit (WSL-Ubuntu repo, `cuda-toolkit` only), same major version as `torch.version.cuda`
- [ ] Run `check_gpu.py`; record FP16 matmul TFLOPS as your hardware ceiling
- [ ] Build a 10-line pybind11/`cpp_extension` module that adds two tensors — proves the C++ toolchain works before you depend on it
- [ ] Install Nsight Systems; capture one trace of a Hugging Face generate call
- [ ] Write `bench/harness.py`: warmup, N runs, reports median and p50/p99 latency, tokens/s, TTFT, peak memory (`torch.cuda.max_memory_allocated`), writes CSV with git hash
- [ ] Write `bench/workloads.py`: fixed seed, prompt lengths 32–1024, output lengths 16–512 (a realistic mix)
- [ ] Baseline: Hugging Face `generate` on Qwen2.5-0.5B, batch size 1 → `results/00_hf_baseline.csv`

**Done when:** the harness produces a baseline CSV and the C++ test extension imports from Python.

**Learn:** CUDA async execution and why timing needs synchronization; a GPU memory budget for your card.

## Milestones

Eight milestones, each ending in a test that passes and a benchmark row. Milestones 1–4 are pure Python and give you a resume-ready project by week 7. Milestones 5–8 add the C++, concurrency, and kernel depth.

### M1 — Transformer from scratch (weeks 2–3)

Your own Qwen2 implementation, loaded with the real weights, matching Hugging Face.

- [ ] Read `config.json` and write down the architecture. Expected: 24 layers, hidden size 896, 14 query heads and 2 KV heads (GQA), head dim 64, MLP size 4864, vocab 151,936, RoPE theta 1,000,000, tied embeddings, bias on Q/K/V. Verify every number yourself
- [ ] Implement `RMSNorm`, `RotaryEmbedding`, `Attention` (GQA, causal mask, QKV bias), `SwiGLU` MLP, decoder block, full model
- [ ] Write `loader.py`: map safetensors names to your parameters; fail loudly on any missing or unused key
- [ ] Test per layer: hook Hugging Face's intermediate outputs and compare layer by layer (finds bugs fast)
- [ ] Test end to end: max logit difference < 1e-3 in FP32, < 5e-2 in BF16

**Done when:** `pytest tests/test_logits.py` passes on 20 varied prompts. **Learn:** every component of a modern LLM; GQA's memory saving; how RoPE encodes position.

### M2 — Generation and sampling (week 4)

- [ ] Generation loop with EOS and max-token stopping; greedy, temperature, top-k, top-p
- [ ] No cache yet: recompute the full sequence each step on purpose
- [ ] Test: greedy output token-for-token identical to Hugging Face for 20 prompts × 128 tokens
- [ ] Benchmark: tokens/s vs. sequence length, and plot it slowing down as the text grows

**Done when:** greedy-match test passes; baseline CSV committed. **Learn:** autoregressive decoding; why naive generation costs O(n²).

### M3 — KV cache (week 5)

- [ ] Pre-allocated contiguous cache per layer: `[batch, kv_heads, max_len, head_dim]`
- [ ] Split the forward pass into **prefill** (whole prompt) and **decode** (one token)
- [ ] Calculate the KV memory per token by hand (expect ~12 KB in BF16: 2 × 24 layers × 2 heads × 64 × 2 bytes), then confirm on the GPU
- [ ] Profile one decode step in Nsight: note that it is memory-bandwidth-bound, not compute-bound

**Done when:** greedy-match still passes; decode tokens/s flat as length grows. **Learn:** prefill vs. decode, memory-bound vs. compute-bound, TTFT vs. time per output token.

### M4 — Static batching + server (weeks 6–7)

- [ ] Batched prefill and decode with left padding and attention masks
- [ ] FastAPI endpoint with token streaming (server-sent events); one engine thread, requests handed over with an `asyncio` queue
- [ ] `bench/loadgen.py`: async client that sends requests at a target rate (Poisson arrivals), records TTFT, time per token, end-to-end latency per request
- [ ] Sweep batch size 1–64; plot throughput vs. p99 latency; find where requests start queueing

**Done when:** server handles 32 concurrent streaming clients; first load-test CSV committed. **Learn:** the throughput-latency trade-off, queueing, tail latency, async I/O.

**✅ Checkpoint (end of week 7):** a working, tested, benchmarked LLM server written from scratch. Already a strong resume project. Write the first README and results section now.

### M5 — Continuous batching, Python then C++ (weeks 8–10)

- [ ] Week 8: Python scheduler. Request states (WAITING → RUNNING → FINISHED); each step admits new requests and drops finished ones; a token budget per step
- [ ] Week 9: Port to C++ (`csrc/scheduler.cpp`) behind pybind11; same interface; the Python version is the test oracle (same inputs → same scheduling decisions)
- [ ] Week 9: Thread-safe request queue in C++ (mutex + condition variable). HTTP threads push requests and the engine thread pops them. Release the GIL in C++ calls (`py::gil_scoped_release`)
- [ ] Week 10: Concurrency tests: many producer threads, a stress test, run under ThreadSanitizer
- [ ] Benchmark: continuous vs. static batching on the mixed workload

**Done when:** C++ scheduler matches the Python oracle, passes TSan, and beats static batching on throughput and p99. **Learn:** scheduling, state machines, mutexes and condition variables, the GIL, pybind11.

### M6 — Paged KV cache (weeks 11–12)

- [ ] One big GPU tensor pool of fixed-size blocks (16 tokens per block), allocated once at startup to fill free VRAM
- [ ] C++ `BlockAllocator`: free list, a block table per request, reference counts, thread-safe allocate and free
- [ ] Scheduler becomes memory-aware: admit only if blocks are free; preempt (pause and free) a request when memory runs out
- [ ] Attention reads K/V through the block table. First version: plain PyTorch gather (slow but correct)
- [ ] Benchmark: max concurrent requests and wasted memory, contiguous vs. paged

**Done when:** greedy-match passes with paging on; max concurrency clearly higher than M5. **Learn:** manual memory management, fragmentation, reference counting, virtual-memory ideas applied to GPUs.

### M7 — Custom kernels (weeks 13–14)

- [ ] Warm-up: fused RMSNorm in CUDA C++ (week 13, first half). Check results against PyTorch, then benchmark
- [ ] Main: paged decode attention in Triton. One program per (request, head); loads K/V blocks through the block table; online softmax
- [ ] Roofline check: compute achieved memory bandwidth vs. the GPU's peak; explain the gap
- [ ] Profile with Nsight Compute: occupancy, memory throughput

**Done when:** kernel output matches the PyTorch gather version within tolerance, and decode step time drops measurably. **Learn:** GPU memory hierarchy, coalescing, the roofline model, Triton and CUDA.

### M8 — Overlap, final benchmarks, write-up (weeks 15–16)

- [ ] Overlap CPU work (scheduling, sampling, detokenizing) with GPU work; try CUDA graphs for the decode step
- [ ] Backpressure: queue limit, request timeouts, HTTP 503 when overloaded
- [ ] Final benchmark: same workload through Hugging Face `generate`, your engine at every milestone, and vLLM (same model)
- [ ] Write-up: architecture diagram, results charts, one paragraph per optimization explaining why it helped, with profiler evidence

**Done when:** the report and repo are public, and benchmarks reproduce with one command. **Learn:** GPU/CPU overlap, CUDA graphs, overload behavior, communicating results.

## Timeline and checkpoints

16 weeks of planned work plus 2 buffer weeks. The project is useful at three points, so stopping early still leaves something finished.

| Weeks | Milestone | Language | Output you can show |
| --- | --- | --- | --- |
| 1 | Phase 0: setup + harness | Python, C++ hello world | Baseline CSV, working toolchain |
| 2–3 | M1: transformer from scratch | Python | Logit-match test passing |
| 4 | M2: generation + sampling | Python | Greedy-match test, naive baseline |
| 5 | M3: KV cache | Python | Decode speedup, memory math |
| 6–7 | M4: static batching + server | Python (asyncio) | Streaming server, first load test |
| 8–10 | M5: continuous batching | Python → C++ | C++ scheduler + thread-safe queue, TSan clean |
| 11–12 | M6: paged KV cache | C++ + PyTorch | Block allocator, higher max concurrency |
| 13–14 | M7: custom kernels | CUDA C++, Triton | Fused RMSNorm, paged attention kernel |
| 15–16 | M8: overlap + final benchmarks | Python, C++ | Report vs. Hugging Face and vLLM |
| 17–18 | Buffer | — | Catch-up, polish, blog post |

**Three stopping points:**

1. **Week 7, minimum viable project:** a from-scratch LLM server with a KV cache, batching, streaming, and load tests. Python only, already resume-worthy.
2. **Week 12, strong project:** adds a C++ scheduler, concurrency, and a paged KV cache. Covers memory, latency, throughput, and concurrency.
3. **Week 16, full project:** adds custom GPU kernels and a head-to-head comparison with vLLM.

## Phase 2+ — Compilers and ML (weeks 17–44)

After the engine is done, extend it with an ML compiler (Track A) and ML-heavy optimizations (Track B), with an optional RL capstone. Everything builds on the engine and benchmark harness from Phase 1. Nothing starts from scratch.

| Weeks | Track | Milestone | Output you can show |
| --- | --- | --- | --- |
| 17–24 | A: Compilers | A1: mini ML compiler | Graph capture → own IR → fusion passes → Triton codegen; compared with `torch.compile` |
| 25–27 | A: Compilers | A2: learned autotuner | Cost model that predicts kernel runtime; fewer configurations searched |
| 28–29 | A: Compilers | A3: grammar-constrained decoding | Regex/JSON schema compiled to a state machine; valid output at batch speed |
| 30–33 | B: ML | B1: speculative decoding | Distilled draft model; lower latency, identical output distribution |
| 34–37 | B: ML | B2: quantization | Your own GPTQ/AWQ, INT4 kernel, FP8; a 3B model fitting on 8 GB |
| 38–44 | Capstone (optional) | GRPO RL fine-tuning | RL training loop with your engine generating the rollouts |

The same rules apply: build → verify → measure, Python before C++, one change per benchmark. **Stopping points:** week 29 (engine + compiler) and week 37 (engine + compiler + ML optimizations) are both complete projects.

## Track A — Compilers

### A1 — Mini ML compiler (weeks 17–24)

A tiny `torch.compile` for your own model: capture the graph, optimize it in your own IR, generate fused Triton kernels.

- [ ] Weeks 17–18: Capture the decoder block with `torch.fx` (or `torch.export`). Design your IR: nodes with op type, input/output tensors, shapes, data types; a printer for debugging
- [ ] Week 19: An interpreter that runs your IR with PyTorch ops. It becomes the correctness oracle for every pass
- [ ] Week 20: Basic passes: dead code elimination, constant folding, common-subexpression elimination, shape inference
- [ ] Weeks 21–22: Operator fusion. Group elementwise ops and reductions (RMSNorm, RoPE, SwiGLU, residual adds) into fused regions; a cost rule for when fusion pays off
- [ ] Weeks 23–24: Codegen. Emit Triton source from each fused region, compile and cache it; plug the compiled block into the engine as a `--compile=nano` mode
- [ ] Benchmark: eager vs. your compiler vs. `torch.compile` (Inductor), per op and end to end; count kernel launches and memory traffic

**Done when:** the compiled model passes the greedy-match test, launches fewer kernels than eager, and decode is measurably faster. **Learn:** IR design, compiler passes, lowering, code generation, and why fusion cuts memory traffic. **Fallback:** fuse only elementwise chains; leave matmuls and attention to existing kernels.

### A2 — Autotuner with a learned cost model (weeks 25–27)

- [ ] Expose tuning knobs on your Triton kernels: block sizes, number of warps, pipeline stages
- [ ] Grid-search autotuner; log every (kernel, input shape, configuration) → runtime to a dataset
- [ ] Train a cost model (gradient-boosted trees first, then a small MLP) that predicts runtime from configuration and shape features
- [ ] Use the model to rank configurations and benchmark only the top-k

**Done when:** the learned tuner finds configurations within ~5% of grid search's best while benchmarking a small fraction of them. **Learn:** feature design, regression models, evaluation on held-out shapes, search vs. prediction.

### A3 — Grammar-constrained decoding (weeks 28–29)

- [ ] Compile a regex to an NFA, then a DFA (subset construction); later, a JSON schema → regex
- [ ] Precompute, for each DFA state, which vocabulary tokens are allowed (tokens span several characters, so walk each token through the DFA)
- [ ] Mask logits at each decode step; keep a DFA state per request in the batch
- [ ] Benchmark: per-step overhead at batch size 1 and 32; aim for under 5% added decode time

**Done when:** 100% of outputs parse against the schema on a test set, with overhead within budget. **Learn:** classic compiler theory (automata, subset construction) applied to LLMs.

## Track B — ML

### B1 — Speculative decoding with a distilled draft model (weeks 30–33)

- [ ] Week 30: Train a tiny draft model (~20–50M parameters, same tokenizer) by distilling from Qwen2.5-0.5B: KL loss on the teacher's logits over a text dataset. This is a training-optimization exercise on 8 GB (BF16, gradient accumulation, `torch.compile`)
- [ ] Week 31: Speculative decoding: the draft proposes k tokens, the target verifies them in one forward pass, then the accept/reject sampling rule
- [ ] Week 32: Fit it into the batched engine: a different number of accepted tokens per request; roll back KV cache blocks for rejected tokens
- [ ] Week 33: Test that the output distribution matches (statistical test on sampled outputs); sweep k and measure acceptance rate and latency

**Done when:** lower time per output token at batch size 1 with an identical output distribution; a write-up of acceptance rate vs. k. **Learn:** knowledge distillation, the probability behind rejection sampling, the latency vs. throughput trade-off of speculation. **Fallback:** use an existing small Qwen model as the draft if distillation quality is poor.

### B2 — Quantization in depth (weeks 34–37)

- [ ] Week 34: Baseline INT8 weight-only quantization (per-channel scales); measure perplexity on WikiText
- [ ] Week 35: Implement GPTQ (second-order, column-by-column weight rounding with calibration data) or AWQ (activation-aware scaling)
- [ ] Week 36: INT4 matmul kernel in Triton that unpacks 4-bit weights on the fly; try FP8 (supported by your RTX 4070's Ada architecture)
- [ ] Week 37: Stretch: fit Qwen2.5-3B in 8 GB with INT4 and serve it with your engine

**Done when:** a table of accuracy (perplexity) vs. memory vs. tokens/s for FP16, INT8, INT4 (your GPTQ/AWQ), FP8. **Learn:** numerical precision, calibration, the math of quantization error, low-bit kernels.

**Optional swap-in:** train your own ~50–125M GPT from scratch on TinyStories or a FineWeb-Edu slice (4–5 weeks), then serve it with your engine. Good if you want more training-side deep learning.

## Optional capstone — GRPO RL fine-tuning (weeks 38–44)

Fine-tune Qwen2.5-0.5B with GRPO on a task with checkable answers (GSM8K math), using your engine to generate the rollouts. RL training for LLMs is bottlenecked by inference, so your engine's speed directly sets training speed.

- [ ] Week 38: Reward function (answer correct + format) and evaluation script; baseline accuracy
- [ ] Weeks 39–40: GRPO loop: sample a group of answers per prompt with your engine, compute group-relative advantages, policy-gradient update with a KL penalty to the reference model (LoRA to fit in memory)
- [ ] Week 41: Weight sync: push updated (merged LoRA) weights into the engine without a restart
- [ ] Weeks 42–43: Memory: share 8 GB between trainer and engine (time-slicing, offloading the optimizer state); profile where each step's time goes
- [ ] Week 44: Results: accuracy over training steps; rollout tokens/s vs. Hugging Face `generate` as the rollout engine

**Done when:** accuracy on held-out GSM8K improves over baseline, with a profile breakdown of generation vs. training time. **Learn:** policy gradients, GRPO, LoRA, and the systems side of RL training.

## Risks and fallbacks

The biggest risks are toolchain pain (WSL, CUDA versions) and debugging correctness. Both are front-loaded into weeks 1–3 on purpose.

| Risk | Early sign | Fallback |
| --- | --- | --- |
| CUDA toolkit / PyTorch version mismatch breaks C++ builds | `cpp_extension` compile errors in week 1 | Match toolkit major version to `torch.version.cuda`; worst case, use Triton only and drop CUDA C++ |
| Logits don't match Hugging Face | M1 test fails by more than tolerance | Compare layer by layer with hooks; usual causes are RoPE layout, missing QKV bias, GQA head repeat, norm epsilon |
| C++ port takes too long | M5 week 9 overruns | Keep the Python scheduler in the engine; port only the queue and allocator to C++ |
| Concurrency bugs (races, deadlocks) | Flaky tests, hangs | ThreadSanitizer, a single lock first, then optimize; keep the GIL released only around pure C++ code |
| Triton kernel too hard | M7 week 14 overruns | Ship the fused RMSNorm CUDA kernel as the kernel deliverable; leave paged attention in PyTorch |
| Noisy laptop benchmarks | Run-to-run variance above 5% | Plugged in, Performance mode, warmup, median of 5+, note GPU temperature; compare relative gains |
| vLLM won't run in WSL on 8 GB | Install or out-of-memory errors | Lower `gpu_memory_utilization` and max model length; otherwise compare only against Hugging Face |
| Losing motivation mid-project | Skipped weeks | The week 7 checkpoint is already a complete project; publish it, then continue |

## Resources and deliverables

Read each resource just before the milestone that needs it, not all up front.

| Milestone | Read or watch |
| --- | --- |
| M1–M2 | Karpathy, "Let's build GPT" video and nanoGPT; Hugging Face `modeling_qwen2.py` (your reference); RoFormer paper (RoPE); GQA paper |
| M3–M4 | Hugging Face blog posts on KV caching and LLM inference; FastAPI streaming docs |
| M5 | Orca paper (continuous batching); pybind11 docs (GIL section); C++ Concurrency in Action, chapters 3–4 |
| M6 | vLLM / PagedAttention paper (Kwon et al., 2023) |
| M7 | Triton tutorials (vector add → softmax → matmul); FlashAttention paper; NVIDIA CUDA programming guide (memory hierarchy) |
| M8 | PyTorch CUDA graphs docs; vLLM benchmark scripts |

**Final deliverables:**

- [ ] Public GitHub repo: README with architecture diagram, results tables, one-command setup and benchmarks
- [ ] `docs/report.md`: one section per milestone, with the change, the numbers, and the profiler evidence
- [ ] Charts: tokens/s per milestone; throughput vs. p99 latency; max concurrency (contiguous vs. paged); kernel speedup
- [ ] Resume bullets filled with your real measured numbers
- [ ] Optional: a blog post on the milestone-by-milestone speedups
