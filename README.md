# nano-serve

A small LLM inference engine I'm building from scratch to learn how large language models actually run. I will be using LLMs to assist in the process and to facilitate the learning! 


## Why I'm building this

I want to know:

- What's actually inside a transformer layer (attention, RoPE, RMSNorm, the MLP) and how the real weights plug into it
- Why generating text gets slower as it gets longer, and how a KV cache fixes that
- How a server handles lots of users at once without wasting the GPU (batching, scheduling)
- How GPU memory is managed for many requests (paged KV cache)
- How to write a GPU kernel

The best way I know to learn something is to build it, so that's the plan.

## What it will do

- Run **Qwen2.5-0.5B** on my laptop GPU (RTX 4070 Laptop, 8 GB) with a transformer I wrote myself
- Produce the **exact same output** as Hugging Face `transformers` for greedy decoding (that's how I know it's correct)
- Serve many users at once with **continuous batching** and a **paged KV cache**
- Include at least one **custom GPU kernel** (CUDA / Triton)
- Get **benchmarked at every step** against Hugging Face, so every change has a number attached to it

## How I'm working on it

Every milestone follows the same three steps:

1. **Build** the piece
2. **Verify** it matches a reference (Hugging Face) with tests
3. **Measure** it and save the result to `results/`

I also keep notes as I go:

- [`docs/notes.md`](docs/notes.md): concepts I'm learning, explained in plain language
- [`docs/log.md`](docs/log.md): what I tried, the numbers, and what surprised me
- [`docs/nano-serve-project-plan.md`](docs/nano-serve-project-plan.md): the full plan

## Roadmap

- [ ] **Phase 0:** Setup and benchmark harness (GPU working in WSL, C++ toolchain, Hugging Face baseline) ← *in progress*
- [ ] **M1:** Transformer from scratch, matching Hugging Face's outputs
- [ ] **M2:** Text generation and sampling (greedy, temperature, top-k, top-p)
- [ ] **M3:** KV cache
- [ ] **M4:** Batching and a streaming HTTP server
- [ ] **M5:** Continuous batching (Python first, then C++)
- [ ] **M6:** Paged KV cache
- [ ] **M7:** Custom GPU kernels
- [ ] **M8:** Final benchmarks and write-up

## Setup

| | |
| --- | --- |
| GPU | RTX 4070 Laptop (8 GB) |
| OS | Windows 11 + WSL2 (Ubuntu) |
| Stack | Python, PyTorch, CUDA, later C++ and Triton |

```bash
python3 -m venv .venv
source .venv/bin/activate
python check_gpu.py   # checks the GPU is visible and measures its speed
```

## Results

Nothing yet. Benchmarks will show up here as each milestone is finished.
