# AI Infrastructure — learning series

A hands-on learning series covering the core axes of AI infrastructure:
**quantization, inference serving, scheduling, and simulation**.

Each project is self-contained, runs on commodity hardware (no GPU required),
and ships with reproducible results + a rendered HTML report.

## Projects

### [`inferbench/`](./inferbench) — GGUF quantization benchmark harness
Measures how the same model performs at different GGUF quantization levels
(Q4_K_M, Q5_K_M, Q8_0) across cold-load time, warm-load time, time-to-first-token,
and decode throughput. Computes the Pareto frontier over (size, throughput)
and renders a single-file HTML report.

**Key concepts:** quantization tradeoffs, prefill vs decode cost split,
cold-load as autoscaler cost, Pareto frontier visualization.

### [`infersim/`](./infersim) — discrete-event simulator for LLM inference serving
Pure-Python simulator that runs a fixed workload through multiple scheduling
policies (NaiveBatch, ContinuousFCFS, ContinuousSJF) and reports throughput /
latency / KV-cache metrics. Surfaces the canonical findings:

- Continuous batching crushes naive batching by 10-100×
- SJF minimizes median latency but can starve long requests
- Paged KV cache pressure varies dramatically by workload

**Key concepts:** discrete-event simulation, vLLM-style continuous batching,
paged KV cache, FCFS vs SJF, prefill/decode cost split.

## Running

Each project has its own README, AGENTS.md, and tests. Start with whichever
interests you more.

```bash
# Quantization axis
cd inferbench
python3 -m venv .venv && source .venv/bin/activate
pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
./benchmarks/run_all.sh
open site/index.html

# Serving axis
cd infersim
python run.py
open site/index.html
```

## What this series teaches (cumulative)

1. **Cost model.** Prefill is compute-bound (`flops ≈ 2 × params × prompt_len`),
   decode is memory-bandwidth-bound (`bytes_per_token ≈ weights_size`). This
   single distinction explains most of the architecture decisions in modern
   LLM serving.
2. **Quantization** shrinks weights → smaller model → less memory bandwidth
   per token → faster decode. Smaller models also load faster. The Pareto
   frontier is the canonical AI-infra communication tool.
3. **Continuous batching** keeps the GPU saturated every step by swapping
   finished sequences in mid-batch. Naive batching wastes GPU cycles waiting
   for the longest request in a batch to finish.
4. **Paged KV cache** prevents fragmentation so a single long-running
   request can't lock out new arrivals.
5. **Scheduling policies** (FCFS vs SJF vs priority queues) trade off
   throughput, median latency, and tail latency.

## What's not yet covered

- **Speculative decoding** — small draft model + large target model, 2-3×
  decode speedup with zero quality loss. Requires a draft + target model
  pair; builds on the quantization lessons.
- **Prefix caching** — when many requests share a system prompt, cache the
  KV for the shared part. Massive TTFT win for RAG workloads. Builds on
  paged KV cache.
- **Vector / RAG infra** — pgvector, embedding pipelines, rerankers,
  recall@k evaluation.
- **GPU orchestration** — multi-tenant scheduling, preemption, fairness.

## License

MIT.