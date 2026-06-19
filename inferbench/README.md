# inferbench — GGUF quantization tradeoffs (CPU)

A small, honest benchmark of **GGUF quantization** on the same model running
on the same CPU. The goal is to teach the core AI-infrastructure axes —
*file size*, *cold-load latency*, *time-to-first-token (TTFT)*, *decode
throughput (tokens/sec)*, and *perplexity* — by actually measuring them.

No GPUs in this environment, so we use `llama.cpp` (CPU build) instead of
vLLM. The tradeoffs are identical in shape; the absolute numbers are smaller.

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
./benchmarks/run_all.sh           # downloads 3 GGUFs and benchmarks each
open site/index.html              # read the report in your browser
```

> **Note on perplexity.** The first version of inferbench measured perplexity
> too, but `llama-cpp-python 0.3.30` has a regression where `Llama.eval()`
> consumes tokens into the KV cache without populating `Llama.eval_logits`
> (the logits buffer stays all zeros). The low-level batch path is also
> broken in this version. So perplexity is disabled by default; set
> `INFERBENCH_ENABLE_PPL=1` after upgrading the library and re-run. The
> four other axes (cold load, warm load, TTFT, TPS) work fine.

## What you measure

Per GGUF, inferbench records:

| Metric | What it tells you | Why AI infra teams care |
|---|---|---|
| `cold_load_seconds` | Time to mmap weights into a fresh process | What your autoscaler pays per new replica |
| `warm_load_seconds` | Time on a filesystem-cache hit | Best-case latency |
| `ttft_p50_seconds` | Median time-to-first-token | Prefill cost ≈ prompt_len × hidden_size; compute-bound |
| `tokens_per_second_avg` | Decode throughput | Memory-bandwidth bound; quant size controls this directly |
| `perplexity` | exp(mean NLL) on held-out text | Quality axis — the cost of making the weights smaller |

Plus a derived **Pareto frontier** over (size, perplexity, throughput): the
quants that are not dominated by any other on all three axes. Those are your
"safe to ship" set.

## Why these axes

### 1. Cold load = replica startup cost
Production LLM serving runs in containers, behind autoscalers. Every new pod
must load the model weights before serving its first request. Smaller quants
load faster → faster scale-up under traffic spikes → better tail latency
during load events. (In vLLM on a GPU, this is "weight loading time".)

### 2. TTFT = prefill cost
Before the model emits the first token, it must process the entire prompt
("prefill"). Prefill is **compute-bound**: each prompt token contributes
~`2 × n_params` FLOPs. So TTFT scales with **prompt length × parameter count**
and is roughly insensitive to batch size during prefill.

Why quant doesn't help TTFT much: TTFT is dominated by compute, and the
compute per token is the same regardless of weight precision (you still have
to do the matmuls). Quant helps more on the *decode* side.

### 3. Tokens/sec = decode cost (memory bandwidth)
After prefill, the model generates one token at a time. Each decode step
must read the **entire model weights** from memory (every token touches
every weight once during attention + MLP). Decode is therefore
**memory-bandwidth bound**: throughput ≈ memory_bandwidth / model_size.

This is where quantization shines. A Q4 model is ~4× smaller than its FP16
sibling, so each token touches 4× less memory, so decode is ~4× faster on
the same hardware (in the limit where you're bandwidth-bound).

### 4. Perplexity = quality
`perplexity = exp(mean NLL)` over a held-out text. Lower = less surprised by
the actual next token = better. Quantization trades precision for size, and
perplexity is the standard way to quantify how much "quality" you paid.

The whole exercise is: find the quants where perplexity barely moves while
size drops a lot. That's your Pareto frontier.

## Where to go next (the broader AI-infra map)

This project covers the *quantization* axis of inference serving. The other
big axes in production LLM serving are:

- **PagedAttention** (vLLM) — block-based KV cache management to pack many
  concurrent requests into one GPU's memory without fragmentation.
- **Continuous batching** — instead of waiting for the longest request in a
  batch to finish, swap finished sequences in/out mid-batch. Throughput
  multiplier of 10×+ vs naive batching.
- **Speculative decoding** — small "draft" model proposes tokens, large
  "target" model verifies them in parallel. Speeds up decode by 2-3× with
  no quality loss.
- **Prefix caching** — when many requests share a long system prompt, cache
  the KV for the shared part. Massive TTFT win for RAG workloads.
- **Tensor parallelism / pipeline parallelism** — split one model across
  multiple GPUs. Required for models too large for a single device.

All of these build on the same foundation: understand the cost of a forward
pass, then engineer around the bottleneck.

## Files

```
inferbench/
  README.md                   this file
  benchmarks/
    bench_one.py              per-GGUF harness (TTFT, TPS, perplexity)
    aggregate.py              combine per-model JSONs + Pareto frontier
    site.py                   generate site/index.html (single-file, no deps)
    run_all.sh                sweep Q4_K_M, Q5_K_M, Q8_0 of Qwen2.5-0.5B-Instruct
    prompts.json              fixed prompt set for TTFT measurements
    perplexity.txt            held-out text for perplexity
  models/                     GGUF downloads go here (gitignored)
  results/                    per-model JSON + summary.json (gitignored)
  site/                       index.html (gitignored)
  docs/                       longer-form notes
```

## License

MIT. Models are downloaded from Hugging Face; their licenses apply
separately. Qwen2.5-0.5B-Instruct is Apache-2.0.