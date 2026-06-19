# inferbench — Agent guide

## OVERVIEW
`inferbench` is a CPU-only GGUF quantization benchmark harness built around
`llama-cpp-python`. It downloads a fixed set of GGUFs for Qwen2.5-0.5B-Instruct
across three quant levels (Q4_K_M, Q5_K_M, Q8_0), measures cold/warm load
time, TTFT, decode throughput, and perplexity, then renders a single-file
HTML report with the Pareto frontier.

## STACK
- Python 3.10 + venv
- `llama-cpp-python 0.3.30` (CPU-only wheel from `abetlen/llama-cpp-python` index)
- No web framework — `site/index.html` is hand-rolled inline SVG + table
- No GPU; `n_gpu_layers=0`

## STRUCTURE
```
benchmarks/
  bench_one.py     single-GGUF harness. CLI: --filename, --n-ctx, --n-threads, etc.
  aggregate.py     reads results/*.json, writes results/summary.json + Pareto
  site.py          reads results/summary.json, writes site/index.html
  run_all.sh       sweep driver — runs bench_one.py for each quant in order
  prompts.json     fixed prompt set (4 prompts: short factual / short reasoning / medium / long)
  perplexity.txt   ~330-word held-out text on AI history + quantization
models/            downloaded GGUFs (gitignored)
results/           per-model JSON + summary.json (gitignored)
site/              rendered HTML report (gitignored)
```

## CONVENTIONS
1. **One JSON file per GGUF** in `results/` — named `<model-stem>.json`. The
   aggregator merges them into `summary.json`.
2. **Quant label is derived from filename**, not hardcoded — works for any
   GGUF whose name follows `…-<QUANT>.gguf`.
3. **Methodology is fixed** (n_ctx=2048, n_threads=cpu_count, temperature=0,
   4-prompt set). Change one parameter at a time when running comparisons.
4. **Perplexity uses sliding 50%-overlap windows**, scores only the second
   half of each window to avoid scoring tokens with truncated left context.
5. **Site is single-file, no external assets** — opens directly in a
   browser, even via `file://`.

## ANTI-PATTERNS
- Don't use `n_gpu_layers > 0` — the wheel is CPU-only; it'll fail at load.
- Don't compare perplexity across n_ctx values — smaller windows inflate ppl.
- Don't compare TPS across machines — memory bandwidth dominates decode.
- Don't hardcode `n_threads` — always read `os.cpu_count()` as default.
- Don't fetch models on every run — `--skip-download` is the default for
  local iteration once weights are cached.

## COMMANDS
| Command | Purpose |
|---|---|
| `./benchmarks/run_all.sh` | Full sweep — downloads + benchmarks + aggregates + site |
| `python benchmarks/bench_one.py --filename Qwen2.5-0.5B-Instruct-Q4_K_M.gguf` | Single GGUF |
| `python benchmarks/bench_one.py --filename X.gguf --skip-perplexity` | Skip slow ppl compute |
| `python benchmarks/aggregate.py` | Recompute summary.json from existing JSONs |
| `python benchmarks/site.py` | Re-render index.html from summary.json |
| `xdg-open site/index.html` | View the report locally |

## NOTES
- The single-quart model is Qwen2.5-0.5B-Instruct (Apache-2.0). The
  bartowski GGUF repo bundles every standard quant, which is why we use it.
- Perplexity is **disabled by default** because `llama-cpp-python 0.3.30` has
  a regression: `Llama.eval()` consumes tokens into the KV cache but does NOT
  populate `Llama.eval_logits` (the logits buffer is all zeros), and the
  low-level `llama_decode` path requires `llama_batch` ctypes construction
  that raises "expected LP_c_float instance, got int" on this version.
  Result: `Llama.eval_logits` always returns the all-zero initial state.
  Set `INFERBENCH_ENABLE_PPL=1` once the lib is fixed and re-run.
- Use `--skip-perplexity` for fast iteration on the other four axes.
- On this 2-vCPU/15 GB host, the sweep takes ~5 minutes total. Most of that
  is cold loads + streaming 512-token completions; the model is small.