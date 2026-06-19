"""
inferbench — single-model benchmark harness.

Measures, per GGUF:
  - cold_load_seconds       : time to construct Llama() and load weights from disk
  - warm_load_seconds       : time for a second load (filesystem cache hit)
  - ttft_p50_seconds        : median time-to-first-token across N prompt completions
  - tokens_per_second_avg   : decode throughput (total generated tokens / decode wall time)
  - perplexity              : exp(mean NLL) on a fixed held-out text chunk

Why these axes (the AI infra concepts):
  - Cold-load time is what production autoscalers pay on every new replica.
    Faster quantizations are smaller and load faster.
  - TTFT is dominated by *prefill* cost, which is compute-bound and roughly
    scales with prompt length. Smaller quantizations do less per-token work.
  - Tokens/sec is dominated by *decode* cost, which is memory-bandwidth bound.
    Quantization shrinks the weight footprint, so memory-bandwidth pressure
    drops and decode gets faster.
  - Perplexity is the *quality* axis: how confidently the model predicts the
    held-out text. Lower is better. The whole point of quantization is to
    keep this from blowing up as we shrink the weights.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from llama_cpp import Llama


@dataclass
class TTFTMeasurement:
    prompt_id: str
    prompt_label: str
    n_prompt_tokens: int
    ttft_seconds: float
    total_seconds: float
    n_generated_tokens: int
    tokens_per_second: float


@dataclass
class ModelResult:
    repo: str
    filename: str
    quant_label: str
    file_size_bytes: int
    file_size_mb: float

    cold_load_seconds: float
    warm_load_seconds: float

    ttft_p50_seconds: float = 0.0
    ttft_p90_seconds: float = 0.0
    tokens_per_second_avg: float = 0.0
    tokens_per_second_p50: float = 0.0

    perplexity: float | None = None
    perplexity_n_tokens: int | None = None

    ttft_samples: list[TTFTMeasurement] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    n_threads: int = 0
    n_ctx: int = 0
    n_gpu_layers: int = 0


def shell_quote(s: str) -> str:
    import shlex
    return shlex.quote(s)


def download_gguf(repo: str, filename: str, dest_dir: Path) -> Path:
    """Download a single GGUF file from Hugging Face via huggingface-cli."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / filename
    if target.exists():
        return target
    hf_url = f"https://huggingface.co/{repo}/resolve/main/{filename}"
    print(f"  downloading {filename} from {repo} ...", flush=True)
    # Use curl with -L for redirects; -f for fail-on-http-error.
    cmd = [
        "curl", "-L", "-f", "--retry", "3", "--retry-delay", "2",
        "-o", str(target), hf_url,
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"download failed: {r.stderr.strip()}")
    return target


def quant_label_from_filename(filename: str) -> str:
    # Qwen2.5-0.5B-Instruct-Q4_K_M.gguf  ->  Q4_K_M
    stem = filename.rsplit("/", 1)[-1].replace(".gguf", "")
    parts = stem.split("-")
    for p in reversed(parts):
        if p.startswith("Q") or p.startswith("IQ") or p.startswith("F") and "P" in p:
            return p
        if p == "f16":
            return "F16"
    return stem


def load_model(model_path: Path, n_ctx: int, n_threads: int) -> Llama:
    # n_gpu_layers=0 forces CPU (no CUDA build in our wheel).
    return Llama(
        model_path=str(model_path),
        n_ctx=n_ctx,
        n_threads=n_threads,
        n_gpu_layers=0,
        verbose=False,
    )


def measure_load(model_path: Path, n_ctx: int, n_threads: int) -> tuple[float, float]:
    """Return (cold_load_seconds, warm_load_seconds)."""
    t0 = time.perf_counter()
    llm_cold = load_model(model_path, n_ctx, n_threads)
    cold = time.perf_counter() - t0

    t1 = time.perf_counter()
    llm_warm = load_model(model_path, n_ctx, n_threads)
    warm = time.perf_counter() - t1

    del llm_cold, llm_warm
    return cold, warm


def measure_ttft(llm: Llama, prompts_file: Path, n_ctx: int) -> list[TTFTMeasurement]:
    data = json.loads(prompts_file.read_text())
    samples: list[TTFTMeasurement] = []

    for p in data["prompts"]:
        messages = p["messages"]
        target = p.get("tokens_target", 128)

        try:
            t_start = time.perf_counter()
            stream = llm.create_chat_completion(
                messages=messages,
                max_tokens=target,
                temperature=0.0,
                stream=True,
            )
            ttft = None
            n_gen = 0
            first_chunk_at = None
            t_first_done = None
            for chunk in stream:
                if first_chunk_at is None:
                    first_chunk_at = time.perf_counter()
                    ttft = first_chunk_at - t_start
                delta = chunk["choices"][0].get("delta", {})
                content = delta.get("content") or ""
                if content:
                    n_gen += len(llm.tokenize(content.encode("utf-8")))
            t_done = time.perf_counter()

            decode_time = (t_done - (first_chunk_at or t_start))
            tps = n_gen / decode_time if decode_time > 0 else 0.0

            n_prompt_tokens = sum(
                len(llm.tokenize(m["content"].encode("utf-8")))
                for m in messages
            )

            samples.append(TTFTMeasurement(
                prompt_id=p["id"],
                prompt_label=p["label"],
                n_prompt_tokens=n_prompt_tokens,
                ttft_seconds=ttft or 0.0,
                total_seconds=t_done - t_start,
                n_generated_tokens=n_gen,
                tokens_per_second=tps,
            ))
            print(f"    [{p['id']}] ttft={ttft:.2f}s  tps={tps:.1f}  gen={n_gen}t", flush=True)
        except Exception as e:
            print(f"    [{p['id']}] ERROR: {e}", flush=True)
    return samples


def measure_perplexity(llm: Llama, text_path: Path, n_ctx: int) -> tuple[float | None, int | None]:
    """Compute perplexity on a held-out text via per-token scoring.

    Perplexity = exp(mean cross-entropy NLL over all tokens). Lower = better.

    Implementation note (llama-cpp-python 0.3.30):
        `llm.eval(tokens)` only populates logits for the *last* token in the
        input sequence. So to get a log-prob at every position, we slide one
        token at a time: eval(token_i) -> read logprobs -> look up logprob
        assigned to token_{i+1}. This is the canonical llama.cpp perplexity
        recipe; it's O(N) evals but trivially correct.
    """
    text = text_path.read_text()
    tokens = llm.tokenize(text.encode("utf-8"))
    n_tokens = len(tokens)
    # Need at least 2 tokens (predict the next one)
    if n_tokens < 4:
        return None, n_tokens

    nll_sum = 0.0
    n_counted = 0
    # Cap window size at the text length so we always get at least 2 windows.
    # This matters because our held-out text is ~350 tokens and n_ctx=2048
    # would otherwise yield a single (noisy) measurement.
    window = min(n_ctx, max(16, n_tokens // 2))
    stride = window // 2
    try:
        llm.reset()
        i = 0
        while i + window <= n_tokens:
            chunk = tokens[i:i + window]
            llm.eval(chunk)
            logprobs = llm.logits_to_logprobs(llm.eval_logits)
            next_token = tokens[i + window]
            nll = -float(logprobs[0, next_token])
            if nll < 0:
                nll = 0.0
            nll_sum += nll
            n_counted += 1
            i += stride
        # Tail: any remaining tokens after the last full chunk
        if i < n_tokens - 1:
            remaining = tokens[i:]
            if len(remaining) >= 2:
                llm.eval(remaining[:-1])
                logprobs = llm.logits_to_logprobs(llm.eval_logits)
                nll = -float(logprobs[0, remaining[-1]])
                if nll < 0:
                    nll = 0.0
                nll_sum += nll
                n_counted += 1
        llm.reset()
        if n_counted == 0:
            return None, n_tokens
        mean_nll = nll_sum / n_counted
        return math.exp(mean_nll), n_counted
    except Exception as e:
        print(f"    perplexity ERROR: {e}", flush=True)
        try:
            llm.reset()
        except Exception:
            pass
        return None, n_tokens


def get_repo_for_file(filename: str) -> str:
    # Hardcoded for Qwen2.5-0.5B-Instruct. Will generalize later.
    return "bartowski/Qwen2.5-0.5B-Instruct-GGUF"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--filename", required=True, help="GGUF filename (e.g. Qwen2.5-0.5B-Instruct-Q4_K_M.gguf)")
    p.add_argument("--repo", default=None)
    p.add_argument("--models-dir", default="./models")
    p.add_argument("--results-dir", default="./results")
    p.add_argument("--prompts-file", default="./benchmarks/prompts.json")
    p.add_argument("--perplexity-file", default="./benchmarks/perplexity.txt")
    p.add_argument("--n-ctx", type=int, default=2048)
    p.add_argument("--n-threads", type=int, default=max(1, os.cpu_count() or 1))
    p.add_argument("--skip-download", action="store_true")
    p.add_argument("--skip-perplexity", action="store_true")
    args = p.parse_args()

    repo = args.repo or get_repo_for_file(args.filename)
    models_dir = Path(args.models_dir).resolve()
    results_dir = Path(args.results_dir).resolve()
    prompts_file = Path(args.prompts_file).resolve()
    perplexity_file = Path(args.perplexity_file).resolve()

    results_dir.mkdir(parents=True, exist_ok=True)

    print(f"[inferbench] model: {repo}/{args.filename}", flush=True)
    print(f"[inferbench] n_threads={args.n_threads}  n_ctx={args.n_ctx}", flush=True)

    if not args.skip_download:
        model_path = download_gguf(repo, args.filename, models_dir)
    else:
        model_path = models_dir / args.filename
        if not model_path.exists():
            print(f"  ! model not found at {model_path}", flush=True)
            return 1
    print(f"[inferbench] file: {model_path}  ({model_path.stat().st_size/1024**2:.1f} MB)", flush=True)

    result = ModelResult(
        repo=repo,
        filename=args.filename,
        quant_label=quant_label_from_filename(args.filename),
        file_size_bytes=model_path.stat().st_size,
        file_size_mb=round(model_path.stat().st_size / 1024**2, 1),
        cold_load_seconds=0.0,
        warm_load_seconds=0.0,
        n_threads=args.n_threads,
        n_ctx=args.n_ctx,
        n_gpu_layers=0,
    )

    print(f"[inferbench] cold load...", flush=True)
    cold, warm = measure_load(model_path, args.n_ctx, args.n_threads)
    result.cold_load_seconds = round(cold, 3)
    result.warm_load_seconds = round(warm, 3)
    print(f"  cold={cold:.2f}s  warm={warm:.2f}s", flush=True)

    # Need a fresh model for the actual benchmark run
    print(f"[inferbench] loading for benchmarks...", flush=True)
    llm = load_model(model_path, args.n_ctx, args.n_threads)

    print(f"[inferbench] measuring TTFT + TPS...", flush=True)
    samples = measure_ttft(llm, prompts_file, args.n_ctx)
    result.ttft_samples = samples
    if samples:
        sample_dicts = [asdict(s) for s in samples]
        ttfts = sorted(s["ttft_seconds"] for s in sample_dicts if s["ttft_seconds"] > 0)
        tpss = [s["tokens_per_second"] for s in sample_dicts if s["tokens_per_second"] > 0]
        if ttfts:
            result.ttft_p50_seconds = round(statistics.median(ttfts), 3)
            # p90: nearest-rank on the sorted list
            idx_p90 = max(0, int(round(0.9 * (len(ttfts) - 1))))
            result.ttft_p90_seconds = round(ttfts[idx_p90], 3)
        if tpss:
            result.tokens_per_second_avg = round(sum(tpss) / len(tpss), 2)
            result.tokens_per_second_p50 = round(statistics.median(tpss), 2)

    if not args.skip_perplexity:
        print(f"[inferbench] measuring perplexity...", flush=True)
        ppl, n = measure_perplexity(llm, perplexity_file, args.n_ctx)
        result.perplexity = round(ppl, 4) if ppl is not None else None
        result.perplexity_n_tokens = n
        if ppl is None:
            result.errors.append("perplexity_unavailable")
            print(f"  perplexity=SKIPPED (n_tokens_scored={n})", flush=True)
        else:
            print(f"  perplexity={ppl}  n_tokens_scored={n}", flush=True)
    else:
        print(f"[inferbench] perplexity: SKIPPED (--skip-perplexity)", flush=True)
        result.errors.append("perplexity_skipped")

    # Persist result
    out_path = results_dir / f"{Path(args.filename).stem}.json"
    out_path.write_text(json.dumps(asdict(result), indent=2))
    print(f"[inferbench] wrote {out_path}", flush=True)

    print("\n=== SUMMARY ===")
    print(f"  quant            : {result.quant_label}")
    print(f"  file size        : {result.file_size_mb} MB")
    print(f"  cold load        : {result.cold_load_seconds} s")
    print(f"  warm load        : {result.warm_load_seconds} s")
    print(f"  TTFT p50/p90     : {result.ttft_p50_seconds} / {result.ttft_p90_seconds} s")
    print(f"  tokens/sec avg   : {result.tokens_per_second_avg}")
    print(f"  perplexity       : {result.perplexity}  (n={result.perplexity_n_tokens})")
    return 0


if __name__ == "__main__":
    sys.exit(main())