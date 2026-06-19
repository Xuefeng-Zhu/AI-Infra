#!/usr/bin/env bash
# Run the full Qwen2.5-0.5B-Instruct GGUF quant sweep (Q4_K_M, Q5_K_M, Q8_0).
# Each run is independent; failures don't stop the rest.
set -u
cd "$(dirname "$0")/.."

QUANTS=(
  "Q4_K_M:Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"
  "Q5_K_M:Qwen2.5-0.5B-Instruct-Q5_K_M.gguf"
  "Q8_0:Qwen2.5-0.5B-Instruct-Q8_0.gguf"
)

mkdir -p models results
source .venv/bin/activate

# Perplexity is skipped by default: llama-cpp-python 0.3.30 has a bug where
# `Llama.eval()` consumes tokens into the KV cache but does not populate
# `Llama.eval_logits` (the logits array is all zeros). The low-level
# `llama_decode` path requires manual batch construction which is broken in
# 0.3.30 (`llama_batch(n_tokens=N)` raises "expected LP_c_float instance").
# The four other axes (cold load, warm load, TTFT, TPS) are unaffected.
#
# To enable perplexity once the lib is fixed: re-enable via --ppl flag below.
PPL_FLAG=""
if [[ "${INFERBENCH_ENABLE_PPL:-0}" == "1" ]]; then
  PPL_FLAG=""
else
  PPL_FLAG="--skip-perplexity"
fi
echo "[run_all] perplexity: $([[ -n $PPL_FLAG ]] && echo SKIPPED || echo ENABLED) (set INFERBENCH_ENABLE_PPL=1 to enable)"

for entry in "${QUANTS[@]}"; do
  label="${entry%%:*}"
  file="${entry##*:}"
  echo
  echo "############################################"
  echo "#  Running $label  ($file)"
  echo "############################################"
  if python benchmarks/bench_one.py --filename "$file" $PPL_FLAG; then
    echo "OK: $label"
  else
    echo "FAILED: $label"
  fi
done

echo
echo "All runs complete. Aggregating..."
python benchmarks/aggregate.py
echo
echo "Done. See results/ + site/"