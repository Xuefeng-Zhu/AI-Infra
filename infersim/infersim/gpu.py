"""GPU hardware model + KV cache bookkeeping + step cost helpers."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Gpu:
    """Abstract GPU model. Numbers are toy-scale; the point is the *ratios*.

    Real-world reference (NVIDIA A100 40GB):
      - peak_compute_flops: ~ 3.12e14 FP16 (with sparsity, lower dense)
      - peak_memory_bandwidth_bytes_per_sec: ~ 1.5e12 (1.5 TB/s HBM2e)
      - kv_cache_blocks: depends on model size; a 7B FP16 model with
        max_seq_len=2048, head_dim=128, 32 layers -> ~1 GB per sequence
    """
    name: str
    peak_compute_flops: float
    peak_memory_bandwidth_bytes_per_sec: float
    kv_cache_blocks: int
    block_bytes: int
    model_dim: int               # hidden_size; used by prefill cost
    model_weights_bytes: int     # total weight footprint; used by decode cost

    _kv_used: int = 0

    def reset(self) -> None:
        self._kv_used = 0

    def try_allocate(self, blocks: int) -> bool:
        if blocks < 0:
            raise ValueError("blocks must be >= 0")
        if self._kv_used + blocks > self.kv_cache_blocks:
            return False
        self._kv_used += blocks
        return True

    def release(self, blocks: int) -> None:
        if blocks < 0:
            raise ValueError("blocks must be >= 0")
        self._kv_used = max(0, self._kv_used - blocks)

    def kv_used(self) -> int:
        return self._kv_used

    def kv_free(self) -> int:
        return self.kv_cache_blocks - self._kv_used

    def kv_used_pct(self) -> float:
        return self._kv_used / self.kv_cache_blocks if self.kv_cache_blocks else 0.0


def prefill_step_seconds(gpu: Gpu, prompt_len: int, kv_blocks_needed: int) -> tuple[float, int]:
    """Cost of running the prefill phase for one request.

    Prefill is COMPUTE-bound. Approximate cost = 2 * params * prompt_len flops.
    We model params as model_dim (since we're not modeling full transformer,
    just the cost ratio), so flops ~= 2 * model_dim * prompt_len * 1e9
    (1e9 = a crude proxy for "model has ~1B effective params per dim unit").

    Returns (wall_seconds, kv_blocks_needed). The KV block count is returned
    alongside so the engine can allocate before starting the prefill step.
    """
    # 2 * dim * prompt_len flops, scaled
    flops = 2.0 * gpu.model_dim * prompt_len * 1e9
    seconds = flops / gpu.peak_compute_flops
    return seconds, kv_blocks_needed


def decode_step_seconds(gpu: Gpu, n_active_decode_seqs: int) -> float:
    """Cost of running ONE decode step for `n_active_decode_seqs` sequences.

    Decode is MEMORY-BANDWIDTH-bound. Each step, the model reads the full
    weight matrix once, amortized across the active sequences. So:

        bytes_per_step = weights_bytes
        seconds = bytes_per_step / bandwidth / min(n_active, max_amort)

    The `min` reflects that amortization caps when compute per token (which
    grows with batch size for attention) catches up to memory traffic.
    We use a soft cap at n_active=64 as a placeholder for that crossover.
    """
    if n_active_decode_seqs <= 0:
        return 0.0
    n = min(n_active_decode_seqs, 64)
    return gpu.model_weights_bytes / gpu.peak_memory_bandwidth_bytes_per_sec / n


def kv_blocks_for_request(gpu: Gpu, prompt_len: int, decode_so_far: int = 0) -> int:
    """How many KV blocks this request currently needs.

    We assume KV cache size grows linearly with (prompt_len + decode_so_far).
    Each block holds `block_bytes / gpu.model_dim` tokens of KV (rough proxy).
    The exact per-block token count depends on n_layers, n_kv_heads, head_dim;
    we abstract to: 1 block ~= block_bytes / model_dim tokens.
    """
    total_tokens = prompt_len + decode_so_far
    tokens_per_block = max(1, gpu.block_bytes // gpu.model_dim)
    return max(1, (total_tokens + tokens_per_block - 1) // tokens_per_block)