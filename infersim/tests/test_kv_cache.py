"""Tests for Gpu, KV cache, and step cost helpers."""
import unittest

from infersim.gpu import Gpu, prefill_step_seconds, decode_step_seconds, kv_blocks_for_request


def make_test_gpu() -> Gpu:
    return Gpu(
        name="toy-a100",
        peak_compute_flops=3.12e14,
        peak_memory_bandwidth_bytes_per_sec=1.5e12,
        kv_cache_blocks=1024,
        block_bytes=4096,
        model_dim=4096,
        model_weights_bytes=14 * 1024**3,  # 14 GB ~ 7B FP16
    )


class TestGpuAlloc(unittest.TestCase):
    def test_alloc_release(self):
        g = make_test_gpu()
        self.assertTrue(g.try_allocate(10))
        self.assertEqual(g.kv_used(), 10)
        g.release(4)
        self.assertEqual(g.kv_used(), 6)

    def test_alloc_too_much(self):
        g = make_test_gpu()
        self.assertFalse(g.try_allocate(g.kv_cache_blocks + 1))
        self.assertEqual(g.kv_used(), 0)

    def test_release_underflow_protected(self):
        g = make_test_gpu()
        g.try_allocate(10)
        g.release(100)  # would underflow
        self.assertEqual(g.kv_used(), 0)

    def test_used_pct(self):
        g = make_test_gpu()
        g.try_allocate(512)
        self.assertAlmostEqual(g.kv_used_pct(), 0.5)


class TestPrefillCost(unittest.TestCase):
    def test_scales_with_prompt_len(self):
        g = make_test_gpu()
        s1, _ = prefill_step_seconds(g, 100, 1)
        s2, _ = prefill_step_seconds(g, 200, 1)
        self.assertAlmostEqual(s2 / s1, 2.0, places=6)


class TestDecodeCost(unittest.TestCase):
    def test_decreases_with_more_seqs(self):
        g = make_test_gpu()
        s1 = decode_step_seconds(g, 1)
        s8 = decode_step_seconds(g, 8)
        self.assertLess(s8, s1)
        # Should be ~1/8 of s1 (perfect amortization)
        self.assertAlmostEqual(s1 / s8, 8.0, places=6)

    def test_floor_at_compute_cap(self):
        g = make_test_gpu()
        # Beyond the soft cap (64), additional sequences don't help further
        s64 = decode_step_seconds(g, 64)
        s128 = decode_step_seconds(g, 128)
        self.assertAlmostEqual(s64, s128, places=6)

    def test_zero_when_no_seqs(self):
        g = make_test_gpu()
        self.assertEqual(decode_step_seconds(g, 0), 0.0)


class TestKvBlocksForRequest(unittest.TestCase):
    def test_one_token_prompt(self):
        g = make_test_gpu()
        n = kv_blocks_for_request(g, prompt_len=1)
        # block_bytes=4096, model_dim=4096 -> 1 token per block
        self.assertEqual(n, 1)

    def test_scales_with_length(self):
        g = make_test_gpu()
        n_short = kv_blocks_for_request(g, prompt_len=10)
        n_long = kv_blocks_for_request(g, prompt_len=1000)
        self.assertGreater(n_long, n_short)

    def test_decode_growth(self):
        g = make_test_gpu()
        n0 = kv_blocks_for_request(g, prompt_len=100, decode_so_far=0)
        n1 = kv_blocks_for_request(g, prompt_len=100, decode_so_far=500)
        self.assertGreaterEqual(n1, n0)


if __name__ == "__main__":
    unittest.main()