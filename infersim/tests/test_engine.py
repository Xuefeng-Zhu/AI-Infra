"""Tests for the engine — full end-to-end runs."""
import unittest

from infersim.gpu import Gpu
from infersim.request import generate_poisson_trace
from infersim.schedulers import ContinuousFCFS, ContinuousSJF, NaiveBatch
from infersim.engine import run


def toy_gpu() -> Gpu:
    return Gpu(
        name="toy",
        peak_compute_flops=3.12e14,
        peak_memory_bandwidth_bytes_per_sec=1.5e12,
        kv_cache_blocks=2048,
        block_bytes=4096,
        model_dim=4096,
        model_weights_bytes=14 * 1024**3,
    )


class TestEndToEnd(unittest.TestCase):
    def test_all_complete_with_continuous_fcfs(self):
        trace = generate_poisson_trace(20, 5.0, (50, 200), (30, 100), seed=42)
        result = run(ContinuousFCFS(max_batch_size=8), trace, toy_gpu(), "test", 42)
        done = result.done_requests()
        self.assertEqual(len(done), 20)
        # All should have prefill_done_at set
        for r in done:
            self.assertIsNotNone(r.prefill_done_at)
            self.assertIsNotNone(r.decode_completed_at)
            self.assertGreater(r.tokens_generated, 0)

    def test_deterministic_with_seed(self):
        trace_a = generate_poisson_trace(20, 5.0, (50, 200), (30, 100), seed=42)
        trace_b = generate_poisson_trace(20, 5.0, (50, 200), (30, 100), seed=42)
        a = run(ContinuousFCFS(max_batch_size=8), trace_a, toy_gpu(), "test", 42)
        b = run(ContinuousFCFS(max_batch_size=8), trace_b, toy_gpu(), "test", 42)
        self.assertAlmostEqual(a.end_time, b.end_time, places=4)

    def test_naive_worse_than_continuous(self):
        """The headline finding: continuous batching crushes naive batching."""
        trace = generate_poisson_trace(50, 5.0, (100, 500), (50, 300), seed=42)
        naive = run(NaiveBatch(max_batch_size=8), trace, toy_gpu(), "test", 42)
        cont = run(ContinuousFCFS(max_batch_size=8), trace, toy_gpu(), "test", 42)
        # Continuous should finish MUCH faster
        self.assertLess(cont.end_time, naive.end_time / 10)

    def test_sjf_lower_median_latency(self):
        """SJF should have lower p50 e2e latency than FCFS on the same workload."""
        trace_a = generate_poisson_trace(100, 5.0, (50, 500), (50, 500), seed=42)
        trace_b = generate_poisson_trace(100, 5.0, (50, 500), (50, 500), seed=42)
        fcfs = run(ContinuousFCFS(max_batch_size=8), trace_a, toy_gpu(), "test", 42)
        sjf = run(ContinuousSJF(max_batch_size=8), trace_b, toy_gpu(), "test", 42)
        fcfs_e2e = sorted(r.end_to_end for r in fcfs.done_requests() if r.end_to_end is not None)
        sjf_e2e = sorted(r.end_to_end for r in sjf.done_requests() if r.end_to_end is not None)
        fcfs_p50 = fcfs_e2e[len(fcfs_e2e) // 2]
        sjf_p50 = sjf_e2e[len(sjf_e2e) // 2]
        # SJF should be faster for the median request
        self.assertLess(sjf_p50, fcfs_p50)


if __name__ == "__main__":
    unittest.main()