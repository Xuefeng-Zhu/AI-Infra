"""Tests for Request and trace generators."""
import unittest

from infersim.request import Request, generate_poisson_trace, generate_burst_trace


class TestRequest(unittest.TestCase):
    def test_basic_construction(self):
        r = Request(id="r1", arrival_time=1.5, prompt_len=10, decode_len=20)
        self.assertEqual(r.id, "r1")
        self.assertFalse(r.is_done())
        self.assertFalse(r.is_prefilled())
        self.assertIsNone(r.ttft)
        self.assertIsNone(r.end_to_end)

    def test_lifecycle(self):
        r = Request(id="r1", arrival_time=0.0, prompt_len=10, decode_len=20)
        r.prefill_done_at = 0.5
        self.assertTrue(r.is_prefilled())
        self.assertAlmostEqual(r.ttft, 0.5)
        r.decode_completed_at = 2.5
        self.assertTrue(r.is_done())
        self.assertAlmostEqual(r.end_to_end, 2.5)


class TestPoissonTrace(unittest.TestCase):
    def test_count(self):
        trace = generate_poisson_trace(50, 5.0, (10, 100), (5, 50), seed=42)
        self.assertEqual(len(trace), 50)

    def test_arrivals_sorted(self):
        trace = generate_poisson_trace(100, 3.0, (10, 50), (5, 30), seed=1)
        for a, b in zip(trace, trace[1:]):
            self.assertLessEqual(a.arrival_time, b.arrival_time)

    def test_deterministic_with_seed(self):
        a = generate_poisson_trace(20, 5.0, (10, 100), (5, 50), seed=7)
        b = generate_poisson_trace(20, 5.0, (10, 100), (5, 50), seed=7)
        for ra, rb in zip(a, b):
            self.assertEqual(ra.arrival_time, rb.arrival_time)
            self.assertEqual(ra.prompt_len, rb.prompt_len)
            self.assertEqual(ra.decode_len, rb.decode_len)

    def test_lens_in_range(self):
        trace = generate_poisson_trace(100, 5.0, (10, 50), (5, 30), seed=2)
        for r in trace:
            self.assertGreaterEqual(r.prompt_len, 10)
            self.assertLessEqual(r.prompt_len, 50)
            self.assertGreaterEqual(r.decode_len, 5)
            self.assertLessEqual(r.decode_len, 30)


class TestBurstTrace(unittest.TestCase):
    def test_burst_included(self):
        trace = generate_burst_trace(
            n_base=10, base_rate_per_sec=2.0,
            burst_at=5.0, burst_size=20,
            prompt_lens=(10, 20), decode_lens=(5, 15),
            seed=42,
        )
        self.assertEqual(len(trace), 30)
        # Count arrivals near burst_at
        near_burst = [r for r in trace if abs(r.arrival_time - 5.0) < 0.01]
        self.assertEqual(len(near_burst), 20)


if __name__ == "__main__":
    unittest.main()