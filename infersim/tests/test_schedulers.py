"""Tests for the scheduler policies."""
import unittest

from infersim.gpu import Gpu
from infersim.request import Request
from infersim.schedulers import (
    NaiveBatch, ContinuousFCFS, ContinuousSJF, SchedulerState, StepDecision,
)


def make_test_gpu(kv_blocks: int = 1024) -> Gpu:
    return Gpu(
        name="toy",
        peak_compute_flops=3.12e14,
        peak_memory_bandwidth_bytes_per_sec=1.5e12,
        kv_cache_blocks=kv_blocks,
        block_bytes=4096,
        model_dim=4096,
        model_weights_bytes=14 * 1024**3,
    )


class TestNaiveBatch(unittest.TestCase):
    def test_waits_until_full(self):
        s = NaiveBatch(max_batch_size=3)
        gpu = make_test_gpu()
        pending = [Request(id=f"r{i}", arrival_time=i*0.1, prompt_len=10, decode_len=5) for i in range(2)]
        state = SchedulerState(now=0.0, pending=pending, running=[], gpu=gpu)
        d = s.step(state)
        self.assertTrue(d.noop, "should wait with 2 < max_batch_size=3")

    def test_admits_when_full(self):
        s = NaiveBatch(max_batch_size=3)
        gpu = make_test_gpu()
        pending = [Request(id=f"r{i}", arrival_time=i*0.1, prompt_len=10, decode_len=5) for i in range(3)]
        state = SchedulerState(now=0.0, pending=pending, running=[], gpu=gpu)
        d = s.step(state)
        self.assertFalse(d.noop)
        self.assertEqual(len(d.admit), 3)

    def test_running_estimates_steps_to_slowest(self):
        s = NaiveBatch(max_batch_size=3)
        gpu = make_test_gpu()
        running = [
            Request(id="r0", arrival_time=0, prompt_len=10, decode_len=10, tokens_generated=0),
            Request(id="r1", arrival_time=0, prompt_len=10, decode_len=20, tokens_generated=0),
            Request(id="r2", arrival_time=0, prompt_len=10, decode_len=5, tokens_generated=0),
        ]
        state = SchedulerState(now=0.0, pending=[], running=running, gpu=gpu)
        d = s.step(state)
        self.assertGreater(d.next_decode_step_at, 0)


class TestContinuousFCFS(unittest.TestCase):
    def test_admits_one_per_step(self):
        s = ContinuousFCFS(max_batch_size=8)
        gpu = make_test_gpu()
        pending = [
            Request(id="r0", arrival_time=0.1, prompt_len=10, decode_len=5),
            Request(id="r1", arrival_time=0.2, prompt_len=10, decode_len=5),
        ]
        state = SchedulerState(now=0.5, pending=pending, running=[], gpu=gpu)
        d = s.step(state)
        self.assertEqual(len(d.admit), 1)
        self.assertEqual(d.admit[0].id, "r0", "FCFS should pick oldest")

    def test_picks_oldest(self):
        s = ContinuousFCFS(max_batch_size=8)
        gpu = make_test_gpu()
        pending = [
            Request(id="r_new", arrival_time=1.0, prompt_len=10, decode_len=5),
            Request(id="r_old", arrival_time=0.1, prompt_len=10, decode_len=5),
        ]
        state = SchedulerState(now=2.0, pending=pending, running=[], gpu=gpu)
        d = s.step(state)
        self.assertEqual(d.admit[0].id, "r_old")


class TestContinuousSJF(unittest.TestCase):
    def test_picks_shortest(self):
        s = ContinuousSJF(max_batch_size=8)
        gpu = make_test_gpu()
        pending = [
            Request(id="r_long", arrival_time=0.1, prompt_len=10, decode_len=500),
            Request(id="r_short", arrival_time=0.5, prompt_len=10, decode_len=5),
        ]
        state = SchedulerState(now=1.0, pending=pending, running=[], gpu=gpu)
        d = s.step(state)
        self.assertEqual(d.admit[0].id, "r_short")

    def test_respects_kv_budget(self):
        # Tiny KV cache — no request can fit
        s = ContinuousSJF(max_batch_size=8)
        gpu = make_test_gpu(kv_blocks=1)  # not enough for any request
        pending = [Request(id="r0", arrival_time=0.0, prompt_len=10, decode_len=5)]
        state = SchedulerState(now=0.0, pending=pending, running=[], gpu=gpu)
        d = s.step(state)
        self.assertEqual(d.admit, [], "should not admit if KV budget is insufficient")


if __name__ == "__main__":
    unittest.main()