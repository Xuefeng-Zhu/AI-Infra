"""Scheduling policies.

All schedulers follow the same interface:

    step(state) -> StepDecision

`state` is a `SchedulerState` snapshot (immutable from the scheduler's POV).
`StepDecision` says what to do this step: which requests to admit from
`pending` to `running`, and what the engine should time as the next step.

NaiveBatch — wait until the batch is full, then run all requests to
completion before admitting new ones. This is the *bad* baseline; it
shows how badly GPU underutilization hurts.

ContinuousBatch — every step, run all `running` requests through one
decode token. When a request finishes, release its KV. If `pending` is
non-empty and there's KV budget, promote one pending request through
prefill (this costs an entire prefill step but then it joins the batch
on the NEXT decode step).

FCFS — picks oldest-arrival pending to admit first.
SJF   — picks shortest-decode pending to admit first. SJF minimizes
        average latency but can starve long requests; vLLM uses FCFS
        by default for fairness.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from infersim.gpu import Gpu, kv_blocks_for_request
from infersim.request import Request


@dataclass
class SchedulerState:
    now: float
    pending: list[Request]
    running: list[Request]
    gpu: Gpu


@dataclass
class StepDecision:
    """What to do this step.

    `admit` are the requests to promote from pending -> running (we will
    spend prefill time on them BEFORE issuing the next decode step).
    `prefill_complete_at` is the wall-clock time at which the admitted
    requests finish prefill and become eligible for the next decode step.
    `next_decode_step_at` is the wall-clock time at which the running
    batch's next decode step completes (one token per active seq).
    `noop` is true when no work is scheduled (engine should advance time
    to the next arrival).
    """
    admit: list[Request]
    prefill_complete_at: float
    next_decode_step_at: float
    noop: bool


class Scheduler(Protocol):
    name: str

    def step(self, state: SchedulerState) -> StepDecision:
        ...


# ---------------------------------------------------------------------------
# NaiveBatch
# ---------------------------------------------------------------------------

class NaiveBatch:
    """Wait until batch is full, then run all to completion."""

    name = "naive"

    def __init__(self, max_batch_size: int):
        self.max_batch_size = max_batch_size

    def step(self, state: SchedulerState) -> StepDecision:
        # Already running: keep going until all done.
        if state.running:
            # All running requests run together until the slowest finishes.
            # We model this as one mega-step whose cost = max decode steps
            # remaining across the batch, each costing decode_step_seconds.
            from infersim.gpu import decode_step_seconds
            n_active = len(state.running)
            t_per_step = decode_step_seconds(state.gpu, n_active)
            # Steps until slowest finishes
            remaining = [r.decode_len - r.tokens_generated for r in state.running]
            steps_needed = max(remaining)
            return StepDecision(
                admit=[],
                prefill_complete_at=state.now,
                next_decode_step_at=state.now + steps_needed * t_per_step,
                noop=False,
            )
        # Nothing running. Wait until we have enough pending to fill a batch.
        if len(state.pending) >= self.max_batch_size:
            admit = state.pending[:self.max_batch_size]
            # Prefill them all sequentially (each one costs a full prefill step)
            from infersim.gpu import prefill_step_seconds
            t = state.now
            for r in admit:
                blocks = kv_blocks_for_request(state.gpu, r.prompt_len, decode_so_far=0)
                secs, _ = prefill_step_seconds(state.gpu, r.prompt_len, blocks)
                t += secs
            return StepDecision(
                admit=admit,
                prefill_complete_at=t,
                next_decode_step_at=t,
                noop=False,
            )
        return StepDecision(
            admit=[],
            prefill_complete_at=state.now,
            next_decode_step_at=state.now,
            noop=True,
        )


# ---------------------------------------------------------------------------
# ContinuousBatch (and FCFS / SJF variants on top of it)
# ---------------------------------------------------------------------------

class _ContinuousBase:
    """Shared logic for continuous-batch schedulers.

    Each step:
      1. All `running` requests that have completed prefill do one decode
         token (memory-bandwidth-bound).
      2. Any request that finished this step is removed from running and
         has its KV blocks released.
      3. If pending is non-empty and KV budget allows, pick a pending request
         to admit (the policy decides which one). Admitted request is sent
         through prefill; this costs prefill seconds but the request joins
         the next decode step.
      4. The engine schedules the next decode step at `next_decode_step_at`.

    Note: only requests with `prefill_done_at` set count toward `n_active`
    for the per-step decode cost. Admitted-but-not-yet-prefilled requests
    are excluded from the bandwidth amortization pool.
    """

    name: str = "continuous"

    def __init__(self, max_batch_size: int):
        self.max_batch_size = max_batch_size

    def pick_pending(self, pending: list[Request]) -> Request | None:
        raise NotImplementedError

    def step(self, state: SchedulerState) -> StepDecision:
        from infersim.gpu import prefill_step_seconds, decode_step_seconds

        gpu = state.gpu
        # Only prefilled requests participate in decode this step
        active = [r for r in state.running if r.is_prefilled()]
        n_active = len(active)
        t_per_step = decode_step_seconds(gpu, n_active)

        # Pick the next pending to admit (if any can fit).
        # We admit up to ONE pending per step (the engine will prefill it
        # before the next decode step, so its KV pressure is bounded).
        admit: list[Request] = []
        if state.pending and len(state.running) < self.max_batch_size:
            candidate = self.pick_pending(state.pending)
            if candidate is not None:
                blocks_needed = kv_blocks_for_request(gpu, candidate.prompt_len, 0)
                if blocks_needed <= gpu.kv_free():
                    admit = [candidate]

        # Time to next decode step = one decode step for active + any prefill we did.
        if admit:
            r = admit[0]
            blocks = kv_blocks_for_request(gpu, r.prompt_len, 0)
            prefill_secs, _ = prefill_step_seconds(gpu, r.prompt_len, blocks)
        else:
            prefill_secs = 0.0

        # If there's nothing to do (no prefilled decode + no new admit), the
        # engine should wait for the next arrival; signal noop.
        if n_active == 0 and not admit:
            return StepDecision(
                admit=[],
                prefill_complete_at=state.now,
                next_decode_step_at=state.now,
                noop=True,
            )

        next_step = state.now + t_per_step + prefill_secs
        return StepDecision(
            admit=admit,
            prefill_complete_at=next_step if admit else state.now,
            next_decode_step_at=next_step,
            noop=False,
        )


class ContinuousFCFS(_ContinuousBase):
    """Continuous batching + oldest-pending-first admission."""
    name = "continuous_fcfs"

    def pick_pending(self, pending: list[Request]) -> Request | None:
        if not pending:
            return None
        # FCFS = oldest arrival_time first. Pending may not arrive sorted
        # (e.g. if a scheduler rejects and re-enqueues), so find the min.
        return min(pending, key=lambda r: r.arrival_time)


class ContinuousSJF(_ContinuousBase):
    """Continuous batching + shortest-decode-first admission."""
    name = "continuous_sjf"

    def pick_pending(self, pending: list[Request]) -> Request | None:
        if not pending:
            return None
        return min(pending, key=lambda r: r.decode_len)