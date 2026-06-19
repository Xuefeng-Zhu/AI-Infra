"""The discrete-event simulator engine.

Approach: hybrid event-driven / synchronous-decode.

The heap holds REQUEST_ARRIVAL and PREFILL_COMPLETE events (sparse, real
events). Between heap events, we SYNCHRONOUSLY run decode steps in a tight
loop until either:
  - all running requests finish
  - the next heap event would fire (i.e. the next arrival or prefill complete)

This avoids the "stale decode sentinel" complexity entirely: decode steps
are not events, they're synchronous loops that consume time on the timeline.

The scheduler is called after every heap event (and after each decode
step in the inner loop) to decide what to admit next.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from heapq import heappop, heappush

from infersim.event import Event, EventType, _next_seq
from infersim.gpu import Gpu, decode_step_seconds, kv_blocks_for_request
from infersim.request import Request
from infersim.schedulers import Scheduler, SchedulerState, StepDecision


@dataclass
class SimResult:
    scenario: str
    policy: str
    seed: int
    requests: list[Request] = field(default_factory=list)
    kv_timeline: list[tuple[float, float]] = field(default_factory=list)
    end_time: float = 0.0

    def done_requests(self) -> list[Request]:
        return [r for r in self.requests if r.is_done()]


def run(
    scheduler: Scheduler,
    requests: list[Request],
    gpu: Gpu,
    scenario: str,
    seed: int,
    sample_kv_every: float = 0.1,
) -> SimResult:
    gpu.reset()
    heap: list[Event] = []
    pending: list[Request] = []
    running: list[Request] = []
    requests_by_id = {r.id: r for r in requests}
    result = SimResult(scenario=scenario, policy=scheduler.name, seed=seed, requests=list(requests))
    now = 0.0
    next_sample = 0.0

    def sample_kv() -> None:
        nonlocal next_sample
        while next_sample <= now:
            result.kv_timeline.append((next_sample, gpu.kv_used_pct()))
            next_sample += sample_kv_every

    def ask_scheduler() -> StepDecision:
        if not pending and not running:
            return StepDecision([], now, now, True)
        return scheduler.step(SchedulerState(now=now, pending=pending, running=running, gpu=gpu))

    def admit(decision: StepDecision) -> None:
        for r in decision.admit:
            blocks = kv_blocks_for_request(gpu, r.prompt_len, decode_so_far=0)
            if gpu.try_allocate(blocks):
                r.kv_blocks_held = blocks
                if r in pending:
                    pending.remove(r)
                running.append(r)
                heappush(heap, Event(
                    time=decision.prefill_complete_at,
                    type=EventType.PREFILL_COMPLETE,
                    seq=_next_seq(),
                    request_id=r.id,
                ))

    def run_decode_until_next_event() -> None:
        """Synchronously advance decode steps until something interrupts.

        Interrupts:
          - all running requests finished
          - next heap event is sooner than one more decode step
        """
        nonlocal now, running
        while running:
            active = [r for r in running if r.is_prefilled()]
            n_active = len(active)
            if n_active == 0:
                break  # nothing to decode; let the next prefill complete fire
            t_step = decode_step_seconds(gpu, n_active)
            next_heap_time = heap[0].time if heap else None
            # If a heap event fires before we finish this decode step, stop
            # and let it run first (to process arrivals/prefill completions).
            if next_heap_time is not None and next_heap_time < now + t_step:
                # We can't reach next_heap_time from a step boundary without
                # overshooting. Simulate: advance to next_heap_time; this
                # effectively means we wait (no decode step completes here).
                # For our cost model, the simplest correct thing is to break
                # out and let the heap event fire; the decode step resumes
                # after. This slightly undercounts decode progress but keeps
                # the engine from jumping past heap events.
                break
            # Advance the wall clock by one decode step
            now += t_step
            # Advance each prefilled running request by one token
            for r in active:
                r.tokens_generated += 1
                new_blocks = kv_blocks_for_request(gpu, r.prompt_len, r.tokens_generated)
                delta = new_blocks - r.kv_blocks_held
                if delta > 0 and gpu.try_allocate(delta):
                    r.kv_blocks_held = new_blocks
            # Remove finished requests
            still: list[Request] = []
            for r in running:
                if r.tokens_generated >= r.decode_len:
                    r.decode_completed_at = now
                    gpu.release(r.kv_blocks_held)
                    r.kv_blocks_held = 0
                else:
                    still.append(r)
            running = still
            sample_kv()
            # Ask scheduler if we should admit anyone (and check we have room)
            decision = ask_scheduler()
            if decision.admit and decision.prefill_complete_at > now:
                admit(decision)

    # Pre-load arrivals
    for r in requests:
        heappush(heap, Event(
            time=r.arrival_time, type=EventType.REQUEST_ARRIVAL,
            seq=_next_seq(), request_id=r.id,
        ))

    while heap:
        ev = heappop(heap)
        now = ev.time
        if now > result.end_time:
            result.end_time = now
        sample_kv()

        if ev.type == EventType.REQUEST_ARRIVAL:
            r = requests_by_id[ev.request_id]
            if r not in pending and r not in running:
                pending.append(r)
            decision = ask_scheduler()
            admit(decision)

        elif ev.type == EventType.PREFILL_COMPLETE:
            r = requests_by_id.get(ev.request_id)
            if r is not None and r in running and r.prefill_done_at is None:
                r.prefill_done_at = now
                r.decode_started_at = now
            # Admit more if KV allows
            decision = ask_scheduler()
            admit(decision)

        # Decode steps run synchronously between heap events
        run_decode_until_next_event()

    result.kv_timeline.append((now, gpu.kv_used_pct()))
    result.end_time = max(result.end_time, now)
    return result