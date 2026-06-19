"""Event types and heap helpers for the discrete event loop.

Events are ordered by (time, type, sequence). Sequence is a monotonic
counter assigned at construction, so same-time events are ordered
deterministically in the order they were created — which is usually
the order the engine wants them processed.

`request_id` is payload (NOT in the ordering key).
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any


class EventType(IntEnum):
    # Integer values define the tiebreak order at the same timestamp:
    # arrivals handled before prefill completions before decode completions.
    REQUEST_ARRIVAL = 0
    PREFILL_COMPLETE = 1
    DECODE_STEP_COMPLETE = 2


_counter = [0]


def _next_seq() -> int:
    _counter[0] += 1
    return _counter[0]


@dataclass(order=True)
class Event:
    time: float
    type: EventType = field(compare=True)
    seq: int = field(compare=True, default=0)
    request_id: str = field(compare=False, default="")
    payload: dict[str, Any] = field(compare=False, default_factory=dict)


def push(heap: list[Event], event: Event) -> None:
    if event.seq == 0:
        event.seq = _next_seq()
    heapq.heappush(heap, event)


def pop(heap: list[Event]) -> Event:
    return heapq.heappop(heap)


def peek_time(heap: list[Event]) -> float | None:
    return heap[0].time if heap else None