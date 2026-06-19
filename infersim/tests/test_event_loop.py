"""Tests for event heap helpers."""
import unittest

from infersim.event import Event, EventType, push, pop, peek_time


class TestEventHeap(unittest.TestCase):
    def test_pop_order(self):
        heap = []
        push(heap, Event(time=2.0, type=EventType.REQUEST_ARRIVAL, request_id="r1"))
        push(heap, Event(time=1.0, type=EventType.REQUEST_ARRIVAL, request_id="r2"))
        push(heap, Event(time=3.0, type=EventType.REQUEST_ARRIVAL, request_id="r3"))
        self.assertEqual(pop(heap).time, 1.0)
        self.assertEqual(pop(heap).time, 2.0)
        self.assertEqual(pop(heap).time, 3.0)

    def test_same_time_arrivals_before_decodes(self):
        heap = []
        push(heap, Event(time=1.0, type=EventType.DECODE_STEP_COMPLETE, request_id="r1"))
        push(heap, Event(time=1.0, type=EventType.REQUEST_ARRIVAL, request_id="r1"))
        first = pop(heap)
        # At the same timestamp, REQUEST_ARRIVAL should be handled before
        # DECODE_STEP_COMPLETE so a newly arrived request can join the next
        # decode step rather than waiting a full cycle.
        self.assertEqual(first.type, EventType.REQUEST_ARRIVAL)

    def test_peek_empty(self):
        self.assertIsNone(peek_time([]))

    def test_payload_not_compared(self):
        # Two events with same time/type/id but different payload should be "equal"
        # for heap purposes; payload lives outside __lt__.
        e1 = Event(time=1.0, type=EventType.REQUEST_ARRIVAL, request_id="r1", payload={"a": 1})
        e2 = Event(time=1.0, type=EventType.REQUEST_ARRIVAL, request_id="r1", payload={"a": 2})
        # They compare equal under dataclass(order=True) ordering
        self.assertFalse(e1 < e2)
        self.assertFalse(e2 < e1)


if __name__ == "__main__":
    unittest.main()