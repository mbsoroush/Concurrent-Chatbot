"""A bounded buffer built from a Lock and two Condition variables.

This is the classic producer-consumer problem. We write it by hand (instead of
using queue.Queue) so every OS idea is visible:

* one mutex (Lock) protects the shared deque
* `not_full`  : producers sleep here while the buffer is full
* `not_empty` : consumers sleep here while the buffer is empty
* every wait() sits inside a `while` loop, because a woken thread must
  re-check the condition (another thread may have got there first)

Scheduling policy: by default items leave in arrival order (FIFO). Pass
`key=` to choose another order: the item with the SMALLEST key leaves first
(a priority queue). Equal keys still leave in arrival order.
"""
from __future__ import annotations

import heapq
import itertools
import threading
import time
from typing import Any, Callable, List, Optional, Tuple


class BufferFull(Exception):
    """put() waited for free space and ran out of time."""


class BufferClosed(Exception):
    """The buffer was closed (and, for get(), is also empty)."""


class BoundedBuffer:
    def __init__(self, capacity: int, key: Optional[Callable[[Any], Any]] = None) -> None:
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self._capacity = capacity
        self._key = key if key is not None else (lambda item: 0)  # constant key = FIFO
        self._arrival = itertools.count()  # only used while holding the lock
        self._items: List[Tuple[Any, int, Any]] = []  # heap of (key, arrival, item)
        self._lock = threading.Lock()
        self._not_full = threading.Condition(self._lock)
        self._not_empty = threading.Condition(self._lock)
        self._closed = False

    def put(self, item: Any, timeout: Optional[float] = None) -> None:
        """Add an item, sleeping while the buffer is full."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._not_full:  # acquires the shared lock
            while len(self._items) >= self._capacity and not self._closed:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    raise BufferFull("buffer is full")
                self._not_full.wait(remaining)  # releases the lock while asleep
            if self._closed:
                raise BufferClosed("buffer is closed")
            heapq.heappush(self._items, (self._key(item), next(self._arrival), item))
            self._not_empty.notify()  # wake one sleeping consumer

    def get(self) -> Any:
        """Remove the next item per the policy, sleeping while the buffer is empty.

        After close(), remaining items can still be taken; once the buffer is
        empty, BufferClosed is raised so consumers know to exit.
        """
        with self._not_empty:
            while not self._items and not self._closed:
                self._not_empty.wait()
            if self._items:
                _, _, item = heapq.heappop(self._items)
                self._not_full.notify()  # wake one sleeping producer
                return item
            raise BufferClosed("buffer is closed and empty")

    def close(self) -> None:
        """Refuse new items and wake every sleeping thread."""
        with self._lock:
            self._closed = True
            self._not_full.notify_all()
            self._not_empty.notify_all()

    def size(self) -> int:
        with self._lock:
            return len(self._items)
