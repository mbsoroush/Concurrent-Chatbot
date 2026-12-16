"""One chat request and its life cycle (a small state machine).

QUEUED -> WAITING -> RUNNING -> DONE
   |         |          |-----> FAILED / TIMED_OUT / CANCELLED
   |         '----------------> CANCELLED
   '--------------------------> CANCELLED

* QUEUED   : sitting in the bounded buffer
* WAITING  : a worker took it and waits for a backend permit (semaphore)
* RUNNING  : the backend is streaming the reply
"""
from __future__ import annotations

import enum
import threading
import time
from typing import Dict, Iterable, List, Optional


class State(enum.Enum):
    QUEUED = "queued"
    WAITING = "waiting"
    RUNNING = "running"
    DONE = "done"
    CANCELLED = "cancelled"
    FAILED = "failed"
    TIMED_OUT = "timed_out"


TERMINAL = frozenset({State.DONE, State.CANCELLED, State.FAILED, State.TIMED_OUT})
ACTIVE = frozenset({State.QUEUED, State.WAITING, State.RUNNING})

_id_lock = threading.Lock()
_next = 0


def _new_id() -> int:
    # Two threads doing "_next += 1" at once could get the same number
    # (a read-modify-write race), so the counter is protected by a lock.
    global _next
    with _id_lock:
        _next += 1
        return _next


class ChatRequest:
    def __init__(self, session_id: str, prompt: str, timeout: Optional[float] = None,
                 priority: float = 0, messages: Optional[List[dict]] = None) -> None:
        self.id = _new_id()
        self.session_id = session_id
        self.prompt = prompt
        self.messages = messages  # full chat history sent to real models (None = just the prompt)
        self.priority = priority  # smaller = more urgent (used by priority scheduling)
        self.timeout = timeout  # seconds of streaming time allowed (None = no limit)
        self.cancel_event = threading.Event()  # set = "please stop"
        self.error: Optional[str] = None
        self.worker_name: Optional[str] = None

        self._lock = threading.Lock()
        self._state = State.QUEUED
        self._done = threading.Event()
        self._parts: List[str] = []

        self.created_at = time.monotonic()
        self.started_at: Optional[float] = None  # left the queue
        self.first_token_at: Optional[float] = None
        self.finished_at: Optional[float] = None

    @property
    def state(self) -> State:
        with self._lock:
            return self._state

    @property
    def text(self) -> str:
        with self._lock:
            return "".join(self._parts)

    def transition(self, expected: Iterable[State], new: State) -> Optional[State]:
        """Atomic compare-and-set on the state.

        Moves to `new` only if the current state is in `expected`, and returns
        the previous state (or None if the move was refused). Cancel, timeout
        and completion can race; exactly one of them wins because the check
        and the change happen under one lock.
        """
        expected = frozenset(expected)
        with self._lock:
            if self._state not in expected:
                return None
            old = self._state
            self._state = new
            now = time.monotonic()
            if old is State.QUEUED and self.started_at is None:
                self.started_at = now
            if new in TERMINAL:
                self.finished_at = now
                self._done.set()
            return old

    def append_chunk(self, text: str) -> None:
        with self._lock:
            if self.first_token_at is None:
                self.first_token_at = time.monotonic()
            self._parts.append(text)

    def wait(self, timeout: Optional[float] = None) -> bool:
        """Block until the request reaches a final state."""
        return self._done.wait(timeout)

    def metrics(self) -> Dict[str, Optional[float]]:
        with self._lock:
            def gap(a: Optional[float], b: Optional[float]) -> Optional[float]:
                return None if a is None or b is None else round(b - a, 3)

            return {
                "queue_wait": gap(self.created_at, self.started_at),
                "time_to_first_token": gap(self.created_at, self.first_token_at),
                "total": gap(self.created_at, self.finished_at),
            }
