"""Chat sessions on top of the worker pool.

Keeps one message history per chat tab and allows only ONE unfinished request
per tab (a second message would otherwise run in parallel with the first and
the replies could arrive out of order). Different tabs run concurrently.

The history is shared between the GUI thread and the worker threads, so every
access goes through one lock. The lock is NOT held while submitting to the
pool, because submit() can block when the queue is full and that would freeze
every other chat.

Register the controller BEFORE any GUI listener on the pool: listeners run in
registration order, so the history is already updated when the GUI hears that
a request finished.
"""
from __future__ import annotations

import threading
from typing import Dict, List, Optional

from .chat_request import TERMINAL, ChatRequest, State
from .pool import BufferFull, PoolClosed, WorkerPool

__all__ = ["ChatController", "BufferFull", "PoolClosed"]


class ChatController:
    def __init__(self, pool: WorkerPool, max_history: int = 20) -> None:
        self._pool = pool
        self._max_history = max_history
        self._lock = threading.Lock()
        self._history: Dict[str, List[Dict[str, str]]] = {}
        self._inflight: Dict[str, ChatRequest] = {}
        pool.add_state_listener(self._on_state)

    def send(self, session_id: str, text: str, timeout: Optional[float] = None,
             priority: float = 0) -> Optional[ChatRequest]:
        """Queue a message. Returns None if this chat is still waiting for its
        previous reply. Raises BufferFull / PoolClosed if it cannot be queued."""
        with self._lock:
            if session_id in self._inflight:
                return None
            request = ChatRequest(session_id, text, timeout=timeout, priority=priority)
            self._inflight[session_id] = request
            history = self._history.setdefault(session_id, [])
            history.append({"role": "user", "content": text})
            request.messages = [dict(m) for m in history]  # a snapshot for the backend
        try:
            self._pool.submit(request, timeout=0.5)  # outside the lock
        except (BufferFull, PoolClosed):
            with self._lock:
                self._inflight.pop(session_id, None)
                self._drop_last_user_message(session_id)
            raise
        return request

    def cancel(self, session_id: str) -> None:
        with self._lock:
            request = self._inflight.get(session_id)
        if request is not None:
            self._pool.cancel(request)

    def is_busy(self, session_id: str) -> bool:
        with self._lock:
            return session_id in self._inflight

    def history(self, session_id: str) -> List[Dict[str, str]]:
        with self._lock:
            return [dict(m) for m in self._history.get(session_id, [])]  # a copy

    def clear(self, session_id: str) -> None:
        with self._lock:
            if session_id not in self._inflight:
                self._history.pop(session_id, None)

    # ---- called from worker threads -------------------------------------------
    def _on_state(self, request: ChatRequest, old: Optional[State], new: State) -> None:
        if new not in TERMINAL:
            return
        with self._lock:
            if self._inflight.get(request.session_id) is not request:
                return
            del self._inflight[request.session_id]
            if new is State.DONE:
                messages = self._history.setdefault(request.session_id, [])
                messages.append({"role": "assistant", "content": request.text})
                self._trim(messages)
            else:
                self._drop_last_user_message(request.session_id)  # unanswered

    def _drop_last_user_message(self, session_id: str) -> None:
        messages = self._history.get(session_id)
        if messages and messages[-1]["role"] == "user":
            messages.pop()

    def _trim(self, messages: List[Dict[str, str]]) -> None:
        del messages[:-self._max_history]
        while messages and messages[0]["role"] != "user":
            messages.pop(0)  # never start a history with an orphan reply
