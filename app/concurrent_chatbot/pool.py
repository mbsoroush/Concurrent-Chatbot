"""A worker pool that serves chat requests concurrently.

Pieces (each one is an OS idea):
* BoundedBuffer         -> producer-consumer queue between submitters and workers
* N worker threads      -> consumers that run requests
* BoundedSemaphore      -> at most `max_concurrent_backend` requests talk to the
                           model at the same time (like a limited resource)
* threading.Event       -> cooperative cancellation and timeouts
* per-request lock      -> atomic state changes (see ChatRequest.transition)
* clean shutdown        -> close the buffer, let workers drain, join threads

Listeners are called from worker threads. A GUI must not touch widgets from
there; it should pass the event to the GUI thread (Qt signals do that).
"""
from __future__ import annotations

import threading
import time
from typing import Callable, Dict, List, Optional

from .backends import MockBackend
from .buffer import BoundedBuffer, BufferClosed, BufferFull
from .chat_request import ACTIVE, TERMINAL, ChatRequest, State

__all__ = ["WorkerPool", "PoolClosed", "BufferFull"]

StateListener = Callable[[ChatRequest, Optional[State], State], None]
ChunkListener = Callable[[ChatRequest, str], None]


class PoolClosed(Exception):
    """submit() was called after shutdown() started."""


class WorkerPool:
    def __init__(
        self,
        backend=None,
        num_workers: int = 4,
        queue_size: int = 16,
        max_concurrent_backend: int = 2,
        name: str = "worker",
        key=None,
    ) -> None:
        """`key` picks the scheduling policy: None = FIFO, or a function
        request -> number where the smallest number runs first."""
        self._backend = backend if backend is not None else MockBackend()
        self._buffer = BoundedBuffer(queue_size, key=key)
        self._permits = threading.BoundedSemaphore(max_concurrent_backend)
        self._threads = [
            threading.Thread(target=self._worker_loop, name=f"{name}-{i + 1}", daemon=True)
            for i in range(num_workers)
        ]
        self._lock = threading.Lock()  # protects the fields below
        self._tracked: Dict[int, ChatRequest] = {}
        self._busy = 0
        self._state_listeners: List[StateListener] = []
        self._chunk_listeners: List[ChunkListener] = []
        self._started = False

    # ---- setup -------------------------------------------------------------
    def add_state_listener(self, fn: StateListener) -> None:
        with self._lock:
            self._state_listeners.append(fn)

    def add_chunk_listener(self, fn: ChunkListener) -> None:
        with self._lock:
            self._chunk_listeners.append(fn)

    def start(self) -> "WorkerPool":
        if self._started:
            raise RuntimeError("pool already started")
        self._started = True
        for t in self._threads:
            t.start()
        return self

    # ---- public API --------------------------------------------------------
    def submit(self, request: ChatRequest, timeout: Optional[float] = None) -> ChatRequest:
        """Queue a request. Blocks while the queue is full.

        Raises BufferFull if `timeout` passes first, PoolClosed after shutdown.
        """
        with self._lock:
            self._tracked[request.id] = request
        self._notify_state(request, None, State.QUEUED)
        try:
            self._buffer.put(request, timeout)
        except BufferFull:
            self._reject(request)
            raise
        except BufferClosed:
            self._reject(request)
            raise PoolClosed("pool is shut down") from None
        return request

    def cancel(self, request: ChatRequest) -> None:
        """Ask a request to stop. Queued requests cancel at once; running
        ones stop at the next chunk (cooperative cancellation)."""
        request.cancel_event.set()
        old = request.transition({State.QUEUED}, State.CANCELLED)
        if old is not None:
            self._untrack(request)
            self._notify_state(request, old, State.CANCELLED)

    def shutdown(self, cancel_pending: bool = False, wait: bool = True,
                 timeout: Optional[float] = None) -> None:
        """Stop accepting work. By default workers finish everything already
        queued (graceful); with cancel_pending=True unfinished work is cancelled."""
        self._buffer.close()
        if cancel_pending:
            with self._lock:
                pending = list(self._tracked.values())
            for req in pending:
                self.cancel(req)
        if wait:
            for t in self._threads:
                if t.is_alive():
                    t.join(timeout)

    def snapshot(self) -> Dict[str, int]:
        with self._lock:
            busy = self._busy
        return {"workers": len(self._threads), "busy": busy, "queued": self._buffer.size()}

    # ---- worker side ---------------------------------------------------------
    def _worker_loop(self) -> None:
        while True:
            try:
                request = self._buffer.get()  # sleeps while the queue is empty
            except BufferClosed:
                return  # closed and drained: the thread ends
            with self._lock:
                self._busy += 1
            try:
                self._handle(request)
            finally:
                with self._lock:
                    self._busy -= 1

    def _handle(self, req: ChatRequest) -> None:
        old = req.transition({State.QUEUED}, State.WAITING)
        if old is None:
            return  # cancelled while it sat in the queue
        req.worker_name = threading.current_thread().name
        self._notify_state(req, old, State.WAITING)

        got_permit = False
        try:
            # Poll with a short timeout so a cancel is noticed while waiting.
            while not got_permit:
                if req.cancel_event.is_set():
                    self._finish(req, State.CANCELLED)
                    return
                got_permit = self._permits.acquire(timeout=0.05)
            old = req.transition({State.WAITING}, State.RUNNING)
            if old is None:
                return
            self._notify_state(req, old, State.RUNNING)
            self._stream(req)
        except Exception as exc:  # a failing request must not kill the worker
            req.error = repr(exc)
            self._finish(req, State.FAILED)
        finally:
            if got_permit:
                self._permits.release()

    def _stream(self, req: ChatRequest) -> None:
        deadline = None if req.timeout is None else time.monotonic() + req.timeout
        # Backends that need the whole conversation implement stream_request(req);
        # simple ones only implement stream(prompt, cancel_event).
        stream_request = getattr(self._backend, "stream_request", None)
        if stream_request is not None:
            stream = iter(stream_request(req))
        else:
            stream = iter(self._backend.stream(req.prompt, req.cancel_event))
        try:
            for chunk in stream:
                if req.cancel_event.is_set():
                    self._finish(req, State.CANCELLED)
                    return
                if deadline is not None and time.monotonic() > deadline:
                    self._finish(req, State.TIMED_OUT)
                    req.cancel_event.set()  # tell the backend to stop too
                    return
                req.append_chunk(chunk)
                self._notify_chunk(req, chunk)
            if req.cancel_event.is_set():
                self._finish(req, State.CANCELLED)
            else:
                self._finish(req, State.DONE)
        finally:
            close = getattr(stream, "close", None)
            if close:
                close()

    # ---- helpers ---------------------------------------------------------------
    def _finish(self, req: ChatRequest, new: State) -> None:
        old = req.transition(ACTIVE, new)  # only the first finisher wins
        if old is not None:
            self._untrack(req)
            self._notify_state(req, old, new)

    def _reject(self, req: ChatRequest) -> None:
        old = req.transition({State.QUEUED}, State.CANCELLED)
        self._untrack(req)
        if old is not None:
            self._notify_state(req, old, State.CANCELLED)

    def _untrack(self, req: ChatRequest) -> None:
        with self._lock:
            self._tracked.pop(req.id, None)

    def _notify_state(self, req: ChatRequest, old: Optional[State], new: State) -> None:
        with self._lock:
            listeners = list(self._state_listeners)  # copy, call outside the lock
        for fn in listeners:
            try:
                fn(req, old, new)
            except Exception:
                pass  # a broken listener must not break the worker

    def _notify_chunk(self, req: ChatRequest, chunk: str) -> None:
        with self._lock:
            listeners = list(self._chunk_listeners)
        for fn in listeners:
            try:
                fn(req, chunk)
            except Exception:
                pass
