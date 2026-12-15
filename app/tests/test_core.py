import threading
import time
import unittest

from concurrent_chatbot import (BoundedBuffer, BufferClosed, BufferFull, ChatRequest,
                                MockBackend, PoolClosed, State, WorkerPool)


def wait_until(condition, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.01)
    return False


class TrackingBackend:
    """Counts how many requests are inside stream() at the same time."""

    def __init__(self, work=0.1):
        self.work = work
        self.lock = threading.Lock()
        self.active = 0
        self.max_active = 0
        self.calls = 0

    def stream(self, prompt, cancel_event):
        with self.lock:
            self.calls += 1
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            cancel_event.wait(self.work)
            yield "ok "
        finally:
            with self.lock:
                self.active -= 1


class SlowBackend:
    def __init__(self, chunks=200, delay=0.05):
        self.chunks, self.delay = chunks, delay

    def stream(self, prompt, cancel_event):
        for _ in range(self.chunks):
            if cancel_event.wait(self.delay):
                return
            yield "x "


class FailingBackend:
    def stream(self, prompt, cancel_event):
        if prompt == "boom":
            raise RuntimeError("backend exploded")
        yield "fine "


class BufferTests(unittest.TestCase):
    def test_no_items_lost_or_duplicated(self):
        buf = BoundedBuffer(5)
        produced, consumed = [], []
        lock = threading.Lock()

        def producer(base):
            for i in range(100):
                buf.put(base + i)

        def consumer():
            while True:
                try:
                    item = buf.get()
                except BufferClosed:
                    return
                with lock:
                    consumed.append(item)

        producers = [threading.Thread(target=producer, args=(n * 1000,)) for n in range(4)]
        consumers = [threading.Thread(target=consumer) for _ in range(3)]
        for t in producers + consumers:
            t.start()
        for t in producers:
            t.join()
        buf.close()
        for t in consumers:
            t.join()
        expected = sorted(n * 1000 + i for n in range(4) for i in range(100))
        self.assertEqual(sorted(consumed), expected)

    def test_put_times_out_when_full(self):
        buf = BoundedBuffer(1)
        buf.put("a")
        with self.assertRaises(BufferFull):
            buf.put("b", timeout=0.05)


class PoolTests(unittest.TestCase):
    def make_pool(self, backend, **kw):
        pool = WorkerPool(backend=backend, **kw).start()
        self.addCleanup(pool.shutdown, True, True, 3)
        return pool

    def test_all_requests_complete(self):
        pool = self.make_pool(MockBackend(0.01, 0.005), num_workers=4, queue_size=4)
        reqs = [pool.submit(ChatRequest(f"s{i % 3}", f"q{i}")) for i in range(20)]
        for r in reqs:
            self.assertTrue(r.wait(5))
            self.assertEqual(r.state, State.DONE)
            self.assertIn(r.prompt, r.text)

    def test_state_order(self):
        pool = self.make_pool(MockBackend(0.01, 0.005), num_workers=1)
        seen = []
        pool.add_state_listener(lambda req, old, new: seen.append(new))
        req = pool.submit(ChatRequest("s", "hi"))
        self.assertTrue(req.wait(3))
        self.assertEqual(seen, [State.QUEUED, State.WAITING, State.RUNNING, State.DONE])

    def test_queue_is_bounded(self):
        pool = self.make_pool(SlowBackend(chunks=100, delay=0.05), num_workers=1, queue_size=1)
        pool.submit(ChatRequest("s", "one"))
        pool.submit(ChatRequest("s", "two"), timeout=2)  # waits for the worker to take "one"
        with self.assertRaises(BufferFull):
            pool.submit(ChatRequest("s", "three"), timeout=0.05)

    def test_cancel_queued_request_never_reaches_backend(self):
        backend = TrackingBackend(work=0.3)
        pool = self.make_pool(backend, num_workers=1, queue_size=4)
        pool.submit(ChatRequest("s", "first"))
        second = pool.submit(ChatRequest("s", "second"))
        pool.cancel(second)
        self.assertEqual(second.state, State.CANCELLED)
        time.sleep(0.6)
        self.assertEqual(backend.calls, 1)

    def test_cancel_running_request(self):
        pool = self.make_pool(SlowBackend(), num_workers=1)
        req = pool.submit(ChatRequest("s", "long"))
        self.assertTrue(wait_until(lambda: req.state == State.RUNNING))
        pool.cancel(req)
        self.assertTrue(req.wait(2))
        self.assertEqual(req.state, State.CANCELLED)

    def test_concurrency_limit_is_respected(self):
        backend = TrackingBackend(work=0.1)
        pool = self.make_pool(backend, num_workers=6, queue_size=16, max_concurrent_backend=2)
        reqs = [pool.submit(ChatRequest("s", f"q{i}")) for i in range(12)]
        for r in reqs:
            self.assertTrue(r.wait(5))
        self.assertLessEqual(backend.max_active, 2)
        self.assertEqual(backend.max_active, 2)

    def test_timeout(self):
        pool = self.make_pool(SlowBackend(chunks=100, delay=0.05), num_workers=1)
        req = pool.submit(ChatRequest("s", "slow", timeout=0.2))
        self.assertTrue(req.wait(3))
        self.assertEqual(req.state, State.TIMED_OUT)

    def test_failure_does_not_kill_worker(self):
        pool = self.make_pool(FailingBackend(), num_workers=1)
        bad = pool.submit(ChatRequest("s", "boom"))
        good = pool.submit(ChatRequest("s", "hello"))
        self.assertTrue(bad.wait(3) and good.wait(3))
        self.assertEqual(bad.state, State.FAILED)
        self.assertIn("exploded", bad.error)
        self.assertEqual(good.state, State.DONE)

    def test_graceful_shutdown_finishes_queued_work(self):
        pool = WorkerPool(MockBackend(0.01, 0.005), num_workers=2, queue_size=8).start()
        reqs = [pool.submit(ChatRequest("s", f"q{i}")) for i in range(6)]
        pool.shutdown(wait=True, timeout=5)
        self.assertTrue(all(r.state == State.DONE for r in reqs))
        self.assertTrue(all(not t.is_alive() for t in pool._threads))
        with self.assertRaises(PoolClosed):
            pool.submit(ChatRequest("s", "late"))

    def test_shutdown_can_cancel_pending(self):
        pool = WorkerPool(SlowBackend(), num_workers=1, queue_size=8).start()
        reqs = [pool.submit(ChatRequest("s", f"q{i}")) for i in range(4)]
        time.sleep(0.2)
        pool.shutdown(cancel_pending=True, wait=True, timeout=5)
        self.assertTrue(all(r.state == State.CANCELLED for r in reqs))
        self.assertTrue(all(not t.is_alive() for t in pool._threads))


if __name__ == "__main__":
    unittest.main()
