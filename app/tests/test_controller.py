import threading
import time
import unittest

from concurrent_chatbot import (BufferFull, ChatController, MockBackend, State, WorkerPool)


class SlowBackend:
    def stream(self, prompt, cancel_event):
        for _ in range(200):
            if cancel_event.wait(0.05):
                return
            yield "x "


def wait_until(condition, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.01)
    return False


class ControllerTests(unittest.TestCase):
    def make(self, backend, **kw):
        pool = WorkerPool(backend, **kw).start()
        self.addCleanup(pool.shutdown, True, True, 3)
        return pool, ChatController(pool, max_history=kw.pop("max_history", 20))

    def test_reply_is_added_to_history(self):
        pool, chat = self.make(MockBackend(0.01, 0.005))
        req = chat.send("a", "hello")
        self.assertTrue(req.wait(3))
        self.assertTrue(wait_until(lambda: not chat.is_busy("a")))
        history = chat.history("a")
        self.assertEqual([m["role"] for m in history], ["user", "assistant"])
        self.assertEqual(history[1]["content"], req.text)

    def test_second_message_is_refused_while_busy(self):
        pool, chat = self.make(SlowBackend())
        first = chat.send("a", "one")
        self.assertIsNotNone(first)
        self.assertIsNone(chat.send("a", "two"))
        self.assertEqual(len(chat.history("a")), 1)  # "two" was not recorded

    def test_different_chats_run_at_once(self):
        pool, chat = self.make(SlowBackend(), num_workers=3, max_concurrent_backend=3)
        reqs = [chat.send(f"chat-{i}", "hi") for i in range(3)]
        self.assertTrue(all(r is not None for r in reqs))
        self.assertTrue(wait_until(lambda: all(r.state == State.RUNNING for r in reqs)))

    def test_cancel_removes_the_unanswered_message(self):
        pool, chat = self.make(SlowBackend())
        req = chat.send("a", "long one")
        self.assertTrue(wait_until(lambda: req.state == State.RUNNING))
        chat.cancel("a")
        self.assertTrue(req.wait(3))
        self.assertTrue(wait_until(lambda: not chat.is_busy("a")))
        self.assertEqual(chat.history("a"), [])
        self.assertIsNotNone(chat.send("a", "again"))  # the chat is usable again

    def test_history_is_trimmed_and_starts_with_a_user_message(self):
        pool, chat = self.make(MockBackend(0.0, 0.0))
        chat._max_history = 4
        for i in range(5):
            req = chat.send("a", f"q{i}")
            self.assertTrue(req.wait(3))
            self.assertTrue(wait_until(lambda: not chat.is_busy("a")))
        history = chat.history("a")
        self.assertLessEqual(len(history), 4)
        self.assertEqual(history[0]["role"], "user")
        self.assertEqual(history[-1]["content"], req.text)

    def test_full_queue_raises_and_leaves_chat_clean(self):
        pool, chat = self.make(SlowBackend(), num_workers=1, queue_size=1, max_concurrent_backend=1)
        chat.send("a", "1")
        chat.send("b", "2")          # fills the queue (worker is busy with "1")
        wait_until(lambda: pool.snapshot()["queued"] == 1)
        with self.assertRaises(BufferFull):
            chat.send("c", "3")
        self.assertFalse(chat.is_busy("c"))
        self.assertEqual(chat.history("c"), [])

    def test_many_threads_sending_to_many_chats(self):
        pool, chat = self.make(MockBackend(0.0, 0.0), num_workers=4, queue_size=32)
        errors = []

        def user(name):
            try:
                for i in range(5):
                    req = None
                    while req is None:
                        try:
                            req = chat.send(name, f"m{i}")
                        except BufferFull:
                            time.sleep(0.01)
                        if req is None:
                            time.sleep(0.005)
                    req.wait(5)
                    wait_until(lambda: not chat.is_busy(name))
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=user, args=(f"chat-{n}",)) for n in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        for n in range(6):
            h = chat.history(f"chat-{n}")
            self.assertEqual(len(h), 10)
            self.assertEqual([m["role"] for m in h], ["user", "assistant"] * 5)


if __name__ == "__main__":
    unittest.main()
