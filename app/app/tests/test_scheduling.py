import unittest

from concurrent_chatbot import BoundedBuffer
from experiments.cpu_bound import (benchmark, count_primes, run_processes, run_sequential,
                                   run_threads, wait_task)
from experiments.scheduling import run_policy


class PriorityBufferTests(unittest.TestCase):
    def test_default_is_fifo(self):
        buf = BoundedBuffer(10)
        for i in (3, 1, 2):
            buf.put(i)
        self.assertEqual([buf.get() for _ in range(3)], [3, 1, 2])

    def test_key_orders_smallest_first_and_ties_stay_fifo(self):
        buf = BoundedBuffer(10, key=lambda item: item[0])
        for item in [(2, "a"), (1, "b"), (2, "c"), (1, "d"), (0, "e")]:
            buf.put(item)
        self.assertEqual([buf.get()[1] for _ in range(5)], ["e", "b", "d", "a", "c"])


class SchedulingTests(unittest.TestCase):
    def test_policies_run_jobs_in_the_expected_order(self):
        fifo = run_policy("fifo")
        sjf = run_policy("sjf")
        prio = run_policy("priority")
        self.assertEqual(fifo["order"][0], "long-summary")
        self.assertEqual(sjf["order"][-1], "long-summary")
        self.assertEqual(prio["order"][:4], ["chat-1", "chat-2", "chat-3", "chat-4"])
        self.assertEqual(prio["order"][-1], "background-ping")

    def test_sjf_beats_fifo_on_average_turnaround(self):
        fifo = run_policy("fifo")["avg_turnaround"]
        sjf = run_policy("sjf")["avg_turnaround"]
        self.assertLess(sjf, fifo * 0.8)


class ConcurrencyModelTests(unittest.TestCase):
    def test_all_modes_compute_the_same_answers(self):
        args = [3000, 4000, 5000, 6000]
        expected = run_sequential(count_primes, args)
        self.assertEqual(run_threads(count_primes, args, 4), expected)
        self.assertEqual(run_processes(count_primes, args, 2), expected)

    def test_threads_overlap_waiting(self):
        rows = {r["mode"]: r for r in benchmark(wait_task, [0.1] * 8, workers=8)}
        self.assertLess(rows["threads"]["seconds"], rows["sequential"]["seconds"] / 2)
        self.assertTrue(all(r["same_results"] for r in rows.values()))


if __name__ == "__main__":
    unittest.main()
