import unittest

from experiments.deadlock import Account, run as run_transfers, transfer_ordered, transfer_unordered
from experiments.race_condition import SafeIdGenerator, UnsafeIdGenerator, run


class RaceConditionTests(unittest.TestCase):
    def test_unsafe_generator_hands_out_duplicate_ids(self):
        result = run(UnsafeIdGenerator(), threads=8, per_thread=200)
        self.assertGreater(result["duplicates"], 0)
        self.assertGreater(result["lost_updates"], 0)

    def test_safe_generator_has_no_duplicates(self):
        result = run(SafeIdGenerator(), threads=8, per_thread=200)
        self.assertEqual(result["duplicates"], 0)
        self.assertEqual(result["lost_updates"], 0)
        self.assertEqual(result["final_counter"], 1600)


class DeadlockTests(unittest.TestCase):
    def test_unordered_locking_reaches_deadlock(self):
        result = run_transfers(transfer_unordered, pause=0.2, timeout=0.6)
        self.assertTrue(result["deadlock_reached"])
        self.assertLess(result["completed"], 2)   # someone had to give up
        self.assertEqual(result["total_money"], 200)

    def test_ordered_locking_never_deadlocks(self):
        for _ in range(5):
            result = run_transfers(transfer_ordered, pause=0.05, timeout=5.0)
            self.assertFalse(result["deadlock_reached"])
            self.assertEqual(result["completed"], 2)
            self.assertEqual(result["total_money"], 200)

    def test_many_opposite_transfers_conserve_money(self):
        import threading
        a, b = Account(1, 1000), Account(2, 1000)

        def work(src, dst):
            for _ in range(50):
                assert transfer_ordered(src, dst, 1, pause=0)

        threads = [threading.Thread(target=work, args=(a, b)) for _ in range(4)] + \
                  [threading.Thread(target=work, args=(b, a)) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(a.balance + b.balance, 2000)


if __name__ == "__main__":
    unittest.main()
