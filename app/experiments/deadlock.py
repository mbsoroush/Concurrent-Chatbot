"""Experiment 2: a deadlock, then the fix.

Run from the app/ folder:   python3 -m experiments.deadlock

The problem
-----------
Moving money between two accounts needs BOTH account locks:

    thread 1: transfer A -> B   locks A, then wants B
    thread 2: transfer B -> A   locks B, then wants A

If each gets its first lock, each waits forever for the lock the other holds.
All four deadlock conditions (Coffman) are present:
  1. mutual exclusion  - a lock has one owner
  2. hold and wait     - a thread keeps its first lock while asking for more
  3. no preemption     - locks cannot be taken away
  4. circular wait     - T1 waits for T2 and T2 waits for T1

A real deadlock hangs the program forever. So these demos ask for the second
lock with a timeout, only so they end. A small monitor reports when both
threads are stuck at the same moment: that is the deadlock itself.

The fix: lock ordering
----------------------
Break condition 4. Everyone takes locks in the same global order (here: by
account id). Then a cycle of waiting threads cannot form. Other cures exist:
try-lock with back-off (breaks 2), or holding only one lock at a time.
"""
from __future__ import annotations

import threading
import time
from typing import Dict, List, Optional


class Account:
    def __init__(self, account_id: int, balance: int) -> None:
        self.id = account_id
        self.balance = balance
        self.lock = threading.Lock()


class DeadlockMonitor:
    """Spots the deadlock state: both threads hold one lock and are blocked
    waiting for the other's. (A real program has no such observer; it just hangs.)"""

    def __init__(self, threads: int = 2) -> None:
        self._lock = threading.Lock()
        self._waiting = 0
        self._threads = threads
        self.reached = threading.Event()

    def about_to_wait(self) -> None:
        with self._lock:
            self._waiting += 1
            if self._waiting == self._threads:  # everyone is stuck at the same moment
                self.reached.set()

    def done_waiting(self) -> None:
        with self._lock:
            self._waiting -= 1


def _acquire_watched(lock: threading.Lock, timeout: float,
                     monitor: Optional[DeadlockMonitor]) -> bool:
    """Take a lock, telling the monitor while we are blocked on it."""
    if monitor:
        monitor.about_to_wait()
    try:
        return lock.acquire(timeout=timeout)
    finally:
        if monitor:
            monitor.done_waiting()


def transfer_unordered(src: Account, dst: Account, amount: int, pause: float = 0.2,
                       timeout: float = 1.0, monitor: Optional[DeadlockMonitor] = None) -> bool:
    """Lock source first, then destination. Deadlock-prone.

    Returns True if the transfer completed, False if it gave up waiting.
    The timeout is only a safety net so the demo ends: once one thread gives up
    and releases its lock, the other can sometimes finish."""
    if not src.lock.acquire(timeout=timeout):
        return False
    try:
        time.sleep(pause)  # widen the window so both threads hold their first lock
        got = _acquire_watched(dst.lock, timeout, monitor)
        if not got:
            return False   # stuck: dst is held by a thread that waits for src
        try:
            src.balance -= amount
            dst.balance += amount
            return True
        finally:
            dst.lock.release()
    finally:
        src.lock.release()


def transfer_ordered(src: Account, dst: Account, amount: int, pause: float = 0.2,
                     timeout: float = 5.0, monitor: Optional[DeadlockMonitor] = None) -> bool:
    """Always lock the lower account id first, whatever the direction."""
    first, second = (src, dst) if src.id < dst.id else (dst, src)
    if not first.lock.acquire(timeout=timeout):
        return False
    try:
        time.sleep(pause)
        if not _acquire_watched(second.lock, timeout, monitor):
            return False
        try:
            src.balance -= amount
            dst.balance += amount
            return True
        finally:
            second.lock.release()
    finally:
        first.lock.release()


def run(transfer, pause: float = 0.2, timeout: float = 1.0) -> Dict[str, object]:
    """Two opposite transfers at the same time."""
    a, b = Account(1, 100), Account(2, 100)
    monitor = DeadlockMonitor(threads=2)
    outcomes: List[bool] = [False, False]

    def go(index: int, src: Account, dst: Account) -> None:
        outcomes[index] = transfer(src, dst, 10, pause=pause, timeout=timeout, monitor=monitor)

    t1 = threading.Thread(target=go, args=(0, a, b))
    t2 = threading.Thread(target=go, args=(1, b, a))
    start = time.monotonic()
    t1.start(); t2.start()
    t1.join(); t2.join()
    return {
        "deadlock_reached": monitor.reached.is_set(),
        "completed": sum(outcomes),
        "seconds": round(time.monotonic() - start, 2),
        "total_money": a.balance + b.balance,  # must stay 200 either way
    }


def main() -> None:
    print("UNORDERED locking (A->B and B->A at once):")
    r = run(transfer_unordered)
    print(f"  deadlock state reached: {r['deadlock_reached']} (both threads held one lock and waited for the other)")
    print(f"  {r['completed']} of 2 transfers completed after {r['seconds']}s: only the timeout "
          "ended the standoff; without it both threads would wait forever\n")
    print("ORDERED locking (lowest account id first):")
    r = run(transfer_ordered)
    print(f"  deadlock state reached: {r['deadlock_reached']}")
    print(f"  {r['completed']} of 2 transfers completed in {r['seconds']}s "
          f"(money still totals {r['total_money']})")


if __name__ == "__main__":
    main()
