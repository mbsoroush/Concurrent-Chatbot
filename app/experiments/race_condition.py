"""Experiment 1: a race condition, then the fix.

Run from the app/ folder:   python3 -m experiments.race_condition

The problem
-----------
Handing out request IDs looks harmless:

    current = self._n          # 1. read
    self._n = current + 1      # 2. write

But it is TWO steps. If thread A reads 41, then thread B reads 41 before A
writes, both write 42 and both get the same ID. That is a lost update, the
classic read-modify-write race. The result depends on exact thread timing,
so it appears "randomly" and is very hard to debug.

Why we add time.sleep(0)
------------------------
CPython's GIL switches threads only every few milliseconds, so a tiny
`counter += 1` loop often survives by luck. That is luck, not safety: the
language does not promise it, and other Python builds behave differently.
`time.sleep(0)` just gives up the CPU between the read and the write, making a
switch (and so the bug) likely, so we can study it on demand.

The fix
-------
Make the two steps one indivisible unit with a mutex (Lock). Only one thread
at a time may be inside the critical section. This is exactly what
chat_request._new_id() does in the real code.
"""
from __future__ import annotations

import sys
import threading
import time
from typing import Dict


class UnsafeIdGenerator:
    def __init__(self) -> None:
        self._n = 0

    def next(self) -> int:
        current = self._n          # read
        time.sleep(0)              # give up the CPU: another thread may run here
        self._n = current + 1      # write (possibly overwriting someone's update)
        return self._n

    @property
    def value(self) -> int:
        return self._n


class SafeIdGenerator:
    def __init__(self) -> None:
        self._n = 0
        self._lock = threading.Lock()

    def next(self) -> int:
        with self._lock:           # critical section: one thread at a time
            current = self._n
            time.sleep(0)          # same pause as above, now harmless
            self._n = current + 1
            return self._n

    @property
    def value(self) -> int:
        with self._lock:
            return self._n


def run(generator, threads: int = 8, per_thread: int = 200) -> Dict[str, int]:
    """Hand out threads*per_thread IDs from several threads and check them."""
    results = [[] for _ in range(threads)]  # one list per thread: no sharing

    def worker(index: int) -> None:
        mine = results[index]
        for _ in range(per_thread):
            mine.append(generator.next())

    pool = [threading.Thread(target=worker, args=(i,)) for i in range(threads)]
    for t in pool:
        t.start()
    for t in pool:
        t.join()

    all_ids = [i for part in results for i in part]
    expected = threads * per_thread
    return {
        "expected": expected,
        "handed_out": len(all_ids),
        "duplicates": len(all_ids) - len(set(all_ids)),
        "final_counter": generator.value,
        "lost_updates": expected - generator.value,
    }


def naive_counter(threads: int = 4, per_thread: int = 200_000) -> Dict[str, int]:
    """A plain `counter += 1` with no pause. Whether this loses updates
    depends on the Python version, so treat the output as an observation only."""
    box = {"n": 0}

    def worker() -> None:
        for _ in range(per_thread):
            box["n"] += 1

    pool = [threading.Thread(target=worker) for _ in range(threads)]
    for t in pool:
        t.start()
    for t in pool:
        t.join()
    return {"expected": threads * per_thread, "final": box["n"]}


def main() -> None:
    print(f"Python {sys.version.split()[0]}\n")
    for label, gen in (("UNSAFE (no lock)", UnsafeIdGenerator()), ("SAFE   (with lock)", SafeIdGenerator())):
        r = run(gen)
        print(f"{label}: {r['handed_out']} IDs handed out, {r['duplicates']} duplicates, "
              f"counter ended at {r['final_counter']} (expected {r['expected']}, "
              f"lost {r['lost_updates']})")
    n = naive_counter()
    print(f"\nPlain `counter += 1` (no pause): final {n['final']} of {n['expected']}. "
          "If these match, that is luck of this Python version, not a guarantee.")


if __name__ == "__main__":
    main()
