"""Experiment 4: threads vs processes, for CPU work and for waiting work.

Run from the app/ folder:
    python3 -m experiments.cpu_bound                 # both experiments
    python3 -m experiments.cpu_bound --kind cpu --workers 10

While it runs, open Activity Monitor and choose Window -> CPU History to see
how many cores each mode really uses.

What to expect
--------------
* CPU-bound work (pure-Python maths): in standard Python, only one thread can
  run Python code at a time because of the GIL (global interpreter lock), so
  threads give roughly NO speed-up. Processes each have their own interpreter,
  so they can use several cores. Starting processes costs time and memory.
* I/O-bound work (waiting for a network or a model): a waiting thread releases
  the GIL, so threads overlap their waiting and help a lot. Processes also
  work but add start-up cost for no gain.

If your Python is a "free-threaded" build (no GIL), the CPU result for threads
can look very different; the script prints whether the GIL is enabled.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from typing import Callable, Dict, List, Sequence


def count_primes(limit: int) -> int:
    """Deliberately slow, pure-Python CPU work (trial division)."""
    count = 0
    for n in range(2, limit):
        is_prime = True
        d = 2
        while d * d <= n:
            if n % d == 0:
                is_prime = False
                break
            d += 1
        if is_prime:
            count += 1
    return count


def wait_task(seconds: float) -> float:
    """Stands in for a slow network or model call."""
    time.sleep(seconds)
    return seconds


def calibrate(target_seconds: float = 0.25) -> int:
    """Find a limit for count_primes that takes about target_seconds here."""
    limit = 2000
    while True:
        start = time.perf_counter()
        count_primes(limit)
        elapsed = time.perf_counter() - start
        if elapsed >= target_seconds / 4:
            return max(2000, int(limit * target_seconds / elapsed))
        limit *= 2


def run_sequential(fn: Callable, args: Sequence) -> List:
    return [fn(a) for a in args]


def run_threads(fn: Callable, args: Sequence, workers: int) -> List:
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fn, args))


def run_processes(fn: Callable, args: Sequence, workers: int) -> List:
    # The time includes starting the worker processes: that cost is real.
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fn, args))


def benchmark(fn: Callable, args: Sequence, workers: int, cooldown: float = 0.0) -> List[Dict[str, object]]:
    rows = []
    baseline = None
    expected = None
    for mode, runner in (("sequential", lambda: run_sequential(fn, args)),
                         ("threads", lambda: run_threads(fn, args, workers)),
                         ("processes", lambda: run_processes(fn, args, workers))):
        if cooldown and rows:
            time.sleep(cooldown)  # a fanless laptop slows down when hot
        start = time.perf_counter()
        results = runner()
        seconds = time.perf_counter() - start
        if baseline is None:
            baseline, expected = seconds, results
        rows.append({"mode": mode, "seconds": round(seconds, 2),
                     "speedup": round(baseline / seconds, 2),
                     "same_results": results == expected})
    return rows


def _print(title: str, rows: List[Dict[str, object]]) -> None:
    print(title)
    print(f"  {'mode':<11}{'seconds':>8}{'speed-up':>10}  results ok")
    for r in rows:
        print(f"  {r['mode']:<11}{r['seconds']:>8}{r['speedup']:>9}x  {r['same_results']}")
    print()


def gil_enabled() -> str:
    check = getattr(sys, "_is_gil_enabled", None)
    return "unknown (older Python)" if check is None else str(check())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--kind", choices=["cpu", "io", "both"], default="both")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    parser.add_argument("--tasks", type=int, default=0, help="default: 2 x workers")
    parser.add_argument("--cooldown", type=float, default=1.0, help="seconds to rest between modes")
    args = parser.parse_args()

    tasks = args.tasks or 2 * args.workers
    print(f"Python {sys.version.split()[0]}, GIL enabled: {gil_enabled()}, "
          f"{os.cpu_count()} logical CPUs, {args.workers} workers, {tasks} tasks\n")

    if args.kind in ("cpu", "both"):
        limit = calibrate()
        _print(f"CPU-bound: count primes below {limit} ({tasks} times)",
               benchmark(count_primes, [limit] * tasks, args.workers, args.cooldown))
    if args.kind in ("io", "both"):
        _print(f"I/O-bound: {tasks} tasks that each wait 0.3 s",
               benchmark(wait_task, [0.3] * tasks, args.workers, args.cooldown))


if __name__ == "__main__":  # required: macOS starts new processes by re-importing this file
    main()
