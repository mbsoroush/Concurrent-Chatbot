"""Experiment 3: scheduling policies.

Run from the app/ folder:   python3 -m experiments.scheduling

One worker serves a batch of jobs that are all waiting at the same time, so
the ONLY thing that differs between runs is the order the scheduler picks:

* FIFO     first come, first served
* SJF      shortest job first
* PRIORITY smallest `priority` number first (urgent chats before background work)

Two numbers describe how a policy feels to users:
* waiting time    = time spent in the queue before the job starts
* turnaround time = waiting + running = when the user gets the full answer

What to notice
--------------
* FIFO suffers from the CONVOY EFFECT: one long job at the front makes every
  short job wait behind it.
* SJF gives the lowest average turnaround, but it needs to know job lengths
  in advance (a real scheduler can only estimate them) and long jobs can wait
  a long time.
* PRIORITY serves urgent work first, but the lowest-priority job (here the
  background ping) can be pushed to the very end: STARVATION. If urgent jobs
  kept arriving it might never run. A common cure is "aging": slowly raise the
  priority of jobs that have waited long.
"""
from __future__ import annotations

import threading
from typing import Dict, Iterator, List, Tuple

from concurrent_chatbot import ChatRequest, WorkerPool

# name, run time in seconds, priority (smaller = more urgent)
JOBS: List[Tuple[str, float, int]] = [
    ("long-summary", 0.40, 2),
    ("chat-1", 0.08, 0),
    ("chat-2", 0.08, 0),
    ("chat-3", 0.08, 0),
    ("chat-4", 0.08, 0),
    ("background-ping", 0.08, 9),
]


class JobBackend:
    """Pretends to work for the number of seconds written in the prompt."""

    def stream(self, prompt: str, cancel_event: threading.Event) -> Iterator[str]:
        duration = float(prompt.split(":")[1])
        if not cancel_event.wait(duration):
            yield "done"


def _duration(request: ChatRequest) -> float:
    return float(request.prompt.split(":")[1])


POLICIES = {
    "fifo": None,
    "sjf": _duration,
    "priority": lambda request: request.priority,
}


def run_policy(name: str, jobs=JOBS) -> Dict[str, object]:
    pool = WorkerPool(JobBackend(), num_workers=1, queue_size=len(jobs) + 1,
                      max_concurrent_backend=1, key=POLICIES[name])
    requests = [ChatRequest(job_name, f"{job_name}:{secs}", priority=prio)
                for job_name, secs, prio in jobs]
    for r in requests:
        pool.submit(r)       # everything is queued BEFORE the worker starts,
    pool.start()             # so the policy alone decides the order
    for r in requests:
        r.wait(10)
    pool.shutdown()

    waits = [r.metrics()["queue_wait"] for r in requests]
    turns = [r.metrics()["total"] for r in requests]
    order = [r.session_id for r in sorted(requests, key=lambda r: r.finished_at)]
    return {
        "policy": name,
        "avg_wait": round(sum(waits) / len(waits), 2),
        "avg_turnaround": round(sum(turns) / len(turns), 2),
        "order": order,
        "per_job_turnaround": {r.session_id: r.metrics()["total"] for r in requests},
    }


def main() -> None:
    print("Jobs:", ", ".join(f"{n} ({s}s, prio {p})" for n, s, p in JOBS), "\n")
    for name in POLICIES:
        r = run_policy(name)
        print(f"{name.upper():<9} avg wait {r['avg_wait']:.2f}s   avg turnaround {r['avg_turnaround']:.2f}s")
        print(f"          finished in order: {' -> '.join(r['order'])}")
        print(f"          background-ping turnaround: {r['per_job_turnaround']['background-ping']}s\n")


if __name__ == "__main__":
    main()
