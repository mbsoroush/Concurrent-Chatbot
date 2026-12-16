"""Experiment 5: does the model server handle requests in parallel?

Run from the app/ folder (Ollama must be running):
    python3 -m experiments.ollama_parallel
    python3 -m experiments.ollama_parallel --requests 4 --max-tokens 80

Our pool starts all requests at the same moment, each on its own thread. What
happens next depends on the SERVER. If it handles one request at a time, the
times of the first token form a staircase: request 2 waits for request 1 to
finish, request 3 waits for request 2, and so on. If it handles them in
parallel, all first tokens arrive at about the same time.

Ollama's `OLLAMA_NUM_PARALLEL` setting controls this. Compare the two runs:
    OLLAMA_NUM_PARALLEL=1 ollama serve     # then run this script
    OLLAMA_NUM_PARALLEL=4 ollama serve     # stop the first server, then run again
and watch CPU/GPU History in Activity Monitor. More parallel slots need more
memory for the context of each slot.
"""
from __future__ import annotations

import argparse
import time
from typing import Dict, List

from concurrent_chatbot import ChatRequest, OllamaBackend, WorkerPool

PROMPT = "Write one short paragraph about what an operating system does."


def run(host: str, model: str, requests: int = 4, max_tokens: int = 80,
        timeout: float = 300.0) -> Dict[str, object]:
    backend = OllamaBackend(model=model, host=host, max_tokens=max_tokens, timeout=timeout)
    pool = WorkerPool(backend, num_workers=requests, queue_size=requests + 2,
                      max_concurrent_backend=requests).start()
    try:
        # Warm-up: load the model first so loading time does not distort the result.
        warm = pool.submit(ChatRequest("warm-up", "hi"))
        warm.wait(timeout)

        batch = [ChatRequest(f"request-{i + 1}", PROMPT) for i in range(requests)]
        start = time.monotonic()
        for r in batch:
            pool.submit(r)
        for r in batch:
            r.wait(timeout)
        wall = time.monotonic() - start
    finally:
        pool.shutdown(cancel_pending=True, wait=True, timeout=5)

    rows: List[Dict[str, object]] = []
    for r in batch:
        m = r.metrics()
        rows.append({"request": r.session_id, "state": r.state.value,
                     "first_token": m["time_to_first_token"], "total": m["total"],
                     "words": len(r.text.split()), "error": r.error})
    return {"wall": round(wall, 2), "rows": rows}


def overlapped(rows: List[Dict[str, object]]) -> bool:
    """True if the last request got its first token before the first request ended."""
    done = [r for r in rows if r["first_token"] is not None and r["total"] is not None]
    if len(done) < 2:
        return False
    return max(r["first_token"] for r in done) < min(r["total"] for r in done)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--host", default="http://localhost:11434")
    parser.add_argument("--model", default="llama3.2:1b")
    parser.add_argument("--requests", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=80)
    args = parser.parse_args()

    print(f"Sending {args.requests} requests at once to {args.model} (max {args.max_tokens} tokens each)\n")
    result = run(args.host, args.model, args.requests, args.max_tokens)
    print(f"{'request':<12}{'state':<11}{'first token':>12}{'total':>9}{'words':>7}")
    for r in result["rows"]:
        print(f"{r['request']:<12}{r['state']:<11}{r['first_token']!s:>12}{r['total']!s:>9}{r['words']:>7}")
        if r["error"]:
            print(f"  error: {r['error']}")
    print(f"\nAll finished after {result['wall']} s.")
    if overlapped(result["rows"]):
        print("The server worked on several requests at the same time.")
    else:
        print("The server handled the requests one after another (a staircase of first-token times).")


if __name__ == "__main__":
    main()
