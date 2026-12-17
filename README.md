# 💬 Concurrent Chatbot

A desktop chatbot built to **show how operating-system concurrency works**. Several chats talk to a local language model at the same time, served by a pool of threads with a bounded queue, locks, a semaphore, cancellation and clean shutdown, while a live panel shows what every thread and request is doing. It is a rewrite of an operating systems course project, which is kept in this repository's history.

The code is in [`app`](app). The original coursework it grew out of is described under [History](#history).

## Screenshot

![Concurrent Chatbot talking to a local model](docs/gui-ollama.png)

Four chats were sent at the same time to a local model (`gemma3:4b` through Ollama). The left side shows the conversation in Chat 1, including a follow-up question ("Summarize your last answer in one sentence") that was answered using the earlier messages. Chat 4 was stopped with the **Stop** button while it was answering, which is the `cancelled` row.

The right side is the thread pool monitor. Each row is one request:

| Column | Meaning |
|---|---|
| State | `queued`, `waiting` (for a free model slot), `running`, `done`, `cancelled`, `failed` or `timed_out` |
| Worker | The worker thread that took the request |
| Wait | Time spent in the queue before a worker took it |
| First token | Time until the first word of the reply arrived |
| Total | Time from sending the message to the end of the reply |

## Features

- Four chat tabs that run at the same time, each with its own conversation history
- Replies stream in word by word, and **Stop** cancels a reply in progress
- A live monitor of busy workers, queue length and every request's timings
- Works with a local model through [Ollama](https://ollama.com), or with a built-in mock model that needs no setup
- Experiments that reproduce a race condition, a deadlock, scheduling effects and the GIL, each with tests

## What it demonstrates

| Operating system idea | Where to look |
|---|---|
| Producer-consumer problem, mutex, condition variables | `app/concurrent_chatbot/buffer.py` |
| Thread pool, semaphore, cooperative cancellation, timeouts, graceful shutdown | `app/concurrent_chatbot/pool.py` |
| State machine with atomic transitions | `app/concurrent_chatbot/chat_request.py` |
| Shared state protected by a lock; one reply at a time per chat | `app/concurrent_chatbot/controller.py` |
| Blocking I/O and how to cancel it | `app/concurrent_chatbot/ollama_backend.py` |
| Race condition and its fix | `app/experiments/race_condition.py` |
| Deadlock and lock ordering | `app/experiments/deadlock.py` |
| Scheduling: FIFO, shortest job first, priority, starvation | `app/experiments/scheduling.py` |
| Threads vs processes, the GIL, CPU-bound vs I/O-bound work | `app/experiments/cpu_bound.py` |
| Client concurrency vs server parallelism | `app/experiments/ollama_parallel.py` |
| GUI thread vs worker threads (Qt signals) | `app/gui/main_window.py` |

## How it works

```mermaid
flowchart LR
    GUI["Qt window (GUI thread)"] -->|"send message"| CTRL["ChatController: history per chat, one lock"]
    CTRL -->|"submit"| BUF["Bounded buffer: FIFO or priority"]
    BUF --> WORKERS["Worker threads"]
    WORKERS --> SEM["Semaphore: max concurrent model calls"]
    SEM --> MODEL["Backend: Ollama or mock"]
    WORKERS -. "state and text events (Qt signals)" .-> GUI
```

Each request moves through `queued -> waiting -> running -> done` (or `cancelled`, `failed`, `timed_out`). The state change is a compare-and-set under a lock, so a cancel and a completion cannot both win.

## Tech stack

- Python 3, standard library only for the core (threads, locks, queues, `http.client`)
- PySide6 (Qt) for the window
- Ollama for local models (optional)

## Run it

```bash
git clone https://github.com/mbsoroush/Concurrent-Chatbot.git
cd Concurrent-Chatbot/app

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

ollama pull llama3.2:1b      # optional: a small model (about 1 GB)
python3 -m gui
```

Without Ollama running, the app falls back to the mock model (fake replies with predictable timing). The window title shows which backend is active. `Cmd+Return` sends a message.

## Run the tests and experiments

No installs are needed beyond Python:

```bash
python3 -m unittest discover -v
python3 demo_core.py
python3 -m experiments.race_condition
python3 -m experiments.deadlock
python3 -m experiments.scheduling
python3 -m experiments.cpu_bound --workers 10
python3 -m experiments.ollama_parallel   # needs Ollama running
```

The tests use a fake model server, so they run without Ollama.

## Experiment results

Measured on a MacBook Air (Apple M5, 10 logical CPUs, 16 GB RAM) with Python 3.15.2 (GIL enabled). Timing varies from run to run; the pattern is what matters.

**Race condition.** Handing out IDs with a read and a write as two separate steps, from 8 threads: 1,338 of 1,600 IDs were duplicates and the counter ended at 226 instead of 1,600. With a lock around the two steps: no duplicates. A plain `counter += 1` loop lost nothing in this Python build, which is luck of the interpreter, not a guarantee. The demo adds `time.sleep(0)` between read and write to make the bug appear on demand.

**Deadlock.** Two opposite transfers (A to B and B to A) each took one lock and waited for the other: the deadlock state was reached and only a timeout ended it. Locking accounts in a fixed order (lowest id first) never deadlocked: both transfers finished in 0.41 s.

**Threads vs processes** (20 tasks, 10 workers):

| Work | Sequential | Threads | Processes |
|---|---|---|---|
| CPU-bound (pure Python, prime counting) | 5.33 s | 5.39 s (0.99x) | 1.15 s (4.64x) |
| I/O-bound (waiting 0.3 s per task) | 6.06 s | 0.61 s (9.97x) | 0.72 s (8.38x) |

With the GIL, threads cannot run Python code in parallel, so CPU-bound work gains nothing from them. Waiting releases the GIL, so threads overlap waits well. Processes use several cores, but the speed-up is below 10x. The chip has a mix of performance and efficiency cores, which is a likely reason; this was not measured separately.

**Client concurrency vs server parallelism** (`python3 -m experiments.ollama_parallel`: 4 requests sent at once to `llama3.2:1b`, 80 tokens each, same client code and 4 threads in every run):

| Model server | First tokens arrived at | All four finished after |
|---|---|---|
| Earlier run (setting not recorded; behaved serially) | 0.03, 0.91, 1.80, 2.68 s (a staircase) | 3.55 s |
| `OLLAMA_NUM_PARALLEL=4`, run 1 | 0.03, 0.33, 0.33, 0.33 s | 1.35 s |
| `OLLAMA_NUM_PARALLEL=4`, run 2 | 0.02, 0.05, 0.05, 0.05 s | 1.08 s |

Running requests on several threads does not make the server parallel; the server's own setting decided the outcome. A single request takes about 0.9 s here, so the parallel runs are a 2.6 to 3.3 times speed-up over the serial one, not 4 times. The requests probably share the same GPU, but this was not measured.

**Scheduling** (`python3 -m experiments.scheduling`: one worker, six jobs queued together: a 0.40 s summary, four 0.08 s chats and a 0.08 s background ping):

| Policy | Avg wait | Avg turnaround | Background ping finished after | Order |
|---|---|---|---|---|
| FIFO | 0.48 s | 0.61 s | 0.82 s | summary first |
| Shortest job first | 0.21 s | 0.35 s | 0.42 s | summary last |
| Priority (chats first) | 0.26 s | 0.40 s | 0.82 s | ping last |

FIFO shows the convoy effect: the long job at the front delays every short one. Shortest job first lowers the average turnaround by about 43% compared with FIFO, but it needs to know job lengths in advance. Priority scheduling serves the urgent chats first, yet the lowest-priority job waited until the very end (0.82 s, the same as under FIFO); with a steady stream of urgent jobs it could starve. Aging (slowly raising the priority of jobs that have waited) is the usual cure and is not implemented here.

## History

This project started as an operating systems course project: a desktop chatbot written with PyQt5 that sent every message to OpenAI's `gpt-3.5-turbo` API. It had four chat tabs, kept the conversation history, counted tokens with `tiktoken` to trim long conversations, and typed each reply out character by character. It was meant to demonstrate multithreading. The code was a single `main.py`, with a `requrements.txt` and a README.

Those files are no longer on the main branch. They are kept, with their original commit history, at the Git tag [`coursework-original`](https://github.com/mbsoroush/Concurrent-Chatbot/tree/coursework-original). When the repository was cleaned up, the OpenAI key that had been committed was replaced with a placeholder.

What changed in this version:

- The original had no real threads: the API call ran on the GUI thread (the window froze while waiting) and the typing effect used `sleep()` with `processEvents()`. Replies now come from a pool of worker threads.
- All four tabs shared one conversation history. Each chat now has its own, and only one reply per chat can be in progress.
- Trimming a long history removed the system prompt first. It now keeps the system prompt and starts the history with a user message.
- There was no error handling, so a failed request could close the app. Failures are now shown in the tab.
- The OpenAI key was written in the source code. The new version needs no key by default, and OpenAI has since retired the model the original used.
- Tests, experiments and a monitor panel are new.

## Configuration

Options for `python3 -m gui`:

| Option | Default | Purpose |
|---|---|---|
| `--backend` | `auto` | `auto` uses Ollama if it is running, otherwise the mock; or choose `ollama` / `mock` |
| `--model` | `llama3.2:1b` | Ollama model name |
| `--host` | `http://localhost:11434` | Ollama address |
| `--workers` | `4` | Worker threads |
| `--permits` | `2` | Requests allowed to use the model at once (the semaphore) |
| `--queue` | `8` | Size of the request queue |
| `--chats` | `4` | Number of chat tabs |
| `--delay` | `0.05` | Mock model: seconds per word |

To let Ollama answer several requests at once, start it with `OLLAMA_NUM_PARALLEL=4 ollama serve`. More slots need more memory.

## Notes on the local model

- Whether Ollama answers several requests at once depends on its settings (`OLLAMA_NUM_PARALLEL`) and available memory. In the author's runs it behaved one request at a time in one test and in parallel with the setting at 4 (see the results above). Either way the app's threads all show `running`; the **First token** column in the monitor shows whether a request waited inside the model server.
- The default model is small, the context is short (2048 tokens), and Ollama unloads the model 2 minutes after the last request, to keep memory use low. A small model can give wrong answers.
- Replies are plain text; Markdown formatting from the model is shown as typed.

## Limitations

- Cancellation is cooperative. For Ollama a watcher thread closes the connection to interrupt a blocked read; a backend stuck in a call that cannot be interrupted could not be stopped this way.
- Timeouts are checked between pieces of the reply, not in the middle of one.
- A cancelled request waiting in the queue keeps its slot until a worker removes it.
- Python threads are limited by the GIL for CPU-heavy work (see the table above).
- The window was tested on macOS only. Tests ran on Python 3.12 (Linux) and 3.15 (macOS).

## Repository layout

```
app/
  concurrent_chatbot/   buffer, pool, requests, controller, backends (no dependencies)
  gui/                  PySide6 window and monitor panel
  experiments/          race, deadlock, scheduling, threads vs processes, server parallelism
  tests/                unit tests (no real model needed)
docs/                   screenshots
```

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
