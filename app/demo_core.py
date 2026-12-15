"""Watch the worker pool run. From the app/ folder:  python3 demo_core.py"""
import threading
import time

from concurrent_chatbot import ChatRequest, MockBackend, WorkerPool

print_lock = threading.Lock()  # without this, lines from different threads interleave
T0 = time.monotonic()


def log(message: str) -> None:
    with print_lock:
        print(f"[{time.monotonic() - T0:5.2f}s] {message}")


def on_state(req, old, new):
    who = req.worker_name or "-"
    log(f"req {req.id:>2} ({req.session_id}) {old.value if old else 'new':>9} -> {new.value:<9} on {who}")


pool = WorkerPool(
    backend=MockBackend(startup_delay=0.2, delay_per_chunk=0.05),
    num_workers=4,          # threads that take requests from the queue
    queue_size=6,           # the bounded buffer
    max_concurrent_backend=2,  # semaphore: only 2 may "talk to the model" at once
)
pool.add_state_listener(on_state)
pool.start()

requests = []
for i in range(10):
    session = f"tab-{i % 3 + 1}"
    requests.append(pool.submit(ChatRequest(session, f"question {i + 1}")))

time.sleep(0.5)
log("cancelling request 5")
pool.cancel(requests[4])

for r in requests:
    r.wait()
pool.shutdown()

print("\nid  session  state       queue_wait  first_token  total")
for r in requests:
    m = r.metrics()
    print(f"{r.id:>2}  {r.session_id}    {r.state.value:<10}  {m['queue_wait']!s:>10}  "
          f"{m['time_to_first_token']!s:>11}  {m['total']}")
print("\nexample reply:", requests[0].text)
