"""Where replies come from. The pool only needs an object with `stream()`."""
from __future__ import annotations

import threading
from typing import Iterator


class MockBackend:
    """A fake model with predictable timing, ideal for OS experiments.

    It waits on the cancel event instead of calling time.sleep(), so a
    cancelled request stops immediately instead of finishing its nap.
    """

    def __init__(self, startup_delay: float = 0.1, delay_per_chunk: float = 0.05) -> None:
        self.startup_delay = startup_delay
        self.delay_per_chunk = delay_per_chunk

    def stream(self, prompt: str, cancel_event: threading.Event) -> Iterator[str]:
        if cancel_event.wait(self.startup_delay):  # True means "cancelled"
            return
        reply = f"[mock] You said: {prompt}. This is a simulated streamed answer."
        for word in reply.split():
            if cancel_event.wait(self.delay_per_chunk):
                return
            yield word + " "
