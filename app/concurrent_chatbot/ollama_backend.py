"""A real language model through Ollama's local HTTP API (standard library only).

Why http.client and a watcher thread?
-------------------------------------
Reading a network stream BLOCKS: the thread sleeps inside the operating system
until data arrives, so it cannot check `cancel_event` in the meantime. That is
the limit of cooperative cancellation I noted for the pool. The fix here is a
small watcher thread: when the request is cancelled it closes the socket, which
makes the blocked read fail at once, and the worker then exits cleanly.

Memory: the default model is small, the context window is short and the model
is unloaded `keep_alive` after the last request. Change these with arguments.
"""
from __future__ import annotations

import http.client
import json
import threading
import urllib.parse
from typing import Iterator, List, Optional

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer concisely. "
    "If you are not sure about something, say so instead of guessing."
)


def _connection(host: str, timeout: float) -> http.client.HTTPConnection:
    parts = urllib.parse.urlparse(host)
    cls = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
    return cls(parts.hostname or "localhost", parts.port, timeout=timeout)


def ollama_available(host: str = "http://localhost:11434", timeout: float = 1.0) -> bool:
    """True if an Ollama server answers at `host`."""
    try:
        conn = _connection(host, timeout)
        try:
            conn.request("GET", "/api/tags")
            return conn.getresponse().status == 200
        finally:
            conn.close()
    except (OSError, http.client.HTTPException):
        return False


class OllamaBackend:
    def __init__(self, model: str = "llama3.2:1b", host: str = "http://localhost:11434",
                 system_prompt: str = DEFAULT_SYSTEM_PROMPT, keep_alive: str = "2m",
                 num_ctx: int = 2048, timeout: float = 120.0,
                 max_tokens: Optional[int] = None) -> None:
        self.model = model
        self.host = host
        self.system_prompt = system_prompt
        self.keep_alive = keep_alive
        self.num_ctx = num_ctx
        self.max_tokens = max_tokens  # limit on reply length (None = model decides)
        self.timeout = timeout  # seconds without any data (loading a model can be slow)

    # The pool calls stream_request() when it exists, so the model sees the history.
    def stream_request(self, request) -> Iterator[str]:
        messages = request.messages or [{"role": "user", "content": request.prompt}]
        return self._chat(messages, request.cancel_event)

    def stream(self, prompt: str, cancel_event: threading.Event) -> Iterator[str]:
        return self._chat([{"role": "user", "content": prompt}], cancel_event)

    def _chat(self, messages: List[dict], cancel_event: threading.Event) -> Iterator[str]:
        if cancel_event.is_set():
            return
        if not messages or messages[0].get("role") != "system":
            messages = [{"role": "system", "content": self.system_prompt}] + list(messages)
        options = {"num_ctx": self.num_ctx}
        if self.max_tokens:
            options["num_predict"] = self.max_tokens
        body = json.dumps({
            "model": self.model,
            "messages": messages,
            "stream": True,
            "keep_alive": self.keep_alive,
            "options": options,
        })

        conn = _connection(self.host, self.timeout)
        finished = threading.Event()

        def watch() -> None:  # closes the socket if the request is cancelled
            while not finished.wait(0.05):
                if cancel_event.is_set():
                    conn.close()
                    return

        threading.Thread(target=watch, name="ollama-cancel-watcher", daemon=True).start()
        try:
            conn.request("POST", "/api/chat", body, {"Content-Type": "application/json"})
            response = conn.getresponse()
            if response.status != 200:
                raise RuntimeError(self._http_error(response.status, response.read()))
            for line in response:
                line = line.strip()
                if not line:
                    continue
                data = json.loads(line)
                if "error" in data:
                    raise RuntimeError(str(data["error"]))
                text = (data.get("message") or {}).get("content", "")
                if text:
                    yield text
                if data.get("done"):
                    break
        except AttributeError:
            # conn.close() from the watcher thread can empty the response while we
            # are about to read it. That is expected after a cancel, a bug otherwise.
            if cancel_event.is_set():
                return
            raise
        except (OSError, http.client.HTTPException, ValueError) as exc:
            if cancel_event.is_set():
                return  # we closed the socket ourselves, on purpose
            raise RuntimeError(
                f"Could not talk to Ollama at {self.host} ({exc}). Is it running? "
                "Open the Ollama app or run `ollama serve`."
            ) from None
        finally:
            finished.set()
            conn.close()

    def _http_error(self, status: int, raw: bytes) -> str:
        try:
            detail = json.loads(raw).get("error", "")
        except (ValueError, AttributeError):
            detail = raw[:200].decode("utf-8", "replace")
        if status == 404:
            return f"{detail or 'model not found'}. Download it with: ollama pull {self.model}"
        return f"Ollama returned HTTP {status}: {detail}"
