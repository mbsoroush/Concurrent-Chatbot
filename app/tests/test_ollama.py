"""Tests the Ollama backend against a FAKE local server (no real Ollama needed)."""
import json
import socket
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from experiments.ollama_parallel import overlapped, run as run_parallel
from concurrent_chatbot import (ChatController, ChatRequest, OllamaBackend, State, WorkerPool,
                                ollama_available)


class FakeOllama:
    def __init__(self, words=("Hello", " from", " the", " fake", " model"), delay=0.0,
                 status=200, error_body=None, midstream_error=None):
        self.requests = []
        self.disconnected = threading.Event()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"{}")

            def do_POST(self):
                length = int(self.headers["Content-Length"])
                outer.requests.append(json.loads(self.rfile.read(length)))
                if status != 200:
                    data = json.dumps(error_body or {}).encode()
                    self.send_response(status)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                self.send_response(200)
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                try:
                    for word in words:
                        self._chunk({"message": {"role": "assistant", "content": word}, "done": False})
                        time.sleep(delay)
                    if midstream_error:
                        self._chunk({"error": midstream_error})
                    else:
                        self._chunk({"message": {"content": ""}, "done": True})
                    self.wfile.write(b"0\r\n\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    outer.disconnected.set()

            def _chunk(self, obj):
                data = (json.dumps(obj) + "\n").encode()
                self.wfile.write(b"%x\r\n" % len(data) + data + b"\r\n")
                self.wfile.flush()

        class QuietServer(ThreadingHTTPServer):
            def handle_error(self, request, client_address):
                pass  # a client closing the socket on purpose is not an error here

        self.server = QuietServer(("127.0.0.1", 0), Handler)
        self.host = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def free_port_host():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return f"http://127.0.0.1:{port}"  # nothing listens there


class OllamaBackendTests(unittest.TestCase):
    def fake(self, **kw):
        server = FakeOllama(**kw)
        self.addCleanup(server.close)
        return server

    def pool(self, backend):
        pool = WorkerPool(backend, num_workers=2, max_concurrent_backend=2).start()
        self.addCleanup(pool.shutdown, True, True, 3)
        return pool

    def test_streams_the_reply_and_sends_model_and_system_prompt(self):
        server = self.fake()
        pool = self.pool(OllamaBackend(model="tiny:1b", host=server.host))
        req = pool.submit(ChatRequest("a", "hi"))
        self.assertTrue(req.wait(3))
        self.assertEqual(req.state, State.DONE)
        self.assertEqual(req.text, "Hello from the fake model")
        sent = server.requests[0]
        self.assertEqual(sent["model"], "tiny:1b")
        self.assertTrue(sent["stream"])
        self.assertEqual(sent["messages"][0]["role"], "system")
        self.assertEqual(sent["messages"][-1], {"role": "user", "content": "hi"})

    def test_second_message_carries_the_conversation_history(self):
        server = self.fake()
        pool = self.pool(OllamaBackend(host=server.host))
        chat = ChatController(pool)
        first = chat.send("a", "my name is Sam")
        self.assertTrue(first.wait(3))
        end = time.monotonic() + 3
        while chat.is_busy("a") and time.monotonic() < end:
            time.sleep(0.01)
        second = chat.send("a", "what is my name?")
        self.assertTrue(second.wait(3))
        roles = [m["role"] for m in server.requests[1]["messages"]]
        self.assertEqual(roles, ["system", "user", "assistant", "user"])
        self.assertEqual(server.requests[1]["messages"][1]["content"], "my name is Sam")

    def test_cancel_stops_a_blocked_read_quickly(self):
        server = self.fake(words=["w "] * 100, delay=0.1)
        pool = self.pool(OllamaBackend(host=server.host))
        req = pool.submit(ChatRequest("a", "long"))
        end = time.monotonic() + 3
        while not req.text and time.monotonic() < end:
            time.sleep(0.01)
        self.assertTrue(req.text)            # it is streaming
        started = time.monotonic()
        pool.cancel(req)
        self.assertTrue(req.wait(2))
        self.assertEqual(req.state, State.CANCELLED)
        self.assertLess(time.monotonic() - started, 1.0)
        self.assertTrue(server.disconnected.wait(3))  # the server saw the socket close

    def test_unreachable_server_fails_with_helpful_message(self):
        pool = self.pool(OllamaBackend(host=free_port_host()))
        req = pool.submit(ChatRequest("a", "hi"))
        self.assertTrue(req.wait(3))
        self.assertEqual(req.state, State.FAILED)
        self.assertIn("Is it running", req.error)

    def test_missing_model_tells_you_how_to_download_it(self):
        server = self.fake(status=404, error_body={"error": "model 'nope' not found"})
        pool = self.pool(OllamaBackend(model="nope", host=server.host))
        req = pool.submit(ChatRequest("a", "hi"))
        self.assertTrue(req.wait(3))
        self.assertEqual(req.state, State.FAILED)
        self.assertIn("ollama pull nope", req.error)

    def test_error_in_the_middle_of_a_stream_fails_the_request(self):
        server = self.fake(midstream_error="out of memory")
        pool = self.pool(OllamaBackend(host=server.host))
        req = pool.submit(ChatRequest("a", "hi"))
        self.assertTrue(req.wait(3))
        self.assertEqual(req.state, State.FAILED)
        self.assertIn("out of memory", req.error)

    def test_token_limit_is_sent_as_num_predict(self):
        server = self.fake()
        pool = self.pool(OllamaBackend(host=server.host, max_tokens=42))
        req = pool.submit(ChatRequest("a", "hi"))
        self.assertTrue(req.wait(3))
        self.assertEqual(server.requests[0]["options"]["num_predict"], 42)

    def test_parallel_experiment_runs_against_a_server(self):
        server = self.fake(words=["w "] * 5, delay=0.05)
        result = run_parallel(server.host, "m", requests=3, max_tokens=5, timeout=10)
        self.assertEqual(len(result["rows"]), 3)
        self.assertTrue(all(r["state"] == "done" for r in result["rows"]))
        self.assertTrue(overlapped(result["rows"]))  # the fake server handles clients in parallel

    def test_overlap_check_spots_a_staircase(self):
        staircase = [{"first_token": 1.0, "total": 2.0}, {"first_token": 2.1, "total": 3.1},
                     {"first_token": 3.2, "total": 4.2}]
        self.assertFalse(overlapped(staircase))

    def test_availability_check(self):
        server = self.fake()
        self.assertTrue(ollama_available(server.host))
        self.assertFalse(ollama_available(free_port_host(), timeout=0.3))


if __name__ == "__main__":
    unittest.main()
