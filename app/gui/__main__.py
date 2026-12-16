"""Start the app from the app/ folder:   python3 -m gui

Options let you change the pool and watch the effect in the monitor panel:
    python3 -m gui --workers 6 --permits 3 --queue 16
    python3 -m gui --backend mock --delay 0.03      # fake model, predictable timing
    python3 -m gui --backend ollama --model llama3.2:1b

--backend auto (the default) uses Ollama when it is running, otherwise the mock.
"""
import argparse
import sys

from PySide6.QtWidgets import QApplication

from concurrent_chatbot import (ChatController, MockBackend, OllamaBackend, WorkerPool,
                                ollama_available)
from gui.main_window import MainWindow


def main() -> None:
    parser = argparse.ArgumentParser(description="Concurrent Chatbot")
    parser.add_argument("--workers", type=int, default=4, help="worker threads")
    parser.add_argument("--permits", type=int, default=2, help="requests allowed to use the model at once")
    parser.add_argument("--queue", type=int, default=8, help="size of the request queue")
    parser.add_argument("--backend", choices=["auto", "mock", "ollama"], default="auto")
    parser.add_argument("--model", default="llama3.2:1b", help="Ollama model name")
    parser.add_argument("--host", default="http://localhost:11434", help="Ollama address")
    parser.add_argument("--delay", type=float, default=0.05, help="mock model: seconds per word")
    parser.add_argument("--chats", type=int, default=4, help="number of chat tabs")
    args = parser.parse_args()

    use_ollama = args.backend == "ollama" or (args.backend == "auto" and ollama_available(args.host))
    if use_ollama:
        backend = OllamaBackend(model=args.model, host=args.host)
        label = f"Ollama: {args.model}"
    else:
        backend = MockBackend(startup_delay=0.3, delay_per_chunk=args.delay)
        label = "mock model"
        if args.backend == "auto":
            print(f"Ollama was not found at {args.host}; using the mock model.")
    print(f"Backend: {label}")
    pool = WorkerPool(backend, num_workers=args.workers, queue_size=args.queue,
                      max_concurrent_backend=args.permits).start()
    controller = ChatController(pool)  # must exist before the window registers its listeners

    app = QApplication(sys.argv)
    window = MainWindow(pool, controller, chats=args.chats)
    window.setWindowTitle(f"Concurrent Chatbot - {label}")
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
