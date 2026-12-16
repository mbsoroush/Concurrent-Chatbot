"""The Qt window. It only shows what the pool is doing; all threading logic
lives in concurrent_chatbot/.

Threads and Qt
--------------
Qt widgets may only be touched from the GUI (main) thread. Our pool calls its
listeners from WORKER threads. The bridge below turns each callback into a Qt
signal; emitting a signal from another thread delivers it to the GUI thread's
event loop, where it is handled safely.
"""
from __future__ import annotations

from typing import Dict, List, Optional

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QKeySequence, QShortcut, QTextCursor
from PySide6.QtWidgets import (QAbstractItemView, QHBoxLayout, QHeaderView, QLabel,
                               QMainWindow, QPlainTextEdit, QPushButton, QSplitter,
                               QTableWidget, QTableWidgetItem, QTabWidget, QTextEdit,
                               QVBoxLayout, QWidget)

from concurrent_chatbot import BufferFull, ChatController, ChatRequest, PoolClosed, State, WorkerPool
from concurrent_chatbot.chat_request import TERMINAL

STATUS_TEXT = {
    State.QUEUED: "queued...",
    State.WAITING: "waiting for a free model slot...",
    State.RUNNING: "generating...",
    State.DONE: "ready",
    State.CANCELLED: "cancelled",
    State.FAILED: "failed",
    State.TIMED_OUT: "timed out",
}


def seconds(value: Optional[float]) -> str:
    return "" if value is None else f"{value:.2f}"


class PoolBridge(QObject):
    """Worker-thread callbacks in, Qt signals out."""

    state_changed = Signal(object, object, object)  # request, old state, new state
    chunk = Signal(object, str)                     # request, text

    def __init__(self, pool: WorkerPool) -> None:
        super().__init__()
        pool.add_state_listener(lambda req, old, new: self.state_changed.emit(req, old, new))
        pool.add_chunk_listener(lambda req, text: self.chunk.emit(req, text))


class ChatTab(QWidget):
    def __init__(self, session_id: str, controller: ChatController) -> None:
        super().__init__()
        self.session_id = session_id
        self.controller = controller
        self.current: Optional[ChatRequest] = None

        self.view = QTextEdit()
        self.view.setReadOnly(True)
        self.input = QPlainTextEdit()
        self.input.setPlaceholderText("Type a message... (Cmd+Return to send)")
        self.input.setFixedHeight(70)
        self.send_button = QPushButton("Send")
        self.stop_button = QPushButton("Stop")
        self.stop_button.setEnabled(False)
        self.status = QLabel("ready")

        buttons = QVBoxLayout()
        buttons.addWidget(self.send_button)
        buttons.addWidget(self.stop_button)
        bottom = QHBoxLayout()
        bottom.addWidget(self.input, 1)
        bottom.addLayout(buttons)
        layout = QVBoxLayout(self)
        layout.addWidget(self.view, 1)
        layout.addLayout(bottom)
        layout.addWidget(self.status)

        self.send_button.clicked.connect(self.send)
        self.stop_button.clicked.connect(self.stop)
        QShortcut(QKeySequence("Ctrl+Return"), self.input).activated.connect(self.send)

    def send(self) -> None:
        text = self.input.toPlainText().strip()
        if not text:
            return
        try:
            request = self.controller.send(self.session_id, text)
        except (BufferFull, PoolClosed):
            self.status.setText("the request queue is full, try again in a moment")
            return
        if request is None:
            return  # the previous reply is still being produced
        self.current = request
        self._append(f"You: {text}\nBot: ")
        self.input.clear()
        self._set_busy(True)

    def stop(self) -> None:
        self.controller.cancel(self.session_id)

    def on_state(self, request: ChatRequest, old, new: State) -> None:
        if request is not self.current:
            return
        text = STATUS_TEXT[new]
        if new is State.FAILED and request.error:
            text += f": {request.error}"
        self.status.setText(text)
        if new in TERMINAL:
            self._append("" if new is State.DONE else f" [{new.value}]")
            self._append("\n\n")
            self.current = None
            self._set_busy(False)

    def on_chunk(self, request: ChatRequest, text: str) -> None:
        if request is self.current:
            self._append(text)

    def _set_busy(self, busy: bool) -> None:
        self.send_button.setEnabled(not busy)
        self.stop_button.setEnabled(busy)

    def _append(self, text: str) -> None:
        cursor = self.view.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        cursor.insertText(text)
        self.view.setTextCursor(cursor)
        self.view.ensureCursorVisible()


class MonitorPanel(QWidget):
    """Live view of the pool: counters plus one row per request."""

    COLUMNS = ["ID", "Chat", "State", "Worker", "Wait (s)", "First token (s)", "Total (s)"]
    MAX_ROWS = 300

    def __init__(self, pool: WorkerPool) -> None:
        super().__init__()
        self.pool = pool
        self.summary = QLabel()
        self.table = QTableWidget(0, len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(self.COLUMNS)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setStretchLastSection(True)
        self.table.verticalHeader().setVisible(False)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Thread pool monitor"))
        layout.addWidget(self.summary)
        layout.addWidget(self.table, 1)

        self._items: Dict[int, List[QTableWidgetItem]] = {}
        self._active: Dict[int, ChatRequest] = {}
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(200)
        self.refresh()

    def on_state(self, request: ChatRequest, old, new: State) -> None:
        if request.id not in self._items:
            self._add_row(request)
        items = self._items[request.id]
        items[2].setText(new.value)
        items[3].setText(request.worker_name or "-")
        if new in TERMINAL:
            self._active.pop(request.id, None)
        else:
            self._active[request.id] = request
        self._fill_times(request, items)

    def refresh(self) -> None:
        snap = self.pool.snapshot()
        self.summary.setText(f"Workers busy: {snap['busy']} of {snap['workers']}    "
                             f"Waiting in queue: {snap['queued']}")
        for request in list(self._active.values()):
            self._fill_times(request, self._items[request.id])

    def _fill_times(self, request: ChatRequest, items: List[QTableWidgetItem]) -> None:
        metrics = request.metrics()
        items[4].setText(seconds(metrics["queue_wait"]))
        items[5].setText(seconds(metrics["time_to_first_token"]))
        if request.state in TERMINAL:
            items[6].setText(seconds(metrics["total"]))
        else:  # still running: show the time so far
            import time
            items[6].setText(seconds(time.monotonic() - request.created_at))

    def _add_row(self, request: ChatRequest) -> None:
        row = self.table.rowCount()
        self.table.insertRow(row)
        items = [QTableWidgetItem(str(request.id)), QTableWidgetItem(request.session_id)]
        items += [QTableWidgetItem("") for _ in range(len(self.COLUMNS) - 2)]
        for column, item in enumerate(items):
            self.table.setItem(row, column, item)
        self._items[request.id] = items
        self.table.scrollToBottom()
        while self.table.rowCount() > self.MAX_ROWS:  # forget the oldest rows
            oldest = int(self.table.item(0, 0).text())
            self.table.removeRow(0)
            self._items.pop(oldest, None)
            self._active.pop(oldest, None)


class MainWindow(QMainWindow):
    def __init__(self, pool: WorkerPool, controller: ChatController, chats: int = 4) -> None:
        super().__init__()
        self.pool = pool
        self.setWindowTitle("Concurrent Chatbot")
        self.resize(1150, 650)

        self.bridge = PoolBridge(pool)
        self.tabs = QTabWidget()
        self.chat_tabs: Dict[str, ChatTab] = {}
        for i in range(chats):
            session_id = f"chat-{i + 1}"
            tab = ChatTab(session_id, controller)
            self.chat_tabs[session_id] = tab
            self.tabs.addTab(tab, f"Chat {i + 1}")
        self.monitor = MonitorPanel(pool)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self.tabs)
        splitter.addWidget(self.monitor)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        self.setCentralWidget(splitter)

        self.bridge.state_changed.connect(self._on_state)
        self.bridge.chunk.connect(self._on_chunk)

    def _on_state(self, request, old, new) -> None:
        self.monitor.on_state(request, old, new)
        tab = self.chat_tabs.get(request.session_id)
        if tab is not None:
            tab.on_state(request, old, new)

    def _on_chunk(self, request, text) -> None:
        tab = self.chat_tabs.get(request.session_id)
        if tab is not None:
            tab.on_chunk(request, text)

    def closeEvent(self, event) -> None:
        # Stop accepting work, cancel what is left, wait for the threads to end.
        self.pool.shutdown(cancel_pending=True, wait=True, timeout=2)
        event.accept()
