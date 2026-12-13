"""Тесты веб-режима без сети: сервер на свободном порту, заглушки из test_hw4."""

from __future__ import annotations

import json
import threading
import time
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import uvicorn

from hw4_agent import ServiceError
from hw4_memory import Memory
from hw4_web import create_app
from test_hw4 import QUESTION, FakeService, _memory

SERVER_TIMEOUT_S = 10.0


def _app_parts() -> tuple[Memory, FakeService]:
    service = FakeService()
    memory = _memory()
    memory.build_index(service.embed)
    return memory, service


@contextmanager
def _server(memory: Memory, service: FakeService) -> Iterator[str]:
    """Временный сервер на порту 0: свободный порт выбирает ОС."""
    config = uvicorn.Config(
        create_app(memory, service), host="127.0.0.1", port=0, log_level="warning"
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + SERVER_TIMEOUT_S
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.01)
    assert server.started, "сервер не стартовал"
    try:
        yield f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"
    finally:
        # В фоновом потоке сигналов нет: останавливаем только флагом, иначе join висит.
        server.should_exit = True
        thread.join(timeout=SERVER_TIMEOUT_S)


def _chat(url: str, *, use_graph: bool = True) -> bytes:
    request = urllib.request.Request(
        url + "/api/chat",
        data=json.dumps({"question": QUESTION, "use_graph": use_graph}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=SERVER_TIMEOUT_S) as response:
        return response.read()


def _events(body: bytes) -> list[tuple[str, dict[str, Any]]]:
    """Кадры SSE: имя события и разобранный JSON из data."""
    events = []
    for frame in body.decode("utf-8").split("\n\n"):
        if not frame.strip():
            continue
        event = "message"
        data = []
        for line in frame.split("\n"):
            if line.startswith("event: "):
                event = line[len("event: ") :]
            elif line.startswith("data: "):
                data.append(line[len("data: ") :])
        events.append((event, json.loads("\n".join(data))))
    return events


def test_page_has_mode_toggles() -> None:
    memory, service = _app_parts()
    with _server(memory, service) as url:
        with urllib.request.urlopen(url + "/", timeout=SERVER_TIMEOUT_S) as page:
            html = page.read().decode("utf-8")

    assert "Поиск по смыслу" in html
    assert "Связи" in html
    assert 'id="graph"' in html


def test_chat_streams_found_then_tokens() -> None:
    memory, service = _app_parts()
    with _server(memory, service) as url:
        events = _events(_chat(url))

    assert [event for event, _ in events] == ["found", "token", "token"]
    found = events[0][1]
    assert found["by_meaning"][0] == {"name": "Креветки", "score": 1.0}
    assert found["by_links"] == ["Ризотто"]
    assert found["relations"] == [
        "Том-ям с креветками содержит: Креветки",
        "Ризотто содержит: Молочные продукты",
    ]
    assert "".join(data["text"] for _, data in events[1:]) == "Ответ по найденному."


def test_chat_without_graph_has_no_links() -> None:
    memory, service = _app_parts()
    with _server(memory, service) as url:
        events = _events(_chat(url, use_graph=False))

    found = events[0][1]
    assert found["by_links"] == []
    assert found["relations"] == []


def test_chat_reports_model_failure_as_event() -> None:
    class BrokenStream(FakeService):
        def stream(self, messages: list[dict[str, Any]]) -> Iterator[str]:
            raise ServiceError("сервис недоступен")

    service = BrokenStream()
    memory = _memory()
    memory.build_index(service.embed)
    with _server(memory, service) as url:
        events = _events(_chat(url))

    assert events[0][0] == "found"
    assert events[-1][0] == "error"
    assert "сервис недоступен" in events[-1][1]["text"]


def test_chat_sets_sse_headers() -> None:
    memory, service = _app_parts()
    with _server(memory, service) as url:
        request = urllib.request.Request(
            url + "/api/chat",
            data=json.dumps({"question": QUESTION}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=SERVER_TIMEOUT_S) as response:
            assert response.status == 200
            assert response.headers["Content-Type"].startswith("text/event-stream")
            assert response.headers["Cache-Control"] == "no-cache"
            response.read()
