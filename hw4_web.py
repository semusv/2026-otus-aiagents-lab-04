"""Веб-режим: страница чата и потоковый ответ по найденной памяти.

Ответ идёт по Server-Sent Events (SSE): сервер держит соединение открытым и
шлёт события строками ``event:`` и ``data:``, а браузер показывает их сразу.
Сначала приходит ``found`` — что нашлось по смыслу и по связям, затем ``token``
— куски ответа, а сбой сервиса модели уходит событием ``error``.

Запуск: ``uv run python hw4_web.py`` → http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.sse import EventSourceResponse, format_sse_event
from pydantic import BaseModel

from hw4_agent import (
    DEFAULT_API_KEY_ENV,
    DEFAULT_BASE_URL,
    DEFAULT_DATA_PATH,
    DEFAULT_EMBED_MODEL,
    DEFAULT_MODEL,
    ModelService,
    ServiceError,
    build_messages,
    configure_stdio,
    context_text,
)
from hw4_memory import Found, Memory, MemoryDataError, load_memory

HOST = "127.0.0.1"
DEFAULT_PORT = 8000
PAGE_FILE = Path(__file__).with_name("hw4_index.html")
EVENT_FOUND = "found"
EVENT_TOKEN = "token"
EVENT_ERROR = "error"
# Без этих заголовков прокси копит события и отдаёт их пачкой — поток не виден.
SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


class ChatRequest(BaseModel):
    """Вопрос и положение тумблера «Связи»: браузер присылает их с каждым запросом."""

    question: str
    use_graph: bool = True


def found_payload(found: Found, memory: Memory) -> dict[str, object]:
    """Найденное для браузера: имена, оценки и готовые строки связей."""
    return {
        "by_meaning": [
            {"name": hit.obj.name, "score": round(hit.score, 2)} for hit in found.by_meaning
        ],
        "by_links": [obj.name for obj in found.by_links],
        "relations": memory.relation_lines(found),
    }


def _sse(event: str, data: dict[str, object]) -> bytes:
    return format_sse_event(event=event, data_str=json.dumps(data, ensure_ascii=False))


def sse_frames(memory: Memory, service: ModelService, body: ChatRequest) -> Iterator[bytes]:
    """Найденное и куски ответа кадрами SSE; сбой модели — тоже событием.

    Статус ответа уже отправлен, поэтому ошибку нельзя отдать HTTP-кодом:
    иначе браузер получит оборванный поток без объяснения.
    """
    try:
        found = memory.search(body.question, service.embed, use_graph=body.use_graph)
    except ServiceError as exc:
        yield _sse(EVENT_ERROR, {"text": str(exc)})
        return
    yield _sse(EVENT_FOUND, found_payload(found, memory))
    messages = build_messages(body.question, context_text(found, memory))
    try:
        for chunk in service.stream(messages):
            yield _sse(EVENT_TOKEN, {"text": chunk})
    except ServiceError as exc:
        yield _sse(EVENT_ERROR, {"text": str(exc)})


def create_app(memory: Memory, service: ModelService) -> FastAPI:
    """Приложение с одной памятью: страница чата и потоковый эндпоинт."""
    app = FastAPI(title="Агент поддержки «Термос»: память и поток", redoc_url=None)

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index() -> HTMLResponse:
        return HTMLResponse(PAGE_FILE.read_text(encoding="utf-8"))

    # response_class не ставим: эндпоинт сам возвращает готовый Response.
    @app.post("/api/chat")
    def chat(body: ChatRequest) -> EventSourceResponse:
        """Найденное и ответ агента потоком SSE-событий."""
        return EventSourceResponse(sse_frames(memory, service, body), headers=SSE_HEADERS)

    return app


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Веб-режим: память агента и потоковый ответ")
    parser.add_argument(
        "--data", type=Path, default=DEFAULT_DATA_PATH, help="файл памяти: объекты и связи"
    )
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="порт веб-сервера")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="OpenAI-совместимый endpoint")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="имя модели для ответа")
    parser.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL, help="имя модели эмбеддингов")
    parser.add_argument(
        "--api-key-env",
        default=DEFAULT_API_KEY_ENV,
        help="имя переменной окружения с ключом (локальному LM Studio ключ не нужен)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    configure_stdio()
    args = _parse_args(argv)
    try:
        memory = load_memory(args.data)
    except MemoryDataError as exc:
        print(f"Память: {exc}", file=sys.stderr)
        return 2
    print(
        f"Память: {args.data.name} — объектов: {len(memory.objects)}, "
        f"связей: {len(memory.relations)}"
    )
    print(f"Модели: {args.model} (ответ), {args.embed_model} (эмбеддинги) — {args.base_url}")
    service = ModelService(
        args.base_url, args.model, args.embed_model, os.environ.get(args.api_key_env)
    )
    try:
        memory.build_index(service.embed)
    except ServiceError as exc:
        print(f"Сервис модели: {exc}", file=sys.stderr)
        print("Проверьте, что сервис модели запущен и в нём загружены обе модели.", file=sys.stderr)
        return 1
    print(f"Страница: http://{HOST}:{args.port}")
    uvicorn.run(create_app(memory, service), host=HOST, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
