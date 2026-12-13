"""Агент поддержки, который отвечает по памяти: ищет нужное и связывает найденное.

У модели нет доступа к нашим данным. База здесь — набор связанных объектов, и
агент сначала ищет в ней по вопросу: ближайшее по смыслу, затем соседей
найденного по связям. Модель получает не всю память, а только найденное — и
отвечает по нему.

Запуск: ``python hw4_agent.py "вопрос"`` — консоль, стандартная библиотека.
Веб-режим с потоковым ответом — ``hw4_web.py``. Обоим нужен
OpenAI-совместимый сервис с моделью для ответа и моделью эмбеддингов.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from collections.abc import Callable, Iterator, Sequence
from http.client import HTTPException
from pathlib import Path
from typing import Any, TextIO

from hw4_memory import Found, Memory, MemoryDataError, load_memory

DEFAULT_QUESTION = "У меня аллергия на креветки. Что мне нельзя заказывать?"
DEFAULT_DATA_PATH = Path(__file__).with_name("memory.json")
DEFAULT_BASE_URL = "http://127.0.0.1:1234/v1"  # LM Studio
DEFAULT_MODEL = "qwen/qwen3.5-9b"  # пример: укажи модель своего провайдера
DEFAULT_EMBED_MODEL = "text-embedding-bge-m3"  # пример: укажи модель эмбеддингов
DEFAULT_API_KEY_ENV = "HW4_API_KEY"
REQUEST_TIMEOUT_SECONDS = 60
HYBRID = "hybrid"  # по смыслу и по связям
VECTOR = "vector"  # только по смыслу
SSE_DATA_PREFIX = b"data:"
SSE_DONE_LINE = b"data: [DONE]"  # этой строкой сервис модели закрывает поток

SYSTEM_PROMPT = (
    "Ты — агент поддержки сервиса доставки обедов «Термос». Отвечай только по "
    "найденным записям и связям между ними. Связи — проверенные факты: состав "
    "блюда указан в связях, даже если в описании его нет. Если ответа в найденном "
    "нет, честно скажи об этом и предложи написать в поддержку. Отвечай кратко "
    "и по-русски."
)

# Что считаем сбоем сервиса модели: связь, обрыв тела ответа и не тот формат.
# Обрыв (IncompleteRead) — не OSError, поэтому HTTPException перечислен явно.
SERVICE_FAILURES = (
    OSError,
    HTTPException,
    ValueError,
    KeyError,
    IndexError,
    TypeError,
    AttributeError,
)


class ServiceError(Exception):
    """Сервис модели недоступен или прислал не тот формат, который мы ждём."""


def _vectors(reply: Any) -> list[list[float]]:
    """Векторы из ответа ``/embeddings``; у каждого есть номер текста."""
    return [item["embedding"] for item in sorted(reply["data"], key=lambda item: item["index"])]


def _answer(reply: Any) -> str:
    """Текст ответа из ``/chat/completions``."""
    content = reply["choices"][0]["message"]["content"]
    if not isinstance(content, str) or not content.strip():
        raise ValueError("в ответе нет текста")
    return content


def _chunk_text(line: bytes) -> str:
    """Кусок текста из строки ``data: {...}``; служебная строка даёт пустую строку.

    Служебного в потоке много: пустые строки-разделители, комментарии и куски
    без текста — например, с «рассуждением» модели или одной статистикой.
    """
    if not line.startswith(SSE_DATA_PREFIX):
        return ""
    data = line[len(SSE_DATA_PREFIX) :].strip()
    if not data:
        return ""
    chunk = json.loads(data)
    choices = chunk.get("choices") or []
    if not choices:
        return ""
    content = (choices[0].get("delta") or {}).get("content")
    return content if isinstance(content, str) else ""


class ModelService:
    """Клиент OpenAI-совместимого сервиса: эмбеддинги и ответы модели."""

    def __init__(
        self,
        base_url: str,
        model: str,
        embed_model: str,
        api_key: str | None = None,
        *,
        timeout: float = REQUEST_TIMEOUT_SECONDS,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.embed_model = embed_model
        self.api_key = api_key
        self.timeout = timeout

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Тексты → векторы: по одному на текст, в том же порядке."""
        payload = {"model": self.embed_model, "input": list(texts)}
        return self._post("/embeddings", payload, _vectors)

    def ask(self, messages: list[dict[str, Any]]) -> str:
        """Ответ модели на готовый список сообщений."""
        return self._post("/chat/completions", {"model": self.model, "messages": messages}, _answer)

    def stream(self, messages: list[dict[str, Any]]) -> Iterator[str]:
        """Куски ответа по мере генерации — так же, как их присылает сервис.

        Ответ идёт потоком SSE: по строке ``data: {...}`` на кусок. ``[DONE]``
        закрывает поток, служебные строки пропускаются.
        """
        payload = {"model": self.model, "messages": messages, "stream": True}
        request = self._request("/chat/completions", payload)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                for line in response:
                    if line.strip() == SSE_DONE_LINE:
                        break
                    text = _chunk_text(line)
                    if text:
                        yield text
        except SERVICE_FAILURES as exc:
            raise ServiceError(f"/chat/completions: {exc}") from exc

    def _request(self, endpoint: str, payload: dict[str, Any]) -> urllib.request.Request:
        """POST-запрос с JSON; ключ, если задан, уходит заголовком."""
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return urllib.request.Request(
            self.base_url + endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )

    def _post(self, endpoint: str, payload: dict[str, Any], read: Callable[[Any], Any]) -> Any:
        """POST с JSON и разбор ответа; любой сбой — ``ServiceError``."""
        request = self._request(endpoint, payload)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return read(json.loads(response.read()))
        except SERVICE_FAILURES as exc:
            raise ServiceError(f"{endpoint}: {exc}") from exc


def context_text(found: Found, memory: Memory) -> str:
    """Найденное — текстом для запроса: записи, соседи по связям и сами связи."""
    lines = ["Найдено по смыслу:"]
    lines += [f"- {hit.obj.name}: {hit.obj.text}" for hit in found.by_meaning]
    if found.by_links:
        lines.append("Найдено по связям:")
        lines += [f"- {obj.name}: {obj.text}" for obj in found.by_links]
    relation_lines = memory.relation_lines(found)
    if relation_lines:
        lines.append("Связи:")
        lines += [f"- {line}" for line in relation_lines]
    return "\n".join(lines)


def build_messages(question: str, context: str) -> list[dict[str, Any]]:
    """Запрос для модели: инструкция с найденным и вопрос."""
    return [
        {"role": "system", "content": f"{SYSTEM_PROMPT}\n\n{context}"},
        {"role": "user", "content": question},
    ]


def print_found(found: Found, memory: Memory, out: TextIO | None = None) -> None:
    """Показать поиск: близость по смыслу, добавленное по связям и связи."""
    out = out if out is not None else sys.stdout
    out.write("\nПо смыслу:\n")
    for hit in found.by_meaning:
        out.write(f"  {hit.score:.2f}  {hit.obj.name}\n")
    if found.by_links:
        out.write("По связям добавились: ")
        out.write(", ".join(obj.name for obj in found.by_links) + "\n")
    else:
        out.write("По связям: ничего не добавилось\n")
    for line in memory.relation_lines(found):
        out.write(f"  {line}\n")


def answer(
    question: str,
    memory: Memory,
    service: ModelService,
    *,
    use_graph: bool = True,
    out: TextIO | None = None,
) -> None:
    """Найти нужное по вопросу, напечатать поиск и ответ модели."""
    out = out if out is not None else sys.stdout
    found = memory.search(question, service.embed, use_graph=use_graph)
    print_found(found, memory, out)
    reply = service.ask(build_messages(question, context_text(found, memory)))
    out.write(f"\nОтвет: {reply}\n")


def configure_stdio() -> None:
    """UTF-8 для stdout/stderr: под Windows кириллица и «кавычки» иначе ломаются."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8")
        except (OSError, ValueError):
            # Поток перенаправлен или закрыт — остаёмся в его текущей кодировке.
            pass


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Агент поддержки с памятью: поиск по смыслу и по связям"
    )
    parser.add_argument(
        "question", nargs="?", default=DEFAULT_QUESTION, help="вопрос агенту; по умолчанию — пример"
    )
    parser.add_argument(
        "--data", type=Path, default=DEFAULT_DATA_PATH, help="файл памяти: объекты и связи"
    )
    parser.add_argument(
        "--search",
        choices=(HYBRID, VECTOR),
        default=HYBRID,
        help="hybrid — по смыслу и по связям; vector — только по смыслу",
    )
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
    print(f"Поиск: {'по смыслу и по связям' if args.search == HYBRID else 'только по смыслу'}")
    print(f"\nВопрос: {args.question}")
    service = ModelService(
        args.base_url, args.model, args.embed_model, os.environ.get(args.api_key_env)
    )
    try:
        memory.build_index(service.embed)
        answer(args.question, memory, service, use_graph=args.search == HYBRID)
    except ServiceError as exc:
        print(f"\nСервис модели: {exc}", file=sys.stderr)
        print("Проверьте, что сервис модели запущен и в нём загружены обе модели.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
