"""Тесты без сети и ключей: векторы подставляет заглушка, ответ модели — сценарий."""

from __future__ import annotations

import io
import json
import urllib.request
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest

import hw4_agent
from hw4_agent import (
    DEFAULT_QUESTION,
    SYSTEM_PROMPT,
    ModelService,
    ServiceError,
    build_messages,
    context_text,
    main,
)
from hw4_memory import (
    Memory,
    MemoryDataError,
    MemoryObject,
    Relation,
    cosine,
    load_memory,
)

# Вектор текста — маркер из него; всё остальное получает нейтральный вектор.
MARKERS: dict[str, tuple[float, float, float]] = {
    "креветк": (1.0, 0.0, 0.0),
    "молочн": (0.0, 1.0, 0.0),
}
NEUTRAL = (0.0, 0.0, 1.0)
QUESTION = "У меня аллергия на креветки. Что мне нельзя заказывать?"


class FakeEmbedder:
    """Эмбеддер-заглушка: детерминированные векторы, без сервиса модели."""

    def __init__(self) -> None:
        self.texts: list[str] = []

    def __call__(self, texts: Sequence[str]) -> list[list[float]]:
        self.texts.extend(texts)
        return [self._vector(text) for text in texts]

    @staticmethod
    def _vector(text: str) -> list[float]:
        vector = next((v for marker, v in MARKERS.items() if marker in text.lower()), NEUTRAL)
        return list(vector)


class FakeHTTP:
    """Подмена ``urllib.request.urlopen``: ответы по сценарию, запросы записываются."""

    def __init__(self) -> None:
        self.replies: list[bytes | Exception] = []
        self.requests: list[tuple[str, dict[str, Any]]] = []

    def __call__(self, request: urllib.request.Request, timeout: float) -> io.BytesIO:
        self.requests.append((request.full_url, json.loads(request.data)))
        if not self.replies:
            raise AssertionError("FakeHTTP: сценарий закончился")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return io.BytesIO(reply)


class FakeService:
    """Сервис-заглушка: эмбеддинги — заглушка, ответ модели — фиксированный текст."""

    def __init__(self, *_: object, **__: object) -> None:
        self.embedder = FakeEmbedder()
        self.requests: list[list[dict[str, Any]]] = []

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return self.embedder(texts)

    def ask(self, messages: list[dict[str, Any]]) -> str:
        self.requests.append(messages)
        return "Ответ по найденному."

    def stream(self, messages: list[dict[str, Any]]) -> Iterator[str]:
        self.requests.append(messages)
        yield "Ответ "
        yield "по найденному."


def _memory() -> Memory:
    """Крошечная память: два аллергена, два блюда и правило без связей."""
    objects = [
        MemoryObject("shrimp", "Креветки", "Пищевой аллерген."),
        MemoryObject("dairy", "Молочные продукты", "Пищевой аллерген."),
        MemoryObject("tom-yam", "Том-ям с креветками", "Суп на кокосовом молоке."),
        MemoryObject("risotto", "Ризотто", "Рис с пармезаном."),
        MemoryObject("delivery", "Доставка", "Москва и Казань."),
    ]
    relations = [
        Relation("tom-yam", "содержит", "shrimp"),
        Relation("risotto", "содержит", "dairy"),
    ]
    return Memory(objects, relations)


def _memory_file(tmp_path: Path) -> Path:
    """Файл памяти для командной строки — в той же структуре, что memory.json."""
    path = tmp_path / "memory.json"
    path.write_text(
        json.dumps(
            {
                "objects": [
                    {"id": "shrimp", "name": "Креветки", "text": "Пищевой аллерген."},
                    {"id": "dairy", "name": "Молочные продукты", "text": "Пищевой аллерген."},
                    {"id": "tom-yam", "name": "Том-ям с креветками", "text": "Суп."},
                    {"id": "risotto", "name": "Ризотто", "text": "Рис с пармезаном."},
                    {"id": "delivery", "name": "Доставка", "text": "Москва и Казань."},
                ],
                "relations": [
                    {"from": "tom-yam", "type": "содержит", "to": "shrimp"},
                    {"from": "risotto", "type": "содержит", "to": "dairy"},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return path


@pytest.fixture
def service(monkeypatch: pytest.MonkeyPatch) -> FakeService:
    fake = FakeService()
    monkeypatch.setattr(hw4_agent, "ModelService", lambda *args, **kwargs: fake)
    return fake


def test_load_memory_reads_objects_and_relations(tmp_path: Path) -> None:
    memory = load_memory(_memory_file(tmp_path))

    assert list(memory.objects) == ["shrimp", "dairy", "tom-yam", "risotto", "delivery"]
    assert memory.objects["tom-yam"].line() == "Том-ям с креветками. Суп."
    assert memory.links["shrimp"] == [Relation("tom-yam", "содержит", "shrimp")]


def test_load_memory_rejects_broken_data(tmp_path: Path) -> None:
    with pytest.raises(MemoryDataError, match="не удалось прочитать"):
        load_memory(tmp_path / "missing.json")

    broken = tmp_path / "broken.json"
    broken.write_text("{", encoding="utf-8")
    with pytest.raises(MemoryDataError, match="не удалось прочитать"):
        load_memory(broken)

    unknown = tmp_path / "unknown.json"
    unknown.write_text(
        json.dumps(
            {
                "objects": [{"id": "shrimp", "name": "Креветки", "text": "Аллерген."}],
                "relations": [{"from": "shrimp", "type": "содержит", "to": "нет-такого"}],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    with pytest.raises(MemoryDataError, match="неизвестный объект"):
        load_memory(unknown)


def test_cosine_orders_by_similarity() -> None:
    assert cosine([1.0, 0.0], [2.0, 0.0]) == pytest.approx(1.0)
    assert cosine([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    query = FakeEmbedder()([QUESTION])[0]
    shrimp = FakeEmbedder()(["Креветки"])[0]
    dairy = FakeEmbedder()(["Молочные продукты"])[0]
    assert cosine(query, shrimp) > cosine(query, dairy)


def test_search_by_meaning_takes_top_objects() -> None:
    memory = _memory()
    memory.build_index(FakeEmbedder())

    found = memory.search(QUESTION, FakeEmbedder(), use_graph=False)

    assert [hit.obj.id for hit in found.by_meaning] == ["shrimp", "tom-yam", "dairy"]
    scores = [hit.score for hit in found.by_meaning]
    assert scores == sorted(scores, reverse=True)
    assert found.by_links == [] and found.relations == []


def test_graph_holds_relations_in_both_directions() -> None:
    memory = _memory()
    relation = Relation("tom-yam", "содержит", "shrimp")

    assert memory.links["tom-yam"] == [relation]
    assert memory.links["shrimp"] == [relation]
    assert relation.other("tom-yam") == "shrimp"
    assert relation.other("shrimp") == "tom-yam"


def test_hybrid_adds_neighbours_without_duplicates() -> None:
    memory = _memory()
    memory.build_index(FakeEmbedder())

    found = memory.search(QUESTION, FakeEmbedder())

    assert [obj.id for obj in found.by_links] == ["risotto"]
    assert memory.relation_lines(found) == [
        "Том-ям с креветками содержит: Креветки",
        "Ризотто содержит: Молочные продукты",
    ]


def test_context_and_messages_hold_only_found_objects() -> None:
    memory = _memory()
    memory.build_index(FakeEmbedder())
    found = memory.search(QUESTION, FakeEmbedder())

    context = context_text(found, memory)
    messages = build_messages(QUESTION, context)

    assert "Ризотто" in context  # сосед, найденный по связям
    assert "Доставка" not in context  # в поиск не попало
    assert "Том-ям с креветками содержит: Креветки" in context
    assert messages[0]["role"] == "system"
    assert SYSTEM_PROMPT in messages[0]["content"] and context in messages[0]["content"]
    assert messages[1] == {"role": "user", "content": QUESTION}


def test_model_service_sends_requests_and_wraps_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    http = FakeHTTP()
    monkeypatch.setattr(urllib.request, "urlopen", http)
    service = ModelService("http://offline.invalid/v1", "llm", "embed")

    http.replies.append(
        json.dumps(
            {
                "data": [
                    {"index": 1, "embedding": [0.0, 1.0]},
                    {"index": 0, "embedding": [1.0, 0.0]},
                ]
            }
        ).encode()
    )
    assert service.embed(["первый", "второй"]) == [[1.0, 0.0], [0.0, 1.0]]
    url, payload = http.requests[0]
    assert url == "http://offline.invalid/v1/embeddings"
    assert payload == {"model": "embed", "input": ["первый", "второй"]}

    http.replies.append(json.dumps({"choices": [{"message": {"content": "Ответ."}}]}).encode())
    assert service.ask([{"role": "user", "content": "вопрос"}]) == "Ответ."
    assert http.requests[1][0] == "http://offline.invalid/v1/chat/completions"

    for reply in (OSError("нет связи"), "не json".encode(), b'{"choices": []}'):
        http.replies.append(reply)
        with pytest.raises(ServiceError):
            service.ask([])


def test_model_stream_reads_chunks_until_done(monkeypatch: pytest.MonkeyPatch) -> None:
    def frame(payload: dict[str, Any]) -> bytes:
        return ("data: " + json.dumps(payload, ensure_ascii=False) + "\n\n").encode()

    http = FakeHTTP()
    monkeypatch.setattr(urllib.request, "urlopen", http)
    service = ModelService("http://offline.invalid/v1", "llm", "embed")
    http.replies.append(
        frame({"choices": [{"delta": {"reasoning_content": "думаю"}}]})
        + frame({"choices": [{"delta": {"content": "При"}}]})
        + b"\n"
        + b"data: [DONE]\n\n"
        + frame({"choices": [{"delta": {"content": "после"}}]})
    )

    assert list(service.stream([{"role": "user", "content": "вопрос"}])) == ["При"]
    url, payload = http.requests[0]
    assert url == "http://offline.invalid/v1/chat/completions"
    assert payload["stream"] is True


def test_model_stream_wraps_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    http = FakeHTTP()
    monkeypatch.setattr(urllib.request, "urlopen", http)
    service = ModelService("http://offline.invalid/v1", "llm", "embed")

    http.replies.append(OSError("нет связи"))
    with pytest.raises(ServiceError, match="/chat/completions"):
        list(service.stream([]))

    http.replies.append("data: не json\n\n".encode())
    with pytest.raises(ServiceError, match="/chat/completions"):
        list(service.stream([]))


def test_main_prints_search_and_answer(
    tmp_path: Path, service: FakeService, capsys: pytest.CaptureFixture[str]
) -> None:
    memory_file = _memory_file(tmp_path)

    assert main(["--data", str(memory_file), QUESTION]) == 0

    out = capsys.readouterr().out
    assert "По смыслу:" in out and "1.00  Креветки" in out
    assert "По связям добавились: Ризотто" in out
    assert "Ризотто содержит: Молочные продукты" in out
    assert "Вопрос: " + QUESTION in out
    assert "Ответ: Ответ по найденному." in out
    assert service.requests[-1][-1] == {"role": "user", "content": QUESTION}


def test_main_uses_default_question(
    service: FakeService, capsys: pytest.CaptureFixture[str]
) -> None:
    # Заодно проверяется, что memory.json из папки читается: он же и данные по умолчанию.
    assert main([]) == 0

    assert f"Вопрос: {DEFAULT_QUESTION}" in capsys.readouterr().out


def test_main_vector_mode_skips_links(
    tmp_path: Path, service: FakeService, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["--data", str(_memory_file(tmp_path)), "--search", "vector", QUESTION]) == 0

    out = capsys.readouterr().out
    assert "Поиск: только по смыслу" in out
    assert "По связям: ничего не добавилось" in out
    assert "содержит:" not in out


def test_main_reports_broken_memory_and_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    service: FakeService,
    capsys: pytest.CaptureFixture[str],
) -> None:
    broken = tmp_path / "broken.json"
    broken.write_text("{", encoding="utf-8")
    assert main(["--data", str(broken)]) == 2
    assert "Память:" in capsys.readouterr().err

    class BrokenService(FakeService):
        def embed(self, texts: Sequence[str]) -> list[list[float]]:
            raise ServiceError("нет связи")

    monkeypatch.setattr(hw4_agent, "ModelService", lambda *args, **kwargs: BrokenService())
    assert main(["--data", str(_memory_file(tmp_path))]) == 1
    assert "Сервис модели: нет связи" in capsys.readouterr().err
