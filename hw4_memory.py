"""Память агента: объекты, поиск по смыслу и связи между объектами.

Память — это то, что агент знает вне запроса. Здесь её приходится искать: в
запрос попадает не вся база, а только то, что относится к вопросу.

Ищут два способа, один за другим. По смыслу: каждый объект превращается в
вектор и сравнивается с вектором вопроса — так находятся объекты «про то же».
По связям: у найденного берутся соседи из графа — так находится то, чего в
текстах не написано. Вместе это гибридный поиск.

Векторы считает не этот модуль, а функция ``embed``, которую приносит агент.
``Memory`` не ходит в сеть, поэтому проверяется без сервиса модели.
Ответы модели и командная строка — в ``hw4_agent.py``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

# Сколько объектов берём по смыслу; остальные добавляют связи.
TOP_BY_MEANING = 3

# Тексты → векторы: по одному на текст, в том же порядке.
type Embed = Callable[[Sequence[str]], Sequence[Sequence[float]]]


class MemoryDataError(Exception):
    """Файл памяти не прочитан или устроен неправильно: без памяти агент не запускается."""


@dataclass(frozen=True)
class MemoryObject:
    """Одна запись памяти: идентификатор, название и текст."""

    id: str
    name: str
    text: str

    def line(self) -> str:
        """Строка для эмбеддинга: название вместе с текстом."""
        return f"{self.name}. {self.text}"


@dataclass(frozen=True)
class Relation:
    """Связь «объект A — тип → объект B». Тип — слово из данных, например «содержит»."""

    source: str
    kind: str
    target: str

    def other(self, object_id: str) -> str:
        """Другой конец связи."""
        return self.target if object_id == self.source else self.source


@dataclass(frozen=True)
class Hit:
    """Объект, найденный по смыслу, и его близость к вопросу."""

    obj: MemoryObject
    score: float


@dataclass(frozen=True)
class Found:
    """Результат поиска: найденное по смыслу, добавленное по связям и связи найденного."""

    by_meaning: list[Hit]
    by_links: list[MemoryObject]
    relations: list[Relation]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Близость двух векторов: 1 — одно и то же, 0 — ничего общего."""
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    length = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / length


class Memory:
    """Объекты, их векторы и граф связей."""

    def __init__(self, objects: Sequence[MemoryObject], relations: Sequence[Relation]) -> None:
        self.objects: dict[str, MemoryObject] = {}
        for obj in objects:
            if obj.id in self.objects:
                raise MemoryDataError(f"повторяющийся id объекта: {obj.id}")
            self.objects[obj.id] = obj
        if not self.objects:
            raise MemoryDataError("в памяти нет ни одного объекта")
        self.relations = list(relations)
        self.vectors: dict[str, Sequence[float]] = {}
        # Граф — словарь «объект → связи, в которых он участвует».
        self.links: dict[str, list[Relation]] = {object_id: [] for object_id in self.objects}
        for relation in self.relations:
            if relation.source not in self.objects or relation.target not in self.objects:
                raise MemoryDataError(
                    f"связь «{relation.source} — {relation.kind} → {relation.target}» "
                    "указывает на неизвестный объект"
                )
            self.links[relation.source].append(relation)
            self.links[relation.target].append(relation)

    def build_index(self, embed: Embed) -> None:
        """Посчитать векторы всех объектов — один раз при старте."""
        entries = list(self.objects.values())
        texts = [entry.line() for entry in entries]
        self.vectors = dict(zip((entry.id for entry in entries), embed(texts), strict=True))

    def search(self, question: str, embed: Embed, *, use_graph: bool = True) -> Found:
        """Найти ближайшие по смыслу объекты и добавить их соседей по связям.

        ``use_graph=False`` оставляет только поиск по смыслу — так видно, что
        дают связи.
        """
        if not self.vectors:
            raise RuntimeError("у памяти нет векторов: сначала вызовите build_index()")
        query = embed([question])[0]
        ranked = sorted(
            (Hit(obj, cosine(query, self.vectors[obj.id])) for obj in self.objects.values()),
            key=lambda hit: hit.score,
            reverse=True,
        )
        by_meaning = ranked[:TOP_BY_MEANING]
        if not use_graph:
            return Found(by_meaning, [], [])
        # Один шаг по графу, в обе стороны: связь читается и как «блюдо содержит
        # креветки», и как «креветки есть в блюде».
        known = {hit.obj.id for hit in by_meaning}
        by_links: list[MemoryObject] = []
        for hit in by_meaning:
            for relation in self.links[hit.obj.id]:
                neighbour = relation.other(hit.obj.id)
                if neighbour not in known:
                    known.add(neighbour)
                    by_links.append(self.objects[neighbour])
        # В контекст — связи, записанные от найденных объектов: у найденного блюда
        # это его состав. Обратная сторона не теряется: блюда, в которых есть
        # найденный ингредиент, уже добавлены соседями.
        touching = [relation for relation in self.relations if relation.source in known]
        return Found(by_meaning, by_links, touching)

    def relation_lines(self, found: Found) -> list[str]:
        """Связи найденных объектов построчно: «Пад-тай содержит: Креветки, Соя»."""
        grouped: dict[tuple[str, str], list[str]] = {}
        for relation in found.relations:
            grouped.setdefault((relation.source, relation.kind), []).append(relation.target)
        return [
            f"{self.objects[source].name} {kind}: "
            + ", ".join(self.objects[target].name for target in targets)
            for (source, kind), targets in grouped.items()
        ]


def load_memory(path: Path) -> Memory:
    """Прочитать объекты и связи из JSON; ошибки файла и структуры — ``MemoryDataError``."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        objects = [MemoryObject(item["id"], item["name"], item["text"]) for item in data["objects"]]
        relations = [Relation(item["from"], item["type"], item["to"]) for item in data["relations"]]
    except (OSError, UnicodeDecodeError, ValueError, KeyError, TypeError) as exc:
        raise MemoryDataError(f"не удалось прочитать {path}: {exc}") from exc
    return Memory(objects, relations)
