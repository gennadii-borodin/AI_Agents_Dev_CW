"""Тесты инструмента retrieve_qa_rules (RAG)."""

from collections.abc import Sequence

from qa_agent.models.results import RuleRetrievalResult
from qa_agent.tools.retrieve_qa_rules import embed_query, retrieve_qa_rules


class _FakeEmbeddings:
    """Минимальный клиент эмбеддингов для тестов."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2, 0.3] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [0.1, 0.2, 0.3]


class _FakeConn:
    def __init__(self, rows: Sequence[tuple[object, ...]]) -> None:
        self._rows = rows

    def execute(self, *_: object, **__: object) -> _FakeConn:
        return self

    def all(self) -> Sequence[tuple[object, ...]]:
        return self._rows

    def __enter__(self) -> _FakeConn:
        return self

    def __exit__(self, *_: object) -> None:
        return None


class _FakeEngine:
    def __init__(self, rows: Sequence[tuple[object, ...]]) -> None:
        self._rows = rows

    def connect(self) -> _FakeConn:
        return _FakeConn(self._rows)


def test_embed_query() -> None:
    """embed_query возвращает вектор запроса."""
    assert embed_query("как оформлять title", _FakeEmbeddings()) == [0.1, 0.2, 0.3]


def test_retrieve_qa_rules_maps_rows() -> None:
    """retrieve_qa_rules отдаёт RuleMatch из строк БД."""
    rows = [
        (1, "1. Идентификация", "Идентификатор уникален", 0.91),
        (3, "3. Шаги", "Шаг содержит expected_result", 0.74),
    ]
    engine = _FakeEngine(rows)
    result = retrieve_qa_rules(
        "структура шагов",
        top_k=5,
        engine=engine,  # type: ignore[arg-type]
        embeddings_client=_FakeEmbeddings(),
    )
    assert isinstance(result, RuleRetrievalResult)
    assert result.query == "структура шагов"
    assert len(result.matches) == 2
    assert result.matches[0].chunk_id == 1
    assert result.matches[0].score == 0.91


def test_retrieve_qa_rules_empty() -> None:
    """Пустой результат не является ошибкой."""
    engine = _FakeEngine([])
    result = retrieve_qa_rules(
        "любой запрос",
        engine=engine,  # type: ignore[arg-type]
        embeddings_client=_FakeEmbeddings(),
    )
    assert result.matches == []
