"""Тесты инструмента retrieve_requirements (RAG по requirement_docs)."""

from collections.abc import Sequence

from qa_agent.models.results import RequirementRetrievalResult
from qa_agent.tools.retrieve_requirements import embed_query, retrieve_requirements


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
    assert embed_query("возврат платежа", _FakeEmbeddings()) == [0.1, 0.2, 0.3]


def test_retrieve_requirements_maps_rows() -> None:
    """retrieve_requirements отдаёт RequirementMatch из строк БД."""
    rows = [
        (1, "REQ-001", "Пользователь может вернуть платёж", 0.93),
        (3, "REQ-007", "Отмена заказа в течение 24 часов", 0.71),
    ]
    engine = _FakeEngine(rows)
    result = retrieve_requirements(
        "возврат и отмена",
        top_k=5,
        engine=engine,  # type: ignore[arg-type]
        embeddings_client=_FakeEmbeddings(),
    )
    assert isinstance(result, RequirementRetrievalResult)
    assert result.query == "возврат и отмена"
    assert len(result.matches) == 2
    assert result.matches[0].doc_id == 1
    assert result.matches[0].requirement_id == "REQ-001"
    assert result.matches[0].score == 0.93


def test_retrieve_requirements_empty() -> None:
    """Пустой результат не является ошибкой."""
    engine = _FakeEngine([])
    result = retrieve_requirements(
        "любой запрос",
        engine=engine,  # type: ignore[arg-type]
        embeddings_client=_FakeEmbeddings(),
    )
    assert result.matches == []
