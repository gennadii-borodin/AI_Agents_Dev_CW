"""Тесты классификации ошибок БД и проверки готовности (graceful degradation)."""

import pytest
from sqlalchemy.exc import OperationalError, ProgrammingError

from qa_agent.db.repository import (
    DataState,
    check_data_availability,
    classify_db_error,
    is_undefined_table,
)


def _engine_raising(exc: Exception) -> object:
    """Фейковый engine, чьё соединение поднимает заданную ошибку."""

    class _Conn:
        def execute(self, *args: object, **kwargs: object) -> None:  # pragma: no cover
            raise exc

        def __enter__(self) -> _Conn:
            return self

        def __exit__(self, *args: object) -> bool:
            return False

    class _Engine:
        def connect(self) -> _Conn:
            return _Conn()

    return _Engine()


def _engine_ok(counts: dict[str, int]) -> object:
    """Фейковый engine, чьё соединение успешно, а count_rows возвращает counts."""

    class _Conn:
        def execute(self, *args: object, **kwargs: object) -> None:
            return None

        def __enter__(self) -> _Conn:
            return self

        def __exit__(self, *args: object) -> bool:
            return False

    class _Engine:
        def connect(self) -> _Conn:
            return _Conn()

    return _Engine()


def test_is_undefined_table_programming_error() -> None:
    exc = ProgrammingError('relation "requirements" does not exist', None, None)
    assert is_undefined_table(exc) is True
    assert is_undefined_table(ValueError("x")) is False


def test_classify_db_error_schema_missing() -> None:
    exc = ProgrammingError('relation "requirements" does not exist', None, None)
    category, message = classify_db_error(exc)
    assert category == "SCHEMA_MISSING"
    assert "init-db" in message
    assert "SELECT" not in message


def test_classify_db_error_unavailable() -> None:
    exc = OperationalError("connection refused", None, None)
    category, message = classify_db_error(exc)
    assert category == "DB_UNAVAILABLE"
    assert "недоступна" in message.lower()


def test_check_data_availability_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "qa_agent.db.repository.count_rows",
        lambda engine: {
            "requirements": 5,
            "test_cases": 3,
            "qa_rule_chunks": 2,
            "requirement_docs": 2,
        },
    )
    assert check_data_availability(_engine_ok({})) is DataState.READY


def test_check_data_availability_schema_missing() -> None:
    exc = ProgrammingError('relation "requirements" does not exist', None, None)
    assert check_data_availability(_engine_raising(exc)) is DataState.SCHEMA_MISSING


def test_check_data_availability_unavailable() -> None:
    exc = OperationalError("connection refused", None, None)
    assert check_data_availability(_engine_raising(exc)) is DataState.UNAVAILABLE


def test_check_data_availability_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "qa_agent.db.repository.count_rows",
        lambda engine: {
            "requirements": 0,
            "test_cases": 0,
            "qa_rule_chunks": 0,
            "requirement_docs": 0,
        },
    )
    assert check_data_availability(_engine_ok({})) is DataState.EMPTY
