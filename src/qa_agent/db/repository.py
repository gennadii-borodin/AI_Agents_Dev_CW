"""Репозиторий: загрузка и чтение данных в PostgreSQL."""

from enum import StrEnum

from sqlalchemy import func, insert, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.engine import Engine
from sqlalchemy.exc import OperationalError, ProgrammingError

from qa_agent.db.schema import qa_rule_chunks, requirement_docs, requirements, test_cases
from qa_agent.models.requirements import Requirement
from qa_agent.models.rules import RuleChunk
from qa_agent.models.test_cases import TestCase
from qa_agent.tracing.spans import span, traced


@traced("db.reset_all", kind="TOOL")
def reset_all(engine: Engine) -> None:
    """Очищает таблицы данных в порядке, соблюдающем внешние ключи."""
    tables = (test_cases, qa_rule_chunks, requirement_docs, requirements)
    with engine.begin() as conn:
        for table in tables:
            conn.execute(table.delete())


@traced("db.upsert_requirements", kind="TOOL")
def upsert_requirements(engine: Engine, items: list[Requirement]) -> int:
    """Вставляет или обновляет требования. Возвращает число строк."""
    if not items:
        return 0
    rows = [
        {
            "requirement_id": item.requirement_id,
            "title": item.title,
            "requirement_text": item.requirement_text,
            "category": item.category,
            "priority": item.priority.value,
            "qa_requirements_review": item.qa_requirements_review,
            "rejection_reason": item.rejection_reason,
        }
        for item in items
    ]
    statement = pg_insert(requirements).values(rows)
    statement = statement.on_conflict_do_update(
        index_elements=[requirements.c.requirement_id],
        set_={
            "title": statement.excluded.title,
            "requirement_text": statement.excluded.requirement_text,
            "category": statement.excluded.category,
            "priority": statement.excluded.priority,
            "qa_requirements_review": statement.excluded.qa_requirements_review,
            "rejection_reason": statement.excluded.rejection_reason,
        },
    )
    with engine.begin() as conn:
        result = conn.execute(statement)
    return result.rowcount or len(rows)


@traced("db.upsert_test_cases", kind="TOOL")
def upsert_test_cases(engine: Engine, items: list[TestCase]) -> int:
    """Вставляет или обновляет тест-кейсы. Возвращает число строк."""
    if not items:
        return 0
    rows = [
        {
            "test_case_id": item.test_case_id,
            "req": item.req,
            "title": item.title,
            "description": item.description,
            "preconditions": item.preconditions,
            "test_data": item.test_data,
            "steps": item.steps,
            "expected_result": item.expected_result,
            "priority": item.priority,
            "test_type": item.test_type,
            "design_quality": item.design_quality,
            "qa_review": item.qa_review,
            "review_comment": item.review_comment,
        }
        for item in items
    ]
    statement = pg_insert(test_cases).values(rows)
    statement = statement.on_conflict_do_update(
        index_elements=[test_cases.c.test_case_id],
        set_={
            "req": statement.excluded.req,
            "title": statement.excluded.title,
            "description": statement.excluded.description,
            "preconditions": statement.excluded.preconditions,
            "test_data": statement.excluded.test_data,
            "steps": statement.excluded.steps,
            "expected_result": statement.excluded.expected_result,
            "priority": statement.excluded.priority,
            "test_type": statement.excluded.test_type,
            "design_quality": statement.excluded.design_quality,
            "qa_review": statement.excluded.qa_review,
            "review_comment": statement.excluded.review_comment,
        },
    )
    with engine.begin() as conn:
        result = conn.execute(statement)
    return result.rowcount or len(rows)


@traced("db.upsert_rule_chunks", kind="TOOL")
def upsert_rule_chunks(
    engine: Engine,
    chunks: list[RuleChunk],
    embeddings: list[list[float]] | None = None,
) -> int:
    """Вставляет чанки правил. Возвращает число строк.

    Args:
        engine: SQLAlchemy-движок.
        chunks: чанки стандарта.
        embeddings: опциональные векторы (длина == len(chunks)); если заданы,
            проставляются в колонку ``embedding``.
    """
    if not chunks:
        return 0
    if embeddings is not None and len(embeddings) != len(chunks):
        raise ValueError("Число эмбеддингов не совпадает с числом чанков.")
    rows = [
        {
            "section": chunk.section,
            "source_ref": chunk.source_ref,
            "content": chunk.content,
            "embedding": embeddings[i] if embeddings is not None else None,
        }
        for i, chunk in enumerate(chunks)
    ]
    statement = insert(qa_rule_chunks).values(rows)
    with engine.begin() as conn:
        result = conn.execute(statement)
    return result.rowcount or len(rows)


@traced("db.upsert_requirement_docs", kind="TOOL")
def upsert_requirement_docs(
    engine: Engine,
    docs: list[tuple[str, str]],
    embeddings: list[list[float]] | None = None,
) -> int:
    """Вставляет документы требований для RAG. Возвращает число строк.

    Args:
        engine: SQLAlchemy-движок.
        docs: пары (requirement_id, содержимое).
        embeddings: опциональные векторы (длина == len(docs)).
    """
    if not docs:
        return 0
    if embeddings is not None and len(embeddings) != len(docs):
        raise ValueError("Число эмбеддингов не совпадает с числом документов.")
    rows = [
        {
            "requirement_id": req_id,
            "content": content,
            "embedding": embeddings[i] if embeddings is not None else None,
        }
        for i, (req_id, content) in enumerate(docs)
    ]
    statement = insert(requirement_docs).values(rows)
    with engine.begin() as conn:
        result = conn.execute(statement)
    return result.rowcount or len(rows)


@traced("db.count_rows", kind="TOOL")
def count_rows(engine: Engine) -> dict[str, int]:
    """Возвращает количество строк по каждой таблице данных."""
    tables = {
        "requirements": requirements,
        "test_cases": test_cases,
        "qa_rule_chunks": qa_rule_chunks,
        "requirement_docs": requirement_docs,
    }
    with engine.connect() as conn:
        return {
            name: conn.scalar(select(func.count()).select_from(table)) or 0
            for name, table in tables.items()
        }


@traced("db.fetch_requirements", kind="TOOL")
def fetch_requirements(engine: Engine) -> list[Requirement]:
    """Загружает все требования из БД как pydantic-модели."""
    with engine.connect() as conn:
        rows = conn.execute(select(requirements)).mappings().all()
    return [Requirement.model_validate(dict(row)) for row in rows]


@traced("db.fetch_test_cases", kind="TOOL")
def fetch_test_cases(engine: Engine) -> list[TestCase]:
    """Загружает все тест-кейсы из БД как pydantic-модели."""
    with engine.connect() as conn:
        rows = conn.execute(select(test_cases)).mappings().all()
    return [TestCase.model_validate(dict(row)) for row in rows]


def fetch_rule_chunks(
    engine: Engine,
    query_vector: list[float] | None = None,
    top_k: int = 5,
) -> list[tuple[int, str, str, float]]:
    """Возвращает чанки правил (chunk_id, section, content, score).

    При передаче ``query_vector`` сортирует по косинусной близости (pgvector)
    и ограничивает ``top_k``; иначе возвращает все чанки без сортировки.
    """
    with span(
        "db.fetch_rule_chunks",
        {"db.has_query_vector": query_vector is not None, "db.top_k": top_k},
        kind="TOOL",
    ) as sp:
        if query_vector is None:
            with engine.connect() as conn:
                rows = conn.execute(
                    select(
                        qa_rule_chunks.c.chunk_id,
                        qa_rule_chunks.c.section,
                        qa_rule_chunks.c.content,
                    )
                ).all()
            result = [(row[0], row[1], row[2], 0.0) for row in rows]
            sp.set_attribute("db.rows", len(result))
            return result
        distance = qa_rule_chunks.c.embedding.cosine_distance(query_vector)
        stmt = (
            select(
                qa_rule_chunks.c.chunk_id,
                qa_rule_chunks.c.section,
                qa_rule_chunks.c.content,
                (1 - distance).label("score"),
            )
            .where(qa_rule_chunks.c.embedding.isnot(None))
            .order_by(distance)
            .limit(top_k)
        )
        with engine.connect() as conn:
            rows = conn.execute(stmt).all()
        result = [(row[0], row[1], row[2], float(row[3])) for row in rows]
        sp.set_attribute("db.rows", len(result))
        return result


def fetch_requirement_docs(
    engine: Engine,
    query_vector: list[float] | None = None,
    top_k: int = 5,
) -> list[tuple[int, str, str, float]]:
    """Возвращает документы требований (doc_id, requirement_id, content, score).

    При передаче ``query_vector`` сортирует по косинусной близости (pgvector)
    и ограничивает ``top_k``; иначе возвращает все документы без сортировки.
    """
    with span(
        "db.fetch_requirement_docs",
        {"db.has_query_vector": query_vector is not None, "db.top_k": top_k},
        kind="TOOL",
    ) as sp:
        if query_vector is None:
            with engine.connect() as conn:
                rows = conn.execute(
                    select(
                        requirement_docs.c.doc_id,
                        requirement_docs.c.requirement_id,
                        requirement_docs.c.content,
                    )
                ).all()
            result = [(row[0], row[1], row[2], 0.0) for row in rows]
            sp.set_attribute("db.rows", len(result))
            return result
        distance = requirement_docs.c.embedding.cosine_distance(query_vector)
        stmt = (
            select(
                requirement_docs.c.doc_id,
                requirement_docs.c.requirement_id,
                requirement_docs.c.content,
                (1 - distance).label("score"),
            )
            .where(requirement_docs.c.embedding.isnot(None))
            .order_by(distance)
            .limit(top_k)
        )
        with engine.connect() as conn:
            rows = conn.execute(stmt).all()
        result = [(row[0], row[1], row[2], float(row[3])) for row in rows]
        sp.set_attribute("db.rows", len(result))
        return result


class DataState(StrEnum):
    """Состояние готовности БД к прогону QA-review."""

    READY = "ready"
    EMPTY = "empty"
    SCHEMA_MISSING = "schema_missing"
    UNAVAILABLE = "unavailable"


def is_undefined_table(exc: BaseException) -> bool:
    """True, если ошибка — отсутствие таблицы (UndefinedTable/ProgrammingError)."""
    if isinstance(exc, ProgrammingError):
        msg = str(exc).lower()
        return "does not exist" in msg or "undefined table" in msg
    try:
        from psycopg.errors import UndefinedTable
    except Exception:  # noqa: BLE001 — psycopg может отсутствовать в тестах
        return False
    return isinstance(exc, UndefinedTable)


def classify_db_error(exc: BaseException) -> tuple[str, str]:
    """Возвращает (категория, читаемое сообщение) для ошибки БД без сырого SQL.

    Используется и в ветке валидации входа, и в инструментах, чтобы пользователь
    и агент получали понятную инструкцию, а не трейс psycopg.
    """
    if is_undefined_table(exc):
        return (
            "SCHEMA_MISSING",
            "База не инициализирована: выполните `qa_agent init-db` "
            "(при необходимости — `qa_agent seed`).",
        )
    if isinstance(exc, OperationalError):
        return (
            "DB_UNAVAILABLE",
            "БД недоступна: проверьте DATABASE_URL и что PostgreSQL запущен.",
        )
    return ("DB_ERROR", "Ошибка чтения данных из БД. Проверьте подключение и схему.")


def check_data_availability(engine: Engine) -> DataState:
    """Проверяет готовность БД без запуска агента.

    Возвращает READY (таблицы есть и есть требования), EMPTY (таблицы есть,
    требований нет), SCHEMA_MISSING (таблиц нет) или UNAVAILABLE (нет подключения).
    """
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1 FROM requirements LIMIT 1"))
    except Exception as exc:  # noqa: BLE001 — любая ошибка подключения/схемы
        if is_undefined_table(exc):
            return DataState.SCHEMA_MISSING
        if isinstance(exc, OperationalError):
            return DataState.UNAVAILABLE
        return DataState.UNAVAILABLE
    try:
        counts = count_rows(engine)
    except Exception:  # noqa: BLE001 — счётчик не критичен для классификации
        return DataState.EMPTY
    if counts.get("requirements", 0) == 0:
        return DataState.EMPTY
    return DataState.READY
