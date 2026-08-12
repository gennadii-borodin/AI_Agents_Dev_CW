"""Схема PostgreSQL: таблицы и векторные индексы (pgvector)."""

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Column,
    ForeignKey,
    Identity,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    text,
)
from sqlalchemy.engine import Engine

from qa_agent.config import get_settings

EMBEDDING_DIMS = 1536  # openai/text-embedding-3-small

metadata = MetaData()

requirements = Table(
    "requirements",
    metadata,
    Column("requirement_id", String(20), primary_key=True),
    Column("title", Text, nullable=False),
    Column("requirement_text", Text, nullable=False),
    Column("category", String(64), nullable=False),
    Column("priority", String(20), nullable=False),
    Column("qa_requirements_review", String(20), nullable=False, server_default="Passed"),
    Column("rejection_reason", Text, nullable=False, server_default=""),
)

test_cases = Table(
    "test_cases",
    metadata,
    Column("test_case_id", String(40), primary_key=True),
    Column(
        "req",
        String(20),
        ForeignKey("requirements.requirement_id", ondelete="CASCADE"),
        nullable=False,
    ),
    Column("title", Text, nullable=False),
    Column("description", Text, nullable=False, server_default=""),
    Column("preconditions", Text, nullable=False, server_default=""),
    Column("test_data", Text, nullable=False, server_default=""),
    Column("steps", Text, nullable=False, server_default=""),
    Column("expected_result", Text, nullable=False, server_default=""),
    Column("priority", String(20), nullable=False, server_default="Medium"),
    Column("test_type", String(40), nullable=False, server_default=""),
    Column("design_quality", String(20), nullable=False, server_default="Good"),
    Column("qa_review", String(20), nullable=False, server_default="Passed"),
    Column("review_comment", Text, nullable=False, server_default=""),
    Index("ix_test_cases_req", "req"),
)

qa_rule_chunks = Table(
    "qa_rule_chunks",
    metadata,
    Column("chunk_id", Integer, Identity(), primary_key=True),
    Column("section", Text, nullable=False),
    Column("source_ref", Text, nullable=False),
    Column("content", Text, nullable=False),
    Column("embedding", Vector(EMBEDDING_DIMS), nullable=True),
    Index("ix_rule_chunks_section", "section"),
)

requirement_docs = Table(
    "requirement_docs",
    metadata,
    Column("doc_id", Integer, Identity(), primary_key=True),
    Column("requirement_id", String(20), nullable=False),
    Column("content", Text, nullable=False),
    Column("embedding", Vector(EMBEDDING_DIMS), nullable=True),
)

_VECTOR_INDEXES = (
    "CREATE INDEX IF NOT EXISTS ix_rule_chunks_embedding "
    "ON qa_rule_chunks USING hnsw (embedding vector_cosine_ops)",
    "CREATE INDEX IF NOT EXISTS ix_requirement_docs_embedding "
    "ON requirement_docs USING hnsw (embedding vector_cosine_ops)",
)


def get_engine(url: str | None = None) -> Engine:
    """Возвращает SQLAlchemy-движок PostgreSQL (psycopg3)."""
    dsn = url or get_settings().database_url
    return create_engine(dsn)


def init_schema(url: str | None = None) -> None:
    """Создаёт таблицы, расширение vector и векторные индексы, если их нет.

    Args:
        url: PostgreSQL DSN. По умолчанию берётся из настроек.

    Raises:
        sqlalchemy.exc.SQLAlchemyError: при ошибке подключения/выполнения.
    """
    engine = get_engine(url)
    try:
        with engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        metadata.create_all(engine)
        with engine.begin() as conn:
            for statement in _VECTOR_INDEXES:
                conn.execute(text(statement))
    finally:
        engine.dispose()
