"""Сидирование входных данных в PostgreSQL."""

from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import Engine

from qa_agent.config import get_settings
from qa_agent.data.csv_loaders import load_requirements, load_test_cases
from qa_agent.data.markdown_loader import load_qa_standards
from qa_agent.db.repository import (
    reset_all,
    upsert_requirement_docs,
    upsert_requirements,
    upsert_rule_chunks,
    upsert_test_cases,
)
from qa_agent.db.schema import get_engine, init_schema
from qa_agent.llm.embeddings import (
    embed_documents,
    requirement_documents,
    rule_chunk_documents,
)
from qa_agent.llm.router import get_embeddings
from qa_agent.models.requirements import Requirement
from qa_agent.models.rules import RuleChunk
from qa_agent.tracing.spans import traced


@dataclass(frozen=True)
class SeedResult:
    """Итоги сидирования."""

    requirements: int
    test_cases: int
    rule_chunks: int
    rule_embeddings: int
    requirement_embeddings: int


@traced("seed.seed_all")
def seed_all(
    requirements_path: str | Path | None = None,
    test_cases_path: str | Path | None = None,
    standards_path: str | Path | None = None,
    url: str | None = None,
) -> SeedResult:
    """Загружает входные файлы, создаёт схему и наполняет базу данными.

    Эмбеддинги чанков правил и требований вычисляются только при наличии
    ``ROUTERAI_API_KEY`` (для офлайн-сидинга структуры ключ не обязателен).

    Args:
        requirements_path: путь к requirements.csv.
        test_cases_path: путь к online_store_test_cases.csv.
        standards_path: путь к qa_standarts.md.
        url: PostgreSQL DSN; по умолчанию из настроек.

    Raises:
        FileNotFoundError, ValueError: если входные файлы некорректны.

    Returns:
        SeedResult с числом строк и числом вычисленных эмбеддингов.
    """
    settings = get_settings()
    requirements = load_requirements(requirements_path or settings.data_dir / "requirements.csv")
    cases_path = test_cases_path or settings.data_dir / "online_store_test_cases.csv"
    test_cases = load_test_cases(cases_path)
    chunks = load_qa_standards(standards_path or settings.data_dir / "qa_standarts.md")

    init_schema(url=url)
    engine = get_engine(url)
    try:
        reset_all(engine)
        req_count = upsert_requirements(engine, requirements)
        tc_count = upsert_test_cases(engine, test_cases)
        chunk_count = upsert_rule_chunks(engine, chunks)
        rule_emb, req_emb = _embed_and_store(
            engine, chunks, requirements, has_key=bool(settings.routerai_api_key)
        )
    finally:
        engine.dispose()
    return SeedResult(
        requirements=req_count,
        test_cases=tc_count,
        rule_chunks=chunk_count,
        rule_embeddings=rule_emb,
        requirement_embeddings=req_emb,
    )


@traced("seed.embed_and_store")
def _embed_and_store(
    engine: Engine,
    chunks: list[RuleChunk],
    requirements: list[Requirement],
    has_key: bool,
) -> tuple[int, int]:
    """Вычисляет и сохраняет эмбеддинги при наличии ключа RouterAI.

    Возвращает (число векторов чанков, число векторов требований).
    """
    if not has_key:
        return 0, 0
    client = get_embeddings()
    rule_vectors = embed_documents(client, rule_chunk_documents(chunks))
    upsert_rule_chunks(engine, chunks, embeddings=rule_vectors)
    req_docs = requirement_documents(requirements)
    req_vectors = embed_documents(client, req_docs)
    docs = [
        (req.requirement_id, text)
        for req, text in zip(requirements, req_docs, strict=True)
    ]
    upsert_requirement_docs(engine, docs, embeddings=req_vectors)
    return len(rule_vectors), len(req_vectors)
