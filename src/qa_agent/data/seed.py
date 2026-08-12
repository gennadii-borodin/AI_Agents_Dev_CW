"""Сидирование входных данных в PostgreSQL."""

from dataclasses import dataclass
from pathlib import Path

from qa_agent.config import get_settings
from qa_agent.data.csv_loaders import load_requirements, load_test_cases
from qa_agent.data.markdown_loader import load_qa_standards
from qa_agent.db.repository import (
    reset_all,
    upsert_requirements,
    upsert_rule_chunks,
    upsert_test_cases,
)
from qa_agent.db.schema import get_engine, init_schema


@dataclass(frozen=True)
class SeedResult:
    """Итоги сидирования."""

    requirements: int
    test_cases: int
    rule_chunks: int


def seed_all(
    requirements_path: str | Path | None = None,
    test_cases_path: str | Path | None = None,
    standards_path: str | Path | None = None,
    url: str | None = None,
) -> SeedResult:
    """Загружает входные файлы, создаёт схему и наполняет базу данными.

    Args:
        requirements_path: путь к requirements.csv.
        test_cases_path: путь к online_store_test_cases.csv.
        standards_path: путь к qa_standarts.md.
        url: PostgreSQL DSN; по умолчанию из настроек.

    Raises:
        FileNotFoundError, ValueError: если входные файлы некорректны.

    Returns:
        Количество загруженных требований, тест-кейсов и чанков правил.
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
    finally:
        engine.dispose()
    return SeedResult(requirements=req_count, test_cases=tc_count, rule_chunks=chunk_count)
