"""Загрузка CSV-файлов в pydantic-модели."""

import csv
from pathlib import Path

from qa_agent.models.requirements import Requirement
from qa_agent.models.test_cases import TestCase


def load_requirements(path: str | Path) -> list[Requirement]:
    """Читает requirements.csv и возвращает список требований.

    Args:
        path: путь к CSV со столбцами requirement_id, title,
            requirement_text, category, priority, qa_requirements_review,
            rejection_reason.

    Raises:
        ValueError: если файл пуст или заголовки не совпадают с ожидаемыми.

    Returns:
        Список валидных требований.
    """
    rows = _read_csv(path)
    _require_headers(rows, "requirement_id")
    requirements: list[Requirement] = []
    errors: list[str] = []
    for idx, row in enumerate(rows, start=2):
        try:
            requirements.append(Requirement.model_validate(row))
        except Exception as exc:  # noqa: BLE001 — собираем все ошибки за раз
            errors.append(f"Строка {idx}: {exc}")
    if errors:
        raise ValueError("Некорректные требования:\n" + "\n".join(errors))
    return requirements


def load_test_cases(path: str | Path) -> list[TestCase]:
    """Читает online_store_test_cases.csv и возвращает список тест-кейсов.

    Args:
        path: путь к CSV со столбцами test_case_id, REQ, title, description,
            preconditions, test_data, steps, expected_result, priority,
            test_type, design_quality, qa_review, review_comment.

    Raises:
        ValueError: если файл пуст или заголовки не совпадают с ожидаемыми.

    Returns:
        Список валидных тест-кейсов.
    """
    rows = _read_csv(path)
    _require_headers(rows, "test_case_id")
    cases: list[TestCase] = []
    errors: list[str] = []
    for idx, row in enumerate(rows, start=2):
        try:
            row["req"] = row.pop("REQ")
            cases.append(TestCase.model_validate(row))
        except Exception as exc:  # noqa: BLE001 — собираем все ошибки за раз
            errors.append(f"Строка {idx}: {exc}")
    if errors:
        raise ValueError("Некорректные тест-кейсы:\n" + "\n".join(errors))
    return cases


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    """Читает CSV в списOK словарей (UTF-8, без BOM)."""
    csv_path = Path(path)
    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def _require_headers(rows: list[dict[str, str]], required: str) -> None:
    """Проверяет наличие обязательного заголовка."""
    if not rows:
        raise ValueError(f"CSV пуст — не хватает заголовка '{required}'.")
    if required not in rows[0]:
        raise ValueError(
            f"CSV не содержит столбец '{required}'. Фактические заголовки: "
            f"{', '.join(rows[0])}"
        )
