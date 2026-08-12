"""Тесты загрузчиков CSV."""

from pathlib import Path

import pytest

from qa_agent.data.csv_loaders import load_requirements, load_test_cases
from qa_agent.models.requirements import Priority


def test_load_requirements_ok(requirements_csv: Path) -> None:
    """Загружает два корректных требования."""
    result = load_requirements(requirements_csv)
    assert len(result) == 2
    assert result[0].requirement_id == "REQ-001"
    assert result[0].priority is Priority.HIGH
    assert result[0].is_reviewed_ok is True
    assert result[1].requirement_id == "REQ-002"
    assert result[1].is_reviewed_ok is False


def test_load_requirements_missing_file(tmp_path: Path) -> None:
    """Выбрасывает FileNotFoundError для отсутствующего файла."""
    with pytest.raises(FileNotFoundError):
        load_requirements(tmp_path / "missing.csv")


def test_load_requirements_invalid_priority(tmp_path: Path) -> None:
    """Поднимает ValueError при невалидном приоритете."""
    bad = tmp_path / "bad.csv"
    bad.write_text(
        "requirement_id,title,requirement_text,category,priority,"
        "qa_requirements_review,rejection_reason\n"
        "REQ-001,Заголовок,Текст,Функциональное,WrongPriority,Passed,\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Некорректные требования"):
        load_requirements(bad)


def test_load_requirements_bad_id_format(tmp_path: Path) -> None:
    """Отклоняет требование с некорректным форматом id."""
    bad = tmp_path / "bad.csv"
    bad.write_text(
        "requirement_id,title,requirement_text,category,priority,"
        "qa_requirements_review,rejection_reason\n"
        "WRONG-001,Заголовок,Текст,Функциональное,High,Passed,\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Некорректные требования"):
        load_requirements(bad)


def test_load_test_cases_renames_req(test_cases_csv: Path) -> None:
    """Столбец REQ маппится в req."""
    result = load_test_cases(test_cases_csv)
    assert len(result) == 2
    assert result[0].req == "REQ-001"
    assert result[0].is_review_ok is True
    assert result[1].test_case_id == "TC-STORE-0002"
    assert result[1].is_review_ok is False


def test_load_test_cases_empty_file(tmp_path: Path) -> None:
    """Пустой CSV выбрасывает ValueError."""
    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="CSV пуст"):
        load_test_cases(empty)


def test_load_test_cases_missing_header(tmp_path: Path) -> None:
    """CSV без обязательного заголовка выбрасывает ValueError."""
    bad = tmp_path / "bad.csv"
    bad.write_text("title,description\nЧто-то,Описание\n", encoding="utf-8")
    with pytest.raises(ValueError, match="не содержит столбец 'test_case_id'"):
        load_test_cases(bad)
