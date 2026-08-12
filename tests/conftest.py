"""Общие фикстуры pytest."""

from pathlib import Path

import pytest

collect_ignore_glob = ["../src/qa_agent/models/test_cases.py"]

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture
def requirements_csv(tmp_path: Path) -> Path:
    """Создаёт минимальный корректный requirements.csv."""
    content = (
        "requirement_id,title,requirement_text,category,priority,"
        "qa_requirements_review,rejection_reason\n"
        "REQ-001,Тестовое требование,Текст требования,Функциональное,High,Passed,\n"
        "REQ-002,Второе требование,Ещё текст,Безопасность,Critical,Failed,Неполное\n"
    )
    path = tmp_path / "requirements.csv"
    path.write_text(content, encoding="utf-8")
    return path


@pytest.fixture
def test_cases_csv(tmp_path: Path) -> Path:
    """Создаёт минимальный корректный online_store_test_cases.csv."""
    content = (
        "test_case_id,REQ,title,description,preconditions,test_data,steps,"
        "expected_result,priority,test_type,design_quality,qa_review,review_comment\n"
        "TC-STORE-0001,REQ-001,Проверка входа,Описание,Авторизация,данных нет,"
        "Шаг 1. Перейти; Шаг 2. Войти,Успешно,High,Functional,Good,Passed,\n"
        "TC-STORE-0002,REQ-002,Проверка доступа,Описание,Нет,нет,Шаг 1. Открыть,Отказано,"
        "Critical,Negative,Poor,Failed,Слабый тест\n"
    )
    path = tmp_path / "test_cases.csv"
    path.write_text(content, encoding="utf-8")
    return path


@pytest.fixture
def standards_md(tmp_path: Path) -> Path:
    """Создаёт минимальный qa_standarts.md с двумя секциями."""
    content = (
        "# Стандарты\n\n"
        "### 1. Идентификация\n\n"
        "#### `id`\n\n"
        "Идентификатор уникален глобально.\n\n"
        "### 2. Название\n\n"
        "#### `title`\n\n"
        "Название кратко описывает поведение.\n"
    )
    path = tmp_path / "qa_standarts.md"
    path.write_text(content, encoding="utf-8")
    return path
