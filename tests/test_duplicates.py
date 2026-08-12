"""Тесты инструмента find_duplicate_cases."""

from qa_agent.models.test_cases import TestCase
from qa_agent.tools.find_duplicate_cases import (
    find_duplicate_candidates,
    normalize_title,
)

_TC = TestCase


def test_normalize_title() -> None:
    """Нормализация убирает пунктуацию и приводит к нижнему регистру."""
    assert normalize_title("Проверка  входа! (API)") == "проверка входа api"


def test_exact_title_duplicates() -> None:
    """Одинаковые названия дают кандидата similarity 1.0."""
    tcs = [
        _TC(test_case_id="TC-0001", req="REQ-001", title="Проверка входа"),
        _TC(test_case_id="TC-0002", req="REQ-001", title="Проверка входа"),
    ]
    candidates = find_duplicate_candidates(tcs)
    assert len(candidates) == 1
    assert candidates[0].similarity == 1.0
    assert candidates[0].reason == "Совпадение названий"


def test_no_duplicates_for_different() -> None:
    """Разные тест-кейсы не дают кандидатов выше порога."""
    tcs = [
        _TC(test_case_id="TC-0001", req="REQ-001", title="Проверка входа", steps="Открыть форму"),
        _TC(test_case_id="TC-0002", req="REQ-002", title="Удаление товара", steps="Нажать удалить"),
    ]
    assert find_duplicate_candidates(tcs) == []


def test_similar_steps_candidate() -> None:
    """Сильное пересечение шагов даёт кандидата."""
    tcs = [
        _TC(
            test_case_id="TC-0001",
            req="REQ-001",
            title="Вход пользователя",
            steps="Открыть форму входа. Ввести логин. Нажать войти",
        ),
        _TC(
            test_case_id="TC-0002",
            req="REQ-001",
            title="Авторизация юзера",
            steps="Открыть форму входа. Ввести логин. Нажать войти",
        ),
    ]
    candidates = find_duplicate_candidates(tcs)
    assert candidates
    assert candidates[0].similarity >= 0.5
