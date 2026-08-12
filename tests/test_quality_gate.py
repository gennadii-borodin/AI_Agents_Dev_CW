"""Тесты инструмента evaluate_quality_gate."""

from qa_agent.models.test_cases import TestCase
from qa_agent.tools.evaluate_quality_gate import (
    evaluate_quality_gate,
    evaluate_test_case,
)


def test_valid_case_passes() -> None:
    """Корректный тест-кейс проходит quality-gate."""
    tc = TestCase(
        test_case_id="TC-STORE-0001",
        req="REQ-001",
        title="Проверка входа",
        steps="Открыть форму. Войти",
        expected_result="Успешный вход",
    )
    check = evaluate_test_case(tc)
    assert check.id_valid
    assert check.title_within_limit
    assert check.required_fields_present
    assert check.steps_have_expected_result
    assert check.issues == []


def test_missing_steps_fails() -> None:
    """Отсутствие шагов/ожидаемого результата даёт проблему."""
    tc = TestCase(test_case_id="TC-STORE-0002", req="REQ-001", title="Проверка")
    check = evaluate_test_case(tc)
    assert not check.required_fields_present
    assert check.issues


def test_forbidden_phrase_fails() -> None:
    """Запрещённая формулировка фиксируется в issues."""
    tc = TestCase(
        test_case_id="TC-STORE-0003",
        req="REQ-001",
        title="Проверка",
        steps="Шаг",
        expected_result="должно работать корректно",
    )
    check = evaluate_test_case(tc)
    assert any("запрещённые формулировки" in issue for issue in check.issues)


def test_evaluate_batch() -> None:
    """Сводка по набору считает прошедшие/не прошедшие."""
    good = TestCase(
        test_case_id="TC-STORE-0001",
        req="REQ-001",
        title="Проверка входа",
        steps="Войти",
        expected_result="Успех",
    )
    bad = TestCase(test_case_id="TC-STORE-0002", req="REQ-001", title="Плохой")
    result = evaluate_quality_gate([good, bad])
    assert result.evaluated == 2
    assert result.passed == 1
    assert result.failed == 1
