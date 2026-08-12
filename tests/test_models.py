"""Тесты pydantic-моделей домена."""

import pytest
from pydantic import ValidationError

from qa_agent.models.requirements import Priority, Requirement
from qa_agent.models.rules import QARule, QARuleViolation, RuleChunk, RuleScope, RuleSeverity
from qa_agent.models.test_cases import TestCase, TestType


def test_requirement_roundtrip() -> None:
    """Requirement валидирует поля и парсит приоритет."""
    req = Requirement(
        requirement_id="REQ-001",
        title="Заголовок",
        requirement_text="Текст",
        category="Функциональное",
        priority=Priority.CRITICAL,
    )
    assert req.is_reviewed_ok is True
    assert req.priority is Priority.CRITICAL


def test_requirement_invalid_id() -> None:
    """Некорректный формат requirement_id не проходит валидацию."""
    with pytest.raises(ValidationError):
        Requirement(
            requirement_id="BAD",
            title="Заголовок",
            requirement_text="Текст",
            category="Функциональное",
            priority=Priority.HIGH,
        )


def test_test_case_steps_list() -> None:
    """steps_list корректно разбивает шаги."""
    tc = TestCase(
        test_case_id="TC-STORE-0001",
        req="REQ-001",
        title="Тест",
        steps="Шаг 1. Открыть форму; Шаг 2. Нажать кнопку",
    )
    assert len(tc.steps_list) == 2
    assert tc.steps_list[0].startswith("Шаг 1")


def test_test_case_steps_list_empty() -> None:
    """Пустые шаги дают пустой список."""
    tc = TestCase(test_case_id="TC-STORE-0001", req="REQ-001", title="Тест")
    assert tc.steps_list == []


def test_test_type_enum_values() -> None:
    """Справочник TestType содержит ожидаемые значения."""
    assert TestType.FUNCTIONAL.value == "Functional"
    assert TestType.NEGATIVE.value == "Negative"
    assert TestType.BOUNDARY.value == "Boundary"


def test_qarule_violation() -> None:
    """QARule.violation() создаёт нарушение со ссылкой на правило."""
    rule = QARule(
        rule_id="QA-001",
        scope=RuleScope.TITLE,
        severity=RuleSeverity.BLOCKING,
        title="Заголовок правила",
        description="Описание",
    )
    violation = rule.violation("TC-STORE-0001", "Детали нарушения")
    assert isinstance(violation, QARuleViolation)
    assert violation.rule is rule
    assert violation.detail == "Детали нарушения"


def test_rule_chunk_creation() -> None:
    """RuleChunk создаётся с обязательными полями."""
    chunk = RuleChunk(section="1. Идентификация", source_ref="qa_standarts.md", content="Текст")
    assert chunk.section == "1. Идентификация"
    assert chunk.content == "Текст"
