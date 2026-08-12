"""Правила QA-команды (QARule) для проверки соответствия стандартам."""

from enum import StrEnum

from pydantic import BaseModel, Field


class RuleScope(StrEnum):
    """Область применения правила."""

    ID = "id"
    TITLE = "title"
    DESCRIPTION = "description"
    PRECONDITIONS = "preconditions"
    TEST_DATA = "test_data"
    STEPS = "steps"
    EXPECTED_RESULT = "expected_result"
    PRIORITY = "priority"
    TEST_TYPE = "test_type"
    TRACEABILITY = "traceability"


class RuleSeverity(StrEnum):
    """Серьёзность нарушения правила."""

    BLOCKING = "blocking"
    AUTO_FIX = "auto-fix"
    MANUAL = "manual"


class QARule(BaseModel):
    """Правило, синтезированное LLM из qa_standarts.md."""

    rule_id: str = Field(pattern=r"^QA-\d{3}$")
    scope: RuleScope
    severity: RuleSeverity
    title: str
    description: str
    check_spec: str = ""
    source_ref: str = ""

    def violation(self, test_case_id: str, detail: str) -> QARuleViolation:
        """Создаёт нарушение, ссылаясь на это правило."""
        return QARuleViolation(rule=self, test_case_id=test_case_id, detail=detail)


class QARuleViolation(BaseModel):
    """Нарушение конкретного правила на конкретном тест-кейсе."""

    rule: QARule
    test_case_id: str
    detail: str


class RuleChunk(BaseModel):
    """Чанк qa_standarts.md для векторной памяти (RAG)."""

    section: str
    source_ref: str
    content: str
