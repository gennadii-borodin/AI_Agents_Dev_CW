"""Модель итогового release quality report (структурированный вывод агента)."""

from enum import StrEnum

from pydantic import BaseModel, Field


class ReleaseDecision(StrEnum):
    """Рекомендация QA-лида."""

    GO = "Go"
    GO_WITH_RISKS = "Go with risks"
    NO_GO = "No-Go"
    ERROR = "Error"


class CoverageSummary(BaseModel):
    """Сводка покрытия требований."""

    total_requirements: int = 0
    covered_requirements: int = 0
    weighted_coverage_pct: float = 0.0
    critical_coverage_pct: float = 0.0
    uncovered_or_risky: list[str] = Field(default_factory=list)


class TestDesignSummary(BaseModel):
    """Сводка качества тест-дизайна."""

    score: float = 0.0
    missing_negative: int = 0
    missing_boundary: int = 0
    weak_cases: list[str] = Field(default_factory=list)


class StandardsSummary(BaseModel):
    """Сводка соответствия стандартам QA."""

    compliance_pct: float = 0.0
    blocking_violations: int = 0
    violations: list[str] = Field(default_factory=list)


class ReleaseReport(BaseModel):
    """Итоговый release quality report (response_format агента)."""

    feature: str = ""
    decision: ReleaseDecision = ReleaseDecision.ERROR
    coverage: CoverageSummary = Field(default_factory=CoverageSummary)
    test_design: TestDesignSummary = Field(default_factory=TestDesignSummary)
    standards: StandardsSummary = Field(default_factory=StandardsSummary)
    risks: list[str] = Field(default_factory=list)
    blockers: list[str] = Field(default_factory=list)
    rationale: str = ""
    needs_human_approval: bool = False
