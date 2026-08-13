"""Модель итогового release quality report (структурированный вывод агента)."""

import re
from dataclasses import dataclass, field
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


@dataclass
class SubagentReport:
    """Детальный отчёт отдельного субагента по итогам его работы."""

    name: str
    title: str
    content: str


@dataclass
class ReviewResult:
    """Результат прогона QA-review: итоговый отчёт + отчёты субагентов."""

    report: ReleaseReport
    subagent_reports: list[SubagentReport] = field(default_factory=list)


SUBAGENT_TITLES: dict[str, str] = {
    "coverage_analyst": "Анализ покрытия требований",
    "test_design_analyst": "Анализ качества тест-дизайна",
    "standards_analyst": "Проверка соответствия стандартам QA",
}

SUBAGENT_FILENAMES: dict[str, str] = {
    "coverage_analyst": "coverage-analysis.md",
    "test_design_analyst": "test-design-analysis.md",
    "standards_analyst": "standards-compliance.md",
}


def subagent_title(name: str) -> str:
    """Человекочитаемый заголовок отчёта субагента."""
    return SUBAGENT_TITLES.get(name, name)


def subagent_report_filename(name: str) -> str:
    """Имя файла отчёта субагента (человекочитаемое, безопасное для ФС)."""
    if name in SUBAGENT_FILENAMES:
        return SUBAGENT_FILENAMES[name]
    slug = re.sub(r"[\W_]+", "-", name.strip().lower()).strip("-")
    return f"{slug or 'subagent'}.md"
