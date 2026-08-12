"""Валидация вывода агента и запрещённые фразы (M6).

LLM-вывод (ReleaseReport) проверяется на согласованность и на отсутствие
недопустимых формулировок (хеджирование, отказ от ответственности, упоминание
природы AI). Обнаружение запрещённых фраз — детерминированное; суждение о том,
насколько они критичны, остаётся за QA-лидом (выставляются как warning). Решение
Go with risks / No-Go без needs_human_approval — это error (нарушение gate).
"""

from dataclasses import dataclass

from qa_agent.models.report import ReleaseDecision, ReleaseReport

# Недопустимые формулировки (регистронезависимо, подстрока).
FORBIDDEN_PHRASES: tuple[str, ...] = (
    "as an ai",
    "i am an ai",
    "i'm an ai",
    "i cannot",
    "i can't",
    "i think",
    "i'm not sure",
    "maybe",
    "perhaps",
    "i don't know",
    "please note",
    "я не могу",
    "я думаю",
    "возможно",
    "пожалуйста",
    "как искусственный интеллект",
    "не уверен",
)


@dataclass
class ValidationIssue:
    """Одна проблема валидации отчёта."""

    field: str
    severity: str  # "error" | "warning"
    message: str


def find_forbidden_phrases(text: str) -> list[str]:
    """Возвращает найденные запрещённые фразы в тексте (регистронезависимо)."""
    if not text:
        return []
    lowered = text.lower()
    return [phrase for phrase in FORBIDDEN_PHRASES if phrase in lowered]


def _text_fields(report: ReleaseReport) -> list[tuple[str, str]]:
    """Текстовые поля отчёта для проверки на запрещённые фразы."""
    fields: list[tuple[str, str]] = [("rationale", report.rationale)]
    fields.extend((f"risks[{i}]", risk) for i, risk in enumerate(report.risks))
    fields.extend((f"blockers[{i}]", blk) for i, blk in enumerate(report.blockers))
    return fields


def validate_release_report(report: ReleaseReport) -> list[ValidationIssue]:
    """Валидирует ReleaseReport: согласованность решения и запрещённые фразы."""
    issues: list[ValidationIssue] = []

    if (
        report.decision in (ReleaseDecision.NO_GO, ReleaseDecision.GO_WITH_RISKS)
        and not report.needs_human_approval
    ):
        issues.append(
            ValidationIssue(
                field="needs_human_approval",
                severity="error",
                message=(
                    "Решение "
                    f"{report.decision.value} требует подтверждения человека "
                    "(needs_human_approval=True)."
                ),
            )
        )

    if report.decision is ReleaseDecision.GO and report.needs_human_approval:
        issues.append(
            ValidationIssue(
                field="needs_human_approval",
                severity="warning",
                message="Для решения Go подтверждение человека обычно не требуется.",
            )
        )

    for field_name, value in _text_fields(report):
        found = find_forbidden_phrases(value)
        if found:
            issues.append(
                ValidationIssue(
                    field=field_name,
                    severity="warning",
                    message=f"Запрещённые фразы: {', '.join(found)}.",
                )
            )

    if report.decision is ReleaseDecision.ERROR and not report.rationale.strip():
        issues.append(
            ValidationIssue(
                field="rationale",
                severity="error",
                message="Отчёт об ошибке должен содержать rationale.",
            )
        )

    return issues


def is_report_valid(report: ReleaseReport) -> bool:
    """True, если в отчёте нет ошибок валидации (warning допустимы)."""
    return not any(issue.severity == "error" for issue in validate_release_report(report))


__all__ = [
    "FORBIDDEN_PHRASES",
    "ValidationIssue",
    "find_forbidden_phrases",
    "validate_release_report",
    "is_report_valid",
]
