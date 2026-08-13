"""Инструмент: покрытие требований тест-кейсами (детерминированный слой)."""

from sqlalchemy import Engine

from qa_agent.config import get_settings
from qa_agent.db.repository import (
    classify_db_error,
    fetch_requirements,
    fetch_test_cases,
)
from qa_agent.db.schema import get_engine
from qa_agent.models.requirements import Requirement
from qa_agent.models.results import CoverageGap, CoverageResult, RequirementCoverage
from qa_agent.models.test_cases import TestCase
from qa_agent.tools.errors import ToolError

_POSITIVE_TYPES = {"Functional", "UI", "E2E", "API", "Integration", "Smoke", "Regression"}

# P2: ограничение детального списка по требованиям в ответе агента, чтобы
# он не вздувал контекст при большом числе требований (сначала пробелы).
_MAX_PER_REQUIREMENT = 50


def _is_indirect(types: set[str], has_negative: bool, has_boundary: bool) -> bool:
    """Косвенное покрытие: нет ни negative, ни boundary, ни позитивных типов."""
    return not has_negative and not has_boundary and not (types & _POSITIVE_TYPES)


def compute_coverage(
    requirements: list[Requirement],
    test_cases: list[TestCase],
    weights: dict[str, int],
) -> CoverageResult:
    """Строит матрицу REQ→TC и weighted coverage.

    Детерминированный слой: агрегирует веса приоритетов и помечает кандидатов
    на пробелы покрытия (верификация «реального» покрытия — за LLM-слоем).

    Args:
        requirements: требования фичи.
        test_cases: тест-кейсы фичи.
        weights: словарь приоритет → вес.

    Returns:
        CoverageResult со сводкой и кандидатами пробелов.
    """
    by_req: dict[str, list[TestCase]] = {}
    for tc in test_cases:
        by_req.setdefault(tc.req, []).append(tc)

    per_req: list[RequirementCoverage] = []
    gaps: list[CoverageGap] = []
    total_weight = 0
    covered_weight = 0
    critical_total = 0
    critical_covered = 0

    for req in requirements:
        tcs = by_req.get(req.requirement_id, [])
        types = sorted({tc.test_type for tc in tcs if tc.test_type})
        weight = weights.get(req.priority, 1)
        total_weight += weight
        if req.priority == "Critical":
            critical_total += 1

        covered_directly = len(tcs) > 0
        has_negative = any(tc.test_type == "Negative" for tc in tcs)
        has_boundary = any(tc.test_type == "Boundary" for tc in tcs)
        if covered_directly:
            covered_weight += weight
            if req.priority == "Critical":
                critical_covered += 1

        per_req.append(
            RequirementCoverage(
                requirement_id=req.requirement_id,
                title=req.title,
                priority=req.priority,
                category=req.category,
                weight=weight,
                test_case_count=len(tcs),
                test_types=types,
                covered_directly=covered_directly,
                has_negative=has_negative,
                has_boundary=has_boundary,
            )
        )

        if not covered_directly:
            gaps.append(
                CoverageGap(
                    requirement_id=req.requirement_id,
                    title=req.title,
                    priority=req.priority,
                    category=req.category,
                    kind="no_tests",
                )
            )
        elif not types or _is_indirect(set(types), has_negative, has_boundary):
            gaps.append(
                CoverageGap(
                    requirement_id=req.requirement_id,
                    title=req.title,
                    priority=req.priority,
                    category=req.category,
                    kind="indirect_only",
                )
            )
        elif all(tc.test_type == "Negative" for tc in tcs):
            gaps.append(
                CoverageGap(
                    requirement_id=req.requirement_id,
                    title=req.title,
                    priority=req.priority,
                    category=req.category,
                    kind="negative_only",
                )
            )

    covered_requirements = sum(1 for rc in per_req if rc.covered_directly)
    weighted_pct = (covered_weight / total_weight * 100) if total_weight else 100.0
    critical_pct = (critical_covered / critical_total * 100) if critical_total else 100.0
    # Пробелы — в начало, затем ограничение длины списка.
    per_req_sorted = sorted(per_req, key=lambda rc: not rc.covered_directly)
    if len(per_req_sorted) > _MAX_PER_REQUIREMENT:
        per_req_sorted = per_req_sorted[:_MAX_PER_REQUIREMENT]
    return CoverageResult(
        total_requirements=len(requirements),
        covered_requirements=covered_requirements,
        weighted_coverage_pct=round(weighted_pct, 2),
        critical_coverage_pct=round(critical_pct, 2),
        gaps=gaps,
        per_requirement=per_req_sorted,
    )


def check_requirements_coverage(engine: Engine | None = None) -> CoverageResult:
    """Вычисляет покрытие требований по данным из БД.

    SOP для агента: вернуть сводку покрытия и список кандидатов-пробелов;
    сами пробелы (реальное/косвенное покрытие) верифицирует LLM-слой.

    Args:
        engine: SQLAlchemy-движок; по умолчанию из настроек.

    Raises:
        ToolError: при отсутствии данных или сбое БД (код ``coverage.empty``/
        ``coverage.db_error``).
    """
    try:
        target = engine or get_engine()
        requirements = fetch_requirements(target)
        test_cases = fetch_test_cases(target)
    except Exception as exc:  # noqa: BLE001 — любой сбой БД -> структурированная ошибка
        _category, message = classify_db_error(exc)
        raise ToolError("coverage.db_error", message) from exc
    if not requirements:
        raise ToolError("coverage.empty", "В базе нет требований для анализа покрытия.")
    return compute_coverage(requirements, test_cases, get_settings().weights_by_priority)
