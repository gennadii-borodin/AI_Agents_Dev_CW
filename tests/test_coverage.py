"""Тесты инструмента check_requirements_coverage."""

from qa_agent.models.requirements import Priority, Requirement
from qa_agent.models.results import CoverageResult
from qa_agent.models.test_cases import TestCase
from qa_agent.tools.check_requirements_coverage import compute_coverage


def _req(req_id: str, priority: Priority) -> Requirement:
    return Requirement(
        requirement_id=req_id,
        title=f"Требование {req_id}",
        requirement_text="Текст",
        category="Функциональное",
        priority=priority,
    )


def _tc(tc_id: str, req: str, test_type: str) -> TestCase:
    return TestCase(test_case_id=tc_id, req=req, title=f"Тест {tc_id}", test_type=test_type)


def test_compute_coverage_counts() -> None:
    """Полностью покрытое требование даёт 100% weighted coverage."""
    reqs = [_req("REQ-001", Priority.HIGH)]
    tcs = [_tc("TC-0001", "REQ-001", "Functional"), _tc("TC-0002", "REQ-001", "Negative")]
    result = compute_coverage(reqs, tcs, {"High": 3, "Critical": 5, "Medium": 1, "Low": 1})
    assert isinstance(result, CoverageResult)
    assert result.total_requirements == 1
    assert result.covered_requirements == 1
    assert result.weighted_coverage_pct == 100.0


def test_compute_coverage_no_tests_gap() -> None:
    """Требование без тестов помечается пробелом no_tests."""
    reqs = [_req("REQ-002", Priority.MEDIUM)]
    result = compute_coverage(reqs, [], {"High": 3, "Critical": 5, "Medium": 1, "Low": 1})
    assert result.covered_requirements == 0
    assert result.gaps[0].kind == "no_tests"


def test_compute_coverage_critical_weight() -> None:
    """Critical-требование весит больше при weighted coverage."""
    reqs = [_req("REQ-001", Priority.CRITICAL), _req("REQ-002", Priority.LOW)]
    tcs = [_tc("TC-0001", "REQ-001", "Functional")]
    result = compute_coverage(reqs, tcs, {"High": 3, "Critical": 5, "Medium": 1, "Low": 1})
    assert result.critical_coverage_pct == 100.0
    assert result.weighted_coverage_pct < 100.0


def test_compute_coverage_negative_only_gap() -> None:
    """Покрытие только negative-тестами помечается как negative_only."""
    reqs = [_req("REQ-003", Priority.HIGH)]
    tcs = [_tc("TC-0001", "REQ-003", "Negative")]
    result = compute_coverage(reqs, tcs, {"High": 3, "Critical": 5, "Medium": 1, "Low": 1})
    assert result.gaps[0].kind == "negative_only"
