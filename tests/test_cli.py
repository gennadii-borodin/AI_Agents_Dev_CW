"""Интеграционный тест CLI `qa_agent review` (M7).

Проверяем полный путь CLI: команда review -> run_review -> write_report,
без реальных вызовов LLM и БД (run_review замокан на sample-отчёт).
"""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from typer.testing import CliRunner

from qa_agent.cli import app
from qa_agent.models.report import ReleaseDecision, ReleaseReport, ReviewResult

runner = CliRunner()

_FIXED_SESSION_ID = "sess-fixed"


@contextmanager
def _stub_session_scope(_feature: str) -> Iterator[str]:
    """Детерминированный session_scope для тестов CLI."""
    yield _FIXED_SESSION_ID


def _stub_session(monkeypatch: pytest.MonkeyPatch) -> None:
    """Подменяет session_scope фиксированным id (без реальной трассировки)."""
    monkeypatch.setattr("qa_agent.tracing.session.session_scope", _stub_session_scope)


def _stub_tracing(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """Подменяет setup_tracing заглушкой, чтобы тесты не ходили в Phoenix."""
    calls = {"n": 0}

    def _fake(project_name: str = "", endpoint: str | None = None) -> None:
        calls["n"] += 1

    monkeypatch.setattr("qa_agent.tracing.setup_tracing", _fake)
    return calls


def _sample_report(feature: str) -> ReleaseReport:
    return ReleaseReport(
        feature=feature,
        decision=ReleaseDecision.GO_WITH_RISKS,
        coverage={
            "total_requirements": 10,
            "covered_requirements": 9,
            "weighted_coverage_pct": 90.0,
            "critical_coverage_pct": 100.0,
        },
        test_design={"score": 84.0, "missing_negative": 1, "missing_boundary": 2},
        standards={"compliance_pct": 94.0, "blocking_violations": 0},
        risks=["Риск регрессии"],
        rationale="Покрытие критичных требований полное.",
        needs_human_approval=True,
    )


def test_review_writes_reports(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Команда review формирует JSON и Markdown и печатает решение/метрики."""
    monkeypatch.setattr(
        "qa_agent.graph.review_graph.run_review",
        lambda feature, cost_tracker=None: ReviewResult(report=_sample_report(feature)),
    )
    trace_calls = _stub_tracing(monkeypatch)
    _stub_session(monkeypatch)

    result = runner.invoke(app, ["review", "payment-refund", "--output", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert trace_calls["n"] == 1
    assert "Go with risks" in result.output
    assert "Метрики" in result.output
    folder = tmp_path / f"payment-refund-{_FIXED_SESSION_ID}"
    json_file = folder / "release_report.json"
    md_file = folder / "release_report.md"
    assert json_file.exists()
    assert md_file.exists()
    assert "GO WITH RISKS" in md_file.read_text(encoding="utf-8")


def test_review_branch1_error_still_writes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """При отсутствии данных (Error) отчёт всё равно пишется."""
    error_report = ReleaseReport(
        feature="x", decision=ReleaseDecision.ERROR, rationale="База пуста."
    )
    monkeypatch.setattr(
        "qa_agent.graph.review_graph.run_review",
        lambda feature, cost_tracker=None: ReviewResult(report=error_report),
    )
    _stub_tracing(monkeypatch)
    _stub_session(monkeypatch)

    result = runner.invoke(app, ["review", "x", "--output", str(tmp_path), "--no-cost"])
    assert result.exit_code == 0, result.output
    assert "Error" in result.output
    assert (tmp_path / f"x-{_FIXED_SESSION_ID}" / "release_report.json").exists()
