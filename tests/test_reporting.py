"""Тесты генерации отчётов JSON/Markdown (M7)."""

import json
from pathlib import Path

import pytest

from qa_agent.models.report import ReleaseDecision, ReleaseReport
from qa_agent.reporting import _slug, render_markdown, write_report


def _sample_report() -> ReleaseReport:
    return ReleaseReport(
        feature="Payment refund",
        decision=ReleaseDecision.GO_WITH_RISKS,
        coverage={
            "total_requirements": 10,
            "covered_requirements": 9,
            "weighted_coverage_pct": 90.0,
            "critical_coverage_pct": 100.0,
        },
        test_design={"score": 84.0, "missing_negative": 1, "missing_boundary": 2},
        standards={"compliance_pct": 94.0, "blocking_violations": 0},
        risks=["Риск регрессии платежей"],
        blockers=[],
        rationale="Покрытие критичных требований полное.",
        needs_human_approval=True,
    )


def test_slug_safe() -> None:
    """_slug преобразует имя фичи в безопасное имя файла."""
    assert _slug("Payment refund!") == "payment_refund"
    assert _slug("  ") == "feature"


def test_render_markdown_contains_sections() -> None:
    """Markdown содержит имя фичи, решение и ключевые секции."""
    md = render_markdown(_sample_report())
    assert "Payment refund" in md
    assert "GO WITH RISKS" in md
    assert "## Покрытие требований" in md
    assert "## Качество тест-дизайна" in md
    assert "## Соответствие стандартам QA" in md
    assert "Риск регрессии платежей" in md
    assert "human approval" in md


def test_write_report_creates_both(tmp_path: Path) -> None:
    """write_report пишет валидный JSON и Markdown и возвращает пути."""
    json_path, md_path = write_report(_sample_report(), output_dir=tmp_path)
    assert json_path.exists() and md_path.exists()
    data = json.loads(json_path.read_text(encoding="utf-8"))
    restored = ReleaseReport.model_validate(data)
    assert restored.decision is ReleaseDecision.GO_WITH_RISKS
    assert "GO WITH RISKS" in md_path.read_text(encoding="utf-8")


def test_write_report_default_dir_is_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Без output_dir используется reports_dir из настроек."""
    from qa_agent import config as config_mod

    monkeypatch.setattr(
        "qa_agent.reporting.get_settings",
        lambda: config_mod.Settings(reports_dir=tmp_path),
    )
    json_path, _ = write_report(_sample_report())
    assert json_path.parent == tmp_path


def test_write_report_includes_session_id(tmp_path: Path) -> None:
    """session_id попадает в имя и JSON-, и MD-файла."""
    json_path, md_path = write_report(
        _sample_report(), output_dir=tmp_path, session_id="payments-ab12cd34"
    )
    assert json_path.name == "payment_refund.payments-ab12cd34.report.json"
    assert md_path.name == "payment_refund.payments-ab12cd34.report.md"
