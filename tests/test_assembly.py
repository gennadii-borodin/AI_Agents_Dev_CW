"""Детерминированная сборка числовых полей отчёта и захват выводов субагентов.

Регрессия: супервизор (deepseek-v4-pro) ненадёжно транскрибирует выводы
субагентов во вложенную схему ReleaseReport, из-за чего coverage/test_design
оставались на Pydantic-дефолтах (все нули). Проверяем, что драйвер заполняет
эти поля напрямую из детерминированных инструментов, а качественную часть
(decision/risks/rationale) оставляет за LLM. Также проверяем захват
детальных выводов субагентов по полю name сообщения и корректный сбор
сообщений из потока графа (node-обновления, дедуп при возобновлении).
"""

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from qa_agent.graph.review_graph import (
    SUBAGENT_NAMES,
    _assemble_release_report,
    _collect_stream_messages,
    _collect_subagent_outputs,
    _stream_report_messages,
)
from qa_agent.models.report import ReleaseDecision, ReleaseReport
from qa_agent.models.results import (
    CoverageGap,
    CoverageResult,
    QualityGateCheck,
    QualityGateResult,
)


def _fake_coverage() -> CoverageResult:
    return CoverageResult(
        total_requirements=10,
        covered_requirements=8,
        weighted_coverage_pct=80.0,
        critical_coverage_pct=100.0,
        gaps=[
            CoverageGap(
                requirement_id="REQ-1", title="t", priority="High", category="F", kind="no_tests"
            )
        ],
    )


def _fake_quality_gate() -> QualityGateResult:
    return QualityGateResult(
        evaluated=5,
        passed=4,
        failed=1,
        checks=[
            QualityGateCheck(
                test_case_id="TC-1",
                id_valid=True,
                title_within_limit=True,
                required_fields_present=True,
                steps_have_expected_result=True,
                issues=["запрещённая формулировка"],
            )
        ],
    )


def test_assemble_fills_numbers_from_tools_when_llm_report_zeros(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Числовые поля берутся из инструментов даже если LLM вернул нули."""
    monkeypatch.setattr(
        "qa_agent.graph.review_graph.check_requirements_coverage", _fake_coverage
    )
    monkeypatch.setattr(
        "qa_agent.graph.review_graph.evaluate_quality_gate", _fake_quality_gate
    )

    llm_report = ReleaseReport(
        feature="payments",
        decision=ReleaseDecision.GO_WITH_RISKS,
        rationale="Агрегировано супервизором.",
        risks=["Риск 1"],
    )
    report = _assemble_release_report("payments", llm_report, llm_provided=True)

    assert report.feature == "payments"
    # Качественная часть — от LLM.
    assert report.decision is ReleaseDecision.GO_WITH_RISKS
    assert report.risks == ["Риск 1"]
    # Числовая часть — детерминированная (не нули).
    assert report.coverage.total_requirements == 10
    assert report.coverage.covered_requirements == 8
    assert report.coverage.weighted_coverage_pct == 80.0
    assert report.coverage.critical_coverage_pct == 100.0
    assert report.coverage.uncovered_or_risky == ["REQ-1: no_tests"]
    assert report.test_design.score == 80.0
    assert report.test_design.weak_cases == ["TC-1"]


def test_assemble_returns_error_when_no_llm_report(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Пустой ответ агента (нет отчёта LLM) → ERROR, без подмены решением."""
    monkeypatch.setattr(
        "qa_agent.graph.review_graph.check_requirements_coverage", _fake_coverage
    )
    monkeypatch.setattr(
        "qa_agent.graph.review_graph.evaluate_quality_gate", _fake_quality_gate
    )

    report = _assemble_release_report("payments", None, llm_provided=False)
    assert report.decision is ReleaseDecision.ERROR
    assert report.needs_human_approval is True
    # Числа всё равно заполнены (для диагностики), но решение — ошибка.
    assert report.coverage.total_requirements == 10


def test_collect_subagent_outputs_captures_by_name() -> None:
    """Последний непустой вывод каждого субагента (по .name) захватывается."""
    messages = [
        AIMessage(content="промежуточное", name="coverage_analyst"),
        AIMessage(content="итог coverage", name="coverage_analyst"),
        AIMessage(content="итог test_design", name="test_design_analyst"),
        AIMessage(content="итог standards", name="standards_analyst"),
        AIMessage(content="финальный отчёт супервизора"),
    ]
    outputs = _collect_subagent_outputs(messages, SUBAGENT_NAMES)

    assert set(outputs.keys()) == {
        "coverage_analyst",
        "test_design_analyst",
        "standards_analyst",
    }
    assert outputs["coverage_analyst"] == "итог coverage"
    assert outputs["test_design_analyst"] == "итог test_design"
    assert outputs["standards_analyst"] == "итог standards"


def test_stream_report_messages_from_node_updates() -> None:
    """Сообщения собираются из node-обновлений (model/tools), а не только values."""
    # Режим updates: ключи — имена узлов, поля values нет.
    chunk = {
        "model": {"messages": [AIMessage(content="решение", name="qa_review_agent")]},
        "tools": {"messages": [HumanMessage(content="результат инструмента")]},
    }
    assert _stream_report_messages(chunk) == [
        AIMessage(content="решение", name="qa_review_agent"),
        HumanMessage(content="результат инструмента"),
    ]
    # Корневой чанк со значениями тоже поддерживается.
    assert _stream_report_messages({"values": {"messages": [AIMessage(content="x")]}}) == [
        AIMessage(content="x")
    ]


def test_collect_stream_messages_accumulates_across_resume() -> None:
    """При возобновлении после human-gate сообщения накапливаются, не теряясь.

    Регрессия: замена списка (``any_msgs[:] = ...``) стирала вызов
    submit_release_report из до-interrupt-фазы, из-за чего отчёт был пустым.
    """
    root: list = []
    any_msgs: list = []
    pre = (
        (),
        {"model": {"messages": [AIMessage(content="до gate", name="qa_review_agent")]}},
    )
    post = (
        (),
        {
            "model": {
                "messages": [
                    AIMessage(
                        content="",
                        name="qa_review_agent",
                        tool_calls=[
                            {
                                "name": "submit_release_report",
                                "args": {"decision": "Go"},
                                "id": "c1",
                            }
                        ],
                    )
                ]
            }
        },
    )
    _collect_stream_messages(pre, root, any_msgs)
    _collect_stream_messages(post, root, any_msgs)
    # Оба сообщения сохранены (дедуп по id), вызов инструмента не потерян.
    assert len(any_msgs) == 2
    assert any(
        getattr(m, "tool_calls", None)
        and m.tool_calls[0]["name"] == "submit_release_report"
        for m in any_msgs
    )
