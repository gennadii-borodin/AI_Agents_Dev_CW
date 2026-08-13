"""Тесты оркестрации графа review (M5).

Покрываем ветвление 1 (_validate_inputs), извлечение отчёта (_extract_report)
и сборку графа create_review_graph — без реальных вызовов LLM и БД.
"""

from typing import Any

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_openai import ChatOpenAI

from qa_agent.config import Settings
from qa_agent.llm.router import ModelRouter
from qa_agent.models.report import ReleaseDecision, ReleaseReport


@pytest.fixture
def router(monkeypatch: pytest.MonkeyPatch) -> ModelRouter:
    """Подменяет get_router в модуле graph на роутер с тестовым ключом."""
    instance = ModelRouter(
        settings=Settings(
            routerai_api_key="test-key",
            routerai_base_url="https://routerai.ru/api/v1",
            model_senior="openai/gpt-4o",
            model_junior="openai/gpt-4o-mini",
        )
    )
    monkeypatch.setattr("qa_agent.graph.review_graph.get_router", lambda: instance)
    monkeypatch.setattr("qa_agent.agents.get_router", lambda: instance)
    return instance


def test_extract_report_passthrough() -> None:
    """ReleaseReport возвращается как есть."""
    from qa_agent.graph.review_graph import _extract_report

    report = ReleaseReport(decision=ReleaseDecision.GO, feature="f")
    assert _extract_report(report) is report


def test_extract_report_from_dict() -> None:
    """Извлечение из dict с сообщением-ReleaseReport."""
    from qa_agent.graph.review_graph import _extract_report

    report = ReleaseReport(decision=ReleaseDecision.NO_GO, feature="f")
    result = _extract_report({"messages": [report]})
    assert result is report


def test_extract_report_ai_message_text() -> None:
    """AIMessage с текстовым содержимым трактуется как ошибка."""
    from qa_agent.graph.review_graph import _extract_report

    result = _extract_report({"messages": [AIMessage(content="промежуточный шаг")]})
    assert result.decision is ReleaseDecision.ERROR


def test_extract_report_empty_returns_error() -> None:
    """Пустой вывод трактуется как ошибка."""
    from qa_agent.graph.review_graph import _extract_report

    result = _extract_report({"messages": []})
    assert result.decision is ReleaseDecision.ERROR


def test_extract_report_plain_text_error() -> None:
    """Произвольный текстовый ответ сохраняется как rationale ошибки."""
    from qa_agent.graph.review_graph import _extract_report

    result = _extract_report({"messages": [AIMessage(content="непонятно")]})
    assert result.decision is ReleaseDecision.ERROR
    assert "непонятно" in result.rationale


def test_validate_inputs_empty_db(monkeypatch: pytest.MonkeyPatch) -> None:
    """Branch 1: пустая БД → отчёт Error без вызова LLM."""
    from qa_agent.graph.review_graph import _validate_inputs

    monkeypatch.setattr(
        "qa_agent.graph.review_graph.get_engine", lambda: object()
    )
    monkeypatch.setattr(
        "qa_agent.graph.review_graph.fetch_requirements", lambda engine: []
    )
    report = _validate_inputs("feature-x")
    assert report is not None
    assert report.decision is ReleaseDecision.ERROR
    assert "пуста" in report.rationale


def test_validate_inputs_db_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Branch 1: ошибка чтения БД → отчёт Error."""
    from qa_agent.graph.review_graph import _validate_inputs

    def _boom(_engine: Any) -> Any:
        raise RuntimeError("db down")

    monkeypatch.setattr("qa_agent.graph.review_graph.get_engine", _boom)
    report = _validate_inputs("feature-x")
    assert report is not None
    assert report.decision is ReleaseDecision.ERROR


def test_validate_inputs_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    """Branch 1: наличие требований → раннего выхода нет."""
    from qa_agent.graph.review_graph import _validate_inputs

    monkeypatch.setattr(
        "qa_agent.graph.review_graph.get_engine", lambda: object()
    )
    monkeypatch.setattr(
        "qa_agent.graph.review_graph.fetch_requirements",
        lambda engine: [object()],
    )
    assert _validate_inputs("feature-x") is None


def test_create_review_graph_spec(router: ModelRouter, monkeypatch: pytest.MonkeyPatch) -> None:
    """create_review_graph собирает deep-агента с ожидаемыми параметрами."""
    from qa_agent.graph.review_graph import create_review_graph

    captured: dict[str, Any] = {}

    def _fake_create(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {"compiled": True}

    monkeypatch.setattr(
        "qa_agent.graph.review_graph.create_deep_agent", _fake_create
    )

    graph = create_review_graph("feature-x", output_dir="/tmp/out")

    assert graph == {"compiled": True}
    assert "response_format" not in captured
    assert captured["subagents"] is not None
    assert len(captured["subagents"]) == 3
    assert isinstance(captured["model"], ChatOpenAI)
    assert captured["interrupt_on"] == {"request_human_approval": True}
    tool_names = [t.name for t in captured["tools"]]
    assert "request_human_approval" in tool_names
    assert "submit_release_report" in tool_names
    assert captured["skills"] == ["src/qa_agent/skills"]
    assert captured["memory"] == ["src/qa_agent/AGENTS.md"]


def test_run_review_attaches_cost_callbacks(
    router: ModelRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_review подключает CostTrackingCallback через config при наличии трекера."""
    from qa_agent.evaluation.metrics import CostTracker
    from qa_agent.graph.review_graph import run_review

    monkeypatch.setattr("qa_agent.graph.review_graph._validate_inputs", lambda f: None)
    captured_config: dict[str, Any] = {}

    class _FakeGraph:
        def invoke(self, inputs: Any, config: Any) -> ReleaseReport:
            captured_config.update(config)
            return ReleaseReport(feature="feature-x", decision=ReleaseDecision.GO)

    monkeypatch.setattr(
        "qa_agent.graph.review_graph.create_review_graph", lambda *a, **k: _FakeGraph()
    )
    monkeypatch.setattr("qa_agent.graph.review_graph._db_dsn", lambda: None)

    tracker = CostTracker()
    result = run_review("feature-x", cost_tracker=tracker)

    assert result.report.decision is ReleaseDecision.GO
    assert "callbacks" in captured_config
    assert captured_config["callbacks"][0].__class__.__name__ == "CostTrackingCallback"


def test_extract_report_structured_response() -> None:
    """structured_response (как объект) извлекается корректно."""
    from qa_agent.graph.review_graph import _extract_report

    report = ReleaseReport(decision=ReleaseDecision.GO_WITH_RISKS, feature="f")
    result = _extract_report({"structured_response": report, "messages": []})
    assert result is report


def test_extract_report_structured_response_dict() -> None:
    """structured_response-словарь парсится через model_validate."""
    from qa_agent.graph.review_graph import _extract_report

    payload = {"feature": "f", "decision": "Go", "rationale": "ok"}
    result = _extract_report({"structured_response": payload, "messages": []})
    assert result.decision is ReleaseDecision.GO
    assert result.feature == "f"


def test_extract_report_json_text() -> None:
    """JSON в тексте AIMessage парсится в ReleaseReport."""
    import json

    from qa_agent.graph.review_graph import _extract_report

    payload = {
        "feature": "f",
        "decision": "Go with risks",
        "rationale": "ok",
        "risks": ["r1"],
    }
    text = json.dumps(payload, ensure_ascii=False)
    result = _extract_report({"messages": [AIMessage(content=text)]})
    assert result.decision is ReleaseDecision.GO_WITH_RISKS
    assert result.feature == "f"
    assert result.risks == ["r1"]


def test_extract_report_json_with_fence() -> None:
    """JSON в markdown-вставке ```json извлекается корректно."""
    import json

    from qa_agent.graph.review_graph import _extract_report

    payload = {"feature": "f", "decision": "No-Go", "rationale": "blocker"}
    text = (
        "Вот отчёт:\n```json\n"
        + json.dumps(payload, ensure_ascii=False)
        + "\n```\nСпасибо."
    )
    result = _extract_report({"messages": [AIMessage(content=text)]})
    assert result.decision is ReleaseDecision.NO_GO
    assert result.rationale == "blocker"


def test_extract_report_from_tool_call() -> None:
    """Вызов инструмента submit_release_report парсится в ReleaseReport."""
    from qa_agent.graph.review_graph import _extract_report

    args = {
        "feature": "f",
        "decision": "Go with risks",
        "rationale": "ок",
        "risks": ["r1"],
        "needs_human_approval": True,
    }
    call = {"name": "submit_release_report", "args": args, "id": "c1", "type": "tool_call"}
    msg = AIMessage(content="", tool_calls=[call])
    result = _extract_report({"messages": [msg]})
    assert result.decision is ReleaseDecision.GO_WITH_RISKS
    assert result.feature == "f"
    assert result.risks == ["r1"]
    assert result.needs_human_approval is True


def test_extract_report_tool_call_priority_over_text() -> None:
    """Tool-call имеет приоритет над текстом последнего сообщения."""
    from qa_agent.graph.review_graph import _extract_report

    args = {"feature": "f", "decision": "Go", "rationale": "ok"}
    call2 = {"name": "submit_release_report", "args": args, "id": "c1", "type": "tool_call"}
    tool_msg = AIMessage(content="", tool_calls=[call2])
    text_msg = AIMessage(content="какой-то промежуточный текст")
    result = _extract_report({"messages": [text_msg, tool_msg]})
    assert result.decision is ReleaseDecision.GO
    assert result.rationale == "ok"


def test_extract_subagent_reports() -> None:
    """Отчёты субагентов извлекаются по соответствию task tool_call_id."""
    from qa_agent.graph.review_graph import _extract_subagent_reports

    task_call = {
        "name": "task",
        "id": "call_x",
        "args": {"subagent_type": "coverage_analyst", "description": "проверь"},
        "type": "tool_call",
    }
    ai = AIMessage(content="", tool_calls=[task_call])
    tm = ToolMessage(content="## Покрытие\nВсего: 20", tool_call_id="call_x", name="task")
    reports = _extract_subagent_reports({"messages": [ai, tm]})
    assert len(reports) == 1
    assert reports[0].name == "coverage_analyst"
    assert reports[0].title == "Анализ покрытия требований"
    assert "Покрытие" in reports[0].content


def test_extract_subagent_reports_ignores_other_tools() -> None:
    """Обычные tool-сообщения без task не считаются отчётами субагентов."""
    from qa_agent.graph.review_graph import _extract_subagent_reports

    tm = ToolMessage(content="что-то", tool_call_id="other", name="read_file")
    assert _extract_subagent_reports({"messages": [tm]}) == []


def test_extract_subagent_reports_empty() -> None:
    """Пустой результат графа → пустой список отчётов субагентов."""
    from qa_agent.graph.review_graph import _extract_subagent_reports

    assert _extract_subagent_reports({"messages": []}) == []
    assert _extract_subagent_reports(None) == []


def test_extract_subagent_reports_dedupes() -> None:
    """Повторные вызовы одного субагента → один отчёт (берётся последний)."""
    from qa_agent.graph.review_graph import _extract_subagent_reports

    def _call(cid: str) -> dict[str, Any]:
        args = {"subagent_type": "coverage_analyst"}
        return {"name": "task", "id": cid, "args": args, "type": "tool_call"}

    ai = AIMessage(content="", tool_calls=[_call("a"), _call("b")])
    first = ToolMessage(content="первый прогон", tool_call_id="a", name="task")
    second = ToolMessage(content="второй прогон", tool_call_id="b", name="task")
    reports = _extract_subagent_reports({"messages": [ai, first, second]})
    assert len(reports) == 1
    assert reports[0].content == "второй прогон"
