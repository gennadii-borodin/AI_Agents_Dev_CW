"""Тесты оркестрации графа review (M5).

Покрываем ветвление 1 (_validate_inputs), извлечение отчёта (_extract_report)
и сборку графа create_review_graph — без реальных вызовов LLM и БД.
"""

from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI

from qa_agent.config import Settings, get_settings
from qa_agent.evaluation.metrics import CostTracker
from qa_agent.llm.retry import RetryingChatModel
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
    from qa_agent.db.repository import DataState
    from qa_agent.graph.review_graph import _validate_inputs

    monkeypatch.setattr(
        "qa_agent.graph.review_graph.get_engine", lambda: object()
    )
    monkeypatch.setattr(
        "qa_agent.graph.review_graph.check_data_availability",
        lambda engine: DataState.EMPTY,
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
    """Branch 1: готовая БД → раннего выхода нет."""
    from qa_agent.db.repository import DataState
    from qa_agent.graph.review_graph import _validate_inputs

    monkeypatch.setattr(
        "qa_agent.graph.review_graph.get_engine", lambda: object()
    )
    monkeypatch.setattr(
        "qa_agent.graph.review_graph.check_data_availability",
        lambda engine: DataState.READY,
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
    assert isinstance(captured["model"], RetryingChatModel)
    assert isinstance(captured["model"]._inner, ChatOpenAI)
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
        def stream(self, inputs: Any, config: Any, subgraphs: bool = False) -> Any:
            captured_config.update(config)
            report = ReleaseReport(feature="feature-x", decision=ReleaseDecision.GO)
            yield {"values": {"messages": [report]}}

    monkeypatch.setattr(
        "qa_agent.graph.review_graph.create_review_graph", lambda *a, **k: _FakeGraph()
    )
    monkeypatch.setattr("qa_agent.graph.review_graph._db_dsn", lambda: None)

    tracker = CostTracker()
    report = run_review("feature-x", cost_tracker=tracker)

    assert report.decision is ReleaseDecision.GO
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


def test_validate_inputs_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    """Готовая БД (READY) не даёт раннего выхода."""
    from qa_agent.db.repository import DataState
    from qa_agent.graph.review_graph import _validate_inputs

    monkeypatch.setattr("qa_agent.graph.review_graph.get_engine", lambda: object())
    monkeypatch.setattr(
        "qa_agent.graph.review_graph.check_data_availability",
        lambda engine: DataState.READY,
    )
    assert _validate_inputs("f") is None


def test_validate_inputs_schema_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Отсутствие схемы -> ERROR с инструкцией init-db и без сырого SQL."""
    from qa_agent.db.repository import DataState
    from qa_agent.graph.review_graph import _validate_inputs

    monkeypatch.setattr("qa_agent.graph.review_graph.get_engine", lambda: object())
    monkeypatch.setattr(
        "qa_agent.graph.review_graph.check_data_availability",
        lambda engine: DataState.SCHEMA_MISSING,
    )
    report = _validate_inputs("f")
    assert report is not None
    assert report.decision is ReleaseDecision.ERROR
    assert "init-db" in report.rationale
    assert "SELECT" not in report.rationale


def test_validate_inputs_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    """Пустая БД -> ERROR с указанием seed."""
    from qa_agent.db.repository import DataState
    from qa_agent.graph.review_graph import _validate_inputs

    monkeypatch.setattr("qa_agent.graph.review_graph.get_engine", lambda: object())
    monkeypatch.setattr(
        "qa_agent.graph.review_graph.check_data_availability",
        lambda engine: DataState.EMPTY,
    )
    report = _validate_inputs("f")
    assert report is not None
    assert "seed" in report.rationale.lower()


def test_validate_inputs_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    """БД недоступна -> ERROR с понятным сообщением."""
    from qa_agent.db.repository import DataState
    from qa_agent.graph.review_graph import _validate_inputs

    monkeypatch.setattr("qa_agent.graph.review_graph.get_engine", lambda: object())
    monkeypatch.setattr(
        "qa_agent.graph.review_graph.check_data_availability",
        lambda engine: DataState.UNAVAILABLE,
    )
    report = _validate_inputs("f")
    assert report is not None
    assert "недоступна" in report.rationale.lower()


def test_validate_inputs_db_error_classified(monkeypatch: pytest.MonkeyPatch) -> None:
    """Сырая ошибка БД классифицируется без утечки SQL-трейса."""
    from sqlalchemy.exc import ProgrammingError

    from qa_agent.graph.review_graph import _validate_inputs

    def _boom() -> object:
        raise ProgrammingError('relation "requirements" does not exist', None, None)

    monkeypatch.setattr("qa_agent.graph.review_graph.get_engine", _boom)
    report = _validate_inputs("f")
    assert report is not None
    assert report.decision is ReleaseDecision.ERROR
    assert "init-db" in report.rationale
    assert "SELECT" not in report.rationale


def test_run_review_wires_budget_from_settings(
    router: ModelRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_review прокидывает token_budget из настроек в CostTracker."""
    from qa_agent.config import get_settings
    from qa_agent.graph.review_graph import run_review

    monkeypatch.setattr("qa_agent.graph.review_graph._validate_inputs", lambda f: None)
    monkeypatch.setattr("qa_agent.graph.review_graph._db_dsn", lambda: None)

    class _FakeGraph:
        def stream(self, inputs: Any, config: Any, subgraphs: bool = False) -> Any:
            report = ReleaseReport(feature="feature-x", decision=ReleaseDecision.GO)
            yield {"values": {"messages": [report]}}

    monkeypatch.setattr(
        "qa_agent.graph.review_graph.create_review_graph", lambda *a, **k: _FakeGraph()
    )

    tracker = CostTracker()  # бюджет явно не задан
    run_review("feature-x", cost_tracker=tracker)
    assert tracker.token_budget == get_settings().token_budget


def test_run_review_enforces_token_budget(
    router: ModelRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Превышение бюджета токенов прерывает прогон с отчётом Error."""
    from qa_agent.evaluation.metrics import CostTracker
    from qa_agent.graph.review_graph import run_review

    monkeypatch.setattr("qa_agent.graph.review_graph._validate_inputs", lambda f: None)
    monkeypatch.setattr("qa_agent.graph.review_graph._db_dsn", lambda: None)

    class _FakeGraph:
        def stream(self, inputs: Any, config: Any, subgraphs: bool = False) -> Any:
            report = ReleaseReport(feature="feature-x", decision=ReleaseDecision.GO)
            yield {"values": {"messages": [report]}}

    monkeypatch.setattr(
        "qa_agent.graph.review_graph.create_review_graph", lambda *a, **k: _FakeGraph()
    )

    tracker = CostTracker(token_budget=10)
    tracker.add("openai/gpt-4o", 100, 100)  # уже превышен до старта
    report = run_review("feature-x", cost_tracker=tracker)
    assert report.decision is ReleaseDecision.ERROR
    assert "бюджет" in report.rationale.lower()


def test_run_review_stops_stream_on_budget(
    router: ModelRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Прогон прерывается в потоке сразу при превышении бюджета (ранняя остановка)."""
    from qa_agent.evaluation.metrics import CostTracker
    from qa_agent.graph.review_graph import run_review

    monkeypatch.setattr("qa_agent.graph.review_graph._validate_inputs", lambda f: None)
    monkeypatch.setattr("qa_agent.graph.review_graph._db_dsn", lambda: None)

    tracker = CostTracker(token_budget=100)

    class _CountingGraph:
        def __init__(self) -> None:
            self.yields = 0

        def stream(self, inputs: Any, config: Any, subgraphs: bool = False) -> Any:
            for _ in range(10):
                self.yields += 1
                # имитируем расход токенов внутри шага прогона
                tracker.add("openai/gpt-4o", 60, 60)  # 120 > 100 после первого шага
                yield {"values": {"messages": []}}

    graph = _CountingGraph()
    monkeypatch.setattr(
        "qa_agent.graph.review_graph.create_review_graph", lambda *a, **k: graph
    )

    report = run_review("feature-x", cost_tracker=tracker)
    assert report.decision is ReleaseDecision.ERROR
    assert "бюджет" in report.rationale.lower()
    assert graph.yields == 1  # остановка после первого шага, без лишних LLM-вызовов


def test_run_review_budget_error_from_callback(
    router: ModelRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Исключение бюджета из колбэка (per-LLM-call) прерывает прогон с отчётом Error."""

    class _FakeResponse:
        response_metadata: dict[str, Any] = {"model": "openai/gpt-4o"}
        llm_output: dict[str, Any] = {
            "token_usage": {"prompt_tokens": 100, "completion_tokens": 100}
        }

    from qa_agent.evaluation.metrics import CostTrackingCallback
    from qa_agent.graph.review_graph import run_review

    monkeypatch.setattr("qa_agent.graph.review_graph._validate_inputs", lambda f: None)
    monkeypatch.setattr("qa_agent.graph.review_graph._db_dsn", lambda: None)

    class _FakeGraph:
        def stream(self, inputs: Any, config: Any, subgraphs: bool = False) -> Any:
            cb = config["callbacks"][0]
            assert isinstance(cb, CostTrackingCallback)
            cb.on_llm_end(_FakeResponse())  # имитирует завершение LLM-вызова
            yield {"values": {"messages": []}}

    monkeypatch.setattr(
        "qa_agent.graph.review_graph.create_review_graph", lambda *a, **k: _FakeGraph()
    )

    tracker = CostTracker(token_budget=1)
    report = run_review("feature-x", cost_tracker=tracker)
    assert report.decision is ReleaseDecision.ERROR
    assert "бюджет" in report.rationale.lower()


def test_run_review_passes_recursion_limit_to_graph(
    router: ModelRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """settings.recursion_limit передаётся в graph.stream через config."""
    from qa_agent.graph.review_graph import run_review

    monkeypatch.setattr("qa_agent.graph.review_graph._validate_inputs", lambda f: None)
    monkeypatch.setattr("qa_agent.graph.review_graph._db_dsn", lambda: None)

    captured: dict[str, Any] = {}

    class _FakeGraph:
        def stream(self, inputs: Any, config: Any, subgraphs: bool = False) -> Any:
            captured.update(config)
            yield {"values": {"messages": []}}

    monkeypatch.setattr(
        "qa_agent.graph.review_graph.create_review_graph", lambda *a, **k: _FakeGraph()
    )

    report = run_review("feature-x")
    assert report.decision is ReleaseDecision.ERROR
    assert captured.get("recursion_limit") == get_settings().recursion_limit


def test_run_review_recursion_limit_returns_error_report(
    router: ModelRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Исчерпание лимита шагов графа возвращает ERROR-отчёт без проброса исключения."""
    from langgraph.errors import GraphRecursionError

    from qa_agent.graph.review_graph import run_review

    monkeypatch.setattr("qa_agent.graph.review_graph._validate_inputs", lambda f: None)
    monkeypatch.setattr("qa_agent.graph.review_graph._db_dsn", lambda: None)

    class _FakeGraph:
        def stream(self, inputs: Any, config: Any, subgraphs: bool = False) -> Any:
            raise GraphRecursionError()

    monkeypatch.setattr(
        "qa_agent.graph.review_graph.create_review_graph", lambda *a, **k: _FakeGraph()
    )

    report = run_review("feature-x")
    assert report.decision is ReleaseDecision.ERROR
    assert "лимит шагов" in report.rationale


def test_run_review_falls_back_without_checkpointer_on_db_down(
    router: ModelRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Недоступность БД (connect падает) не крашит прогон; human-gate офлайн."""
    import psycopg
    from langgraph.errors import GraphInterrupt

    from qa_agent.graph.review_graph import run_review

    monkeypatch.setattr("qa_agent.graph.review_graph._validate_inputs", lambda f: None)

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("db down")

    monkeypatch.setattr(psycopg.Connection, "connect", _boom)

    class _FakeGraph:
        def stream(self, inputs: Any, config: Any, subgraphs: bool = False) -> Any:
            raise GraphInterrupt()

    monkeypatch.setattr(
        "qa_agent.graph.review_graph.create_review_graph", lambda *a, **k: _FakeGraph()
    )

    report = run_review("feature-x")
    assert report.decision is ReleaseDecision.NO_GO
    assert report.needs_human_approval is True
    assert "офлайн" in report.rationale


def test_run_review_generates_unique_thread_id_per_run(
    router: ModelRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Повторный запуск той же фичи получает разный thread_id (изоляция run-ов)."""
    from qa_agent.graph.review_graph import run_review

    monkeypatch.setattr("qa_agent.graph.review_graph._validate_inputs", lambda f: None)
    monkeypatch.setattr("qa_agent.graph.review_graph._db_dsn", lambda: None)

    captured: list[str] = []

    class _FakeGraph:
        def stream(self, inputs: Any, config: Any, subgraphs: bool = False) -> Any:
            captured.append(config["configurable"]["thread_id"])
            yield {"values": {"messages": []}}

    monkeypatch.setattr(
        "qa_agent.graph.review_graph.create_review_graph", lambda *a, **k: _FakeGraph()
    )

    run_review("feature-x")
    run_review("feature-x")
    assert len(captured) == 2
    assert captured[0] != captured[1]
    assert captured[0].startswith("feature-x:")


def test_ask_human_uses_forced_decision() -> None:
    """_ask_human возвращает принудительный decision без обращения к stdin."""
    from qa_agent.graph.review_graph import _ask_human

    assert _ask_human("feature-x", "да") == "да"
    assert _ask_human("feature-x", "нет") == "нет"
