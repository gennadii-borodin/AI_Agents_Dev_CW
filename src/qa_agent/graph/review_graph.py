"""Оркестрация QA-review: create_deep_agent (супервизор + 3 субагента) + граф.

Ветвления:
- branch 1 — невалидные/пустые входные данные → ранний выход с отчётом Error.
- branch 2 — QA-lead (LLM, senior) выносит решение Go / Go with risks / No-Go;
  для Go with risks / No-Go граф ставится на паузу через human-gate
  (interrupt_on на request_human_approval) и возобновляется через checkpointer.
"""

import json
import re
from typing import Any

from deepagents import (
    GeneralPurposeSubagentProfile,
    HarnessProfile,
    create_deep_agent,
    register_harness_profile,
)
from deepagents.backends import FilesystemBackend
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool, tool
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.errors import GraphInterrupt

from qa_agent.agents import SUPERVISOR_SYSTEM_PROMPT, build_subagents
from qa_agent.config import PROJECT_ROOT, get_settings
from qa_agent.db.repository import (
    DataState,
    check_data_availability,
    classify_db_error,
)
from qa_agent.db.schema import get_engine
from qa_agent.evaluation.metrics import (
    CostTracker,
    CostTrackingCallback,
    TokenBudgetExceeded,
)
from qa_agent.llm.router import TaskTier, get_router
from qa_agent.models.report import ReleaseDecision, ReleaseReport
from qa_agent.tools.agent_tools import AGENT_TOOLS
from qa_agent.tracing.spans import span, traced

register_harness_profile(
    "openai",
    HarnessProfile(general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False)),
)


@tool
def request_human_approval(reason: str) -> str:
    """Запрашивает подтверждение человека перед финальным решением No-Go/Go with risks.

    Args:
        reason: обоснование, почему требуется подтверждение человека.
    """
    return f"Требуется подтверждение человека: {reason}"


def _submit_release_report(**_kwargs: Any) -> str:
    """Принимает итоговый release quality report (вызывается супервизором)."""
    return "Release quality report принят."


submit_release_report = StructuredTool.from_function(
    name="submit_release_report",
    description=(
        "Верни итоговый release quality report по результатам QA-review. "
        "ОБЯЗАТЕЛЬНО вызови этот инструмент как финальный шаг, заполнив все поля "
        "ReleaseReport на основе выводов субагентов (coverage, test_design, "
        "standards, risks, blockers, decision, needs_human_approval)."
    ),
    args_schema=ReleaseReport,
    func=_submit_release_report,
)


def _db_dsn() -> str | None:
    """Возвращает DSN для checkpointer или None, если БД недоступна."""
    try:
        return get_settings().database_url.replace("+psycopg", "")
    except Exception:  # noqa: BLE001
        return None


def create_review_graph(
    feature: str,
    output_dir: str | None = None,
    model: BaseChatModel | None = None,
    checkpointer: Any = None,
) -> Any:
    """Собирает deep-агента (супервизор + 3 субагента) для QA-review фичи.

    Args:
        feature: имя фичи для отчёта.
        output_dir: каталог для отчётов (передаётся в промпт).
        model: модель супервизора (ChatOpenAI); по умолчанию senior из ModelRouter.
        checkpointer: LangGraph checkpointer; по умолчанию строится из БД.

    Returns:
        Скомпилированный граф (CompiledStateGraph).
    """
    router = get_router()
    supervisor_model = model or router.chat_model(TaskTier.SENIOR)
    backend = FilesystemBackend(root_dir=PROJECT_ROOT)
    return create_deep_agent(
        model=supervisor_model,
        tools=[*AGENT_TOOLS, request_human_approval, submit_release_report],
        system_prompt=SUPERVISOR_SYSTEM_PROMPT,
        subagents=build_subagents(),
        skills=["src/qa_agent/skills"],
        memory=["src/qa_agent/AGENTS.md"],
        backend=backend,
        interrupt_on={"request_human_approval": True},
        checkpointer=checkpointer,
        name="qa_review_agent",
    )


def _coerce_report(value: object) -> ReleaseReport | None:
    """Приводит значение к ReleaseReport: уже объект, dict через model_validate."""
    if isinstance(value, ReleaseReport):
        return value
    if isinstance(value, dict):
        try:
            return ReleaseReport.model_validate(value)
        except Exception:  # noqa: BLE001
            return None
    if isinstance(value, AIMessage) and isinstance(value.content, ReleaseReport):
        return value.content
    return None


@traced("qa_review.validate_inputs")
def _validate_inputs(feature: str) -> ReleaseReport | None:
    """Branch 1: ранний выход при проблемах с БД/данными (graceful, без сырых трейсов)."""
    try:
        engine = get_engine()
        state = check_data_availability(engine)
    except Exception as exc:  # noqa: BLE001
        _category, message = classify_db_error(exc)
        return ReleaseReport(
            feature=feature,
            decision=ReleaseDecision.ERROR,
            rationale=message,
        )
    if state is DataState.READY:
        return None
    messages = {
        DataState.SCHEMA_MISSING: (
            "База не инициализирована: выполните `qa_agent init-db` "
            "(и при необходимости `qa_agent seed`)."
        ),
        DataState.EMPTY: (
            "База пуста: нет требований для анализа (выполните `qa_agent seed`)."
        ),
        DataState.UNAVAILABLE: (
            "БД недоступна: проверьте DATABASE_URL и что PostgreSQL запущен."
        ),
    }
    return ReleaseReport(
        feature=feature,
        decision=ReleaseDecision.ERROR,
        rationale=messages.get(state, "Неизвестное состояние базы данных."),
    )


@traced("qa_review.run_review")
def run_review(
    feature: str,
    cost_tracker: CostTracker | None = None,
) -> ReleaseReport:
    """Запускает полный QA-review фичи и возвращает release quality report.

    Branch 1 — пустые/невалидные данные → отчёт Error без вызова LLM.
    Branch 2 — решение QA-lead; при Go with risks / No-Go граф приостанавливается
    для подтверждения человека и возобновляется.

    Args:
        feature: имя фичи.
        cost_tracker: опциональный трекер стоимости LLM-вызовов; если задан,
            к графу подключается CostTrackingCallback.

    Returns:
        ReleaseReport с рекомендацией и сводками.
    """
    early = _validate_inputs(feature)
    if early is not None:
        return early

    if cost_tracker is not None and cost_tracker.token_budget is None:
        cost_tracker.set_budget(get_settings().token_budget)

    dsn = _db_dsn()
    user_msg = (
        f"Проведи комплексный QA-review фичи «{feature}». Используй субагентов и "
        f"инструменты. В конце ОБЯЗАТЕЛЬНО вызови инструмент submit_release_report, "
        f"заполнив все поля ReleaseReport на основе реальных данных от субагентов."
    )
    inputs: Any = {"messages": [("user", user_msg)]}
    config: Any = {"configurable": {"thread_id": feature}}
    if cost_tracker is not None:
        config["callbacks"] = [CostTrackingCallback(cost_tracker)]

    if dsn is None:
        graph = create_review_graph(feature)
        return _run_graph(graph, inputs, config, feature, cost_tracker=cost_tracker)

    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
    from psycopg import Connection
    from psycopg.rows import dict_row

    serde = JsonPlusSerializer(
        allowed_msgpack_modules={
            ("qa_agent.models.report", "ReleaseReport"),
            ("qa_agent.models.report", "ReleaseDecision"),
        }
    )
    with Connection.connect(
        dsn, autocommit=True, prepare_threshold=0, row_factory=dict_row
    ) as conn:
        saver = PostgresSaver(conn, serde=serde)
        saver.setup()
        graph = create_review_graph(feature, checkpointer=saver)
        return _run_graph(
            graph, inputs, config, feature, cost_tracker=cost_tracker
        )


def _token_budget_error(feature: str, tracker: Any) -> ReleaseReport:
    """Формирует отчёт об ошибке при превышении бюджета токенов прогона."""
    detail = ""
    if tracker is not None:
        snap = tracker.snapshot()
        budget = tracker.token_budget
        detail = f" Использовано токенов: {snap.total_tokens} (лимит: {budget})."
    return ReleaseReport(
        feature=feature,
        decision=ReleaseDecision.ERROR,
        rationale="Превышен бюджет токенов прогона." + detail,
    )


def _run_graph(
    graph: Any, inputs: Any, config: Any, feature: str, cost_tracker: Any = None
) -> ReleaseReport:
    """Выполняет граф с обработкой human-gate (GraphInterrupt) и бюджета токенов."""
    report: ReleaseReport | None = None

    def _budget_exceeded() -> bool:
        return cost_tracker is not None and cost_tracker.is_exceeded()

    with span("qa_review.run_graph", {"qa_review.feature": feature}) as sp:
        try:
            result = graph.invoke(inputs, config)
            report = _extract_report(result)
            if _budget_exceeded():
                report = _token_budget_error(feature, cost_tracker)
        except TokenBudgetExceeded:
            report = _token_budget_error(feature, cost_tracker)
        except GraphInterrupt:
            attempts = 0
            for _ in range(3):
                attempts += 1
                _ask_human(feature)
                try:
                    result = graph.invoke(None, config)
                    report = _extract_report(result)
                    if _budget_exceeded():
                        report = _token_budget_error(feature, cost_tracker)
                        break
                except TokenBudgetExceeded:
                    report = _token_budget_error(feature, cost_tracker)
                    break
                except GraphInterrupt:
                    continue
            else:
                report = ReleaseReport(
                    feature=feature,
                    decision=ReleaseDecision.NO_GO,
                    needs_human_approval=True,
                    rationale="Подтверждение человека не получено (превышен лимит попыток).",
                )
            sp.set_attribute("qa_review.human_attempts", attempts)
        sp.set_attribute(
            "qa_review.decision", report.decision.value if report else "none"
        )
        sp.set_attribute("qa_review.supervisor_model", get_settings().model_senior)
        if report is not None:
            sp.set_attribute("qa_review.is_error", report.decision is ReleaseDecision.ERROR)
            sp.set_attribute("qa_review.needs_human_approval", report.needs_human_approval)
            sp.set_attribute("qa_review.num_risks", len(report.risks or []))
            sp.set_attribute("qa_review.num_blockers", len(report.blockers or []))
            cov = report.coverage
            if cov is not None:
                sp.set_attribute("qa_review.total_requirements", cov.total_requirements)
                sp.set_attribute("qa_review.weighted_coverage_pct", cov.weighted_coverage_pct)
                sp.set_attribute("qa_review.critical_coverage_pct", cov.critical_coverage_pct)
            td = report.test_design
            if td is not None:
                sp.set_attribute("qa_review.test_design_score", td.score)
            st = report.standards
            if st is not None:
                sp.set_attribute("qa_review.standards_compliance_pct", st.compliance_pct)
                sp.set_attribute("qa_review.blocking_violations", st.blocking_violations)
        else:
            sp.set_attribute("qa_review.is_error", True)
    return report or ReleaseReport(
        feature=feature, decision=ReleaseDecision.ERROR, rationale="Агент не вернул отчёт."
    )


def _parse_report_json(text: str) -> dict[str, Any] | None:
    """Извлекает JSON-объект ReleaseReport из произвольного текста LLM.

    Учитывает markdown-вставки ```json ... ``` и обрамляющий текст.
    """
    if not text:
        return None
    candidate = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", candidate, re.DOTALL)
    if fence:
        candidate = fence.group(1).strip()
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start == -1 or end == -1 or end < start:
        return None
    candidate = candidate[start : end + 1]
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _report_from_tool_calls(messages: object) -> ReleaseReport | None:
    """Ищет вызов submit_release_report и парсит его аргументы в ReleaseReport."""
    if not isinstance(messages, list):
        return None
    for msg in messages:
        if not isinstance(msg, AIMessage):
            continue
        for tc in msg.tool_calls or []:
            if tc.get("name") == "submit_release_report":
                coerced = _coerce_report(tc.get("args"))
                if coerced is not None:
                    return coerced
    return None


@traced("qa_review.extract_report")
def _extract_report(result: object) -> ReleaseReport:
    """Извлекает ReleaseReport из вывода графа (наиболее надёжным способом)."""
    if isinstance(result, ReleaseReport):
        return result
    if isinstance(result, dict):
        structured = result.get("structured_response")
        report = _coerce_report(structured)
        if report is not None:
            return report
    messages = (
        result.get("messages") if isinstance(result, dict) else None
    )
    if messages is None and hasattr(result, "messages"):
        messages = result.messages
    if not messages:
        return ReleaseReport(decision=ReleaseDecision.ERROR, rationale="Пустой ответ агента.")
    tool_report = _report_from_tool_calls(messages)
    if tool_report is not None:
        return tool_report
    last = messages[-1]
    if isinstance(last, ReleaseReport):
        return last
    if isinstance(last, AIMessage) and isinstance(last.content, ReleaseReport):
        return last.content
    coerced = _coerce_report(last)
    if coerced is not None:
        return coerced
    text = _ai_text(last)
    parsed = _parse_report_json(text)
    if parsed is not None:
        coerced = _coerce_report(parsed)
        if coerced is not None:
            return coerced
    return ReleaseReport(decision=ReleaseDecision.ERROR, rationale=str(text)[:500])


def _ai_text(message: object) -> str:
    """Извлекает текст из содержимого сообщения (строка или список блоков)."""
    content = message.content if isinstance(message, AIMessage) else message
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "\n".join(parts)
    return str(content)


@traced("qa_review.human_gate")
def _ask_human(feature: str) -> str:
    """Запрашивает решение человека (через stdin в интерактивном режиме)."""
    try:
        return input(f"[human-gate] Подтвердите релизное решение по «{feature}» (да/нет): ")
    except EOFError:
        return "нет"
