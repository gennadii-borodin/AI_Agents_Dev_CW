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
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import StructuredTool, tool
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.errors import GraphInterrupt

from qa_agent.agents import SUPERVISOR_SYSTEM_PROMPT, build_subagents
from qa_agent.config import PROJECT_ROOT, get_settings
from qa_agent.db.repository import fetch_requirements
from qa_agent.db.schema import get_engine
from qa_agent.evaluation.metrics import CostTracker, CostTrackingCallback
from qa_agent.llm.router import TaskTier, get_router
from qa_agent.models.report import (
    ReleaseDecision,
    ReleaseReport,
    ReviewResult,
    SubagentReport,
    subagent_title,
)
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
    """Branch 1: ранний выход при отсутствии/пустоте входных данных."""
    try:
        engine = get_engine()
        requirements = fetch_requirements(engine)
    except Exception as exc:  # noqa: BLE001
        return ReleaseReport(
            feature=feature,
            decision=ReleaseDecision.ERROR,
            rationale=f"Не удалось прочитать входные данные: {exc}",
        )
    if not requirements:
        return ReleaseReport(
            feature=feature,
            decision=ReleaseDecision.ERROR,
            rationale="База пуста: нет требований для анализа.",
        )
    return None


@traced("qa_review.run_review")
def run_review(
    feature: str,
    cost_tracker: CostTracker | None = None,
) -> ReviewResult:
    """Запускает полный QA-review фичи и возвращает результат review.

    Branch 1 — пустые/невалидные данные → отчёт Error без вызова LLM.
    Branch 2 — решение QA-lead; при Go with risks / No-Go граф приостанавливается
    для подтверждения человека и возобновляется.

    Args:
        feature: имя фичи.
        cost_tracker: опциональный трекер стоимости LLM-вызовов; если задан,
            к графу подключается CostTrackingCallback.

    Returns:
        ReviewResult с итоговым отчётом (report) и детальными отчётами
        субагентов (subagent_reports).
    """
    early = _validate_inputs(feature)
    if early is not None:
        return ReviewResult(report=early)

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
        report, subagent_reports = _run_graph(graph, inputs, config, feature)
        return ReviewResult(report=report, subagent_reports=subagent_reports)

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
        report, subagent_reports = _run_graph(graph, inputs, config, feature)
        return ReviewResult(report=report, subagent_reports=subagent_reports)


def _extract_subagent_reports(result: object) -> list[SubagentReport]:
    """Извлекает детальные отчёты субагентов из результатов графа.

    Каждый вызов субагента через инструмент ``task`` оставляет в истории
    AIMessage с tool_call (name=task, args.subagent_type) и соответствующий
    ToolMessage (tool_call_id совпадает), содержащий текстовый отчёт субагента.
    """
    messages = (
        result.get("messages") if isinstance(result, dict) else None
    )
    if messages is None and hasattr(result, "messages"):
        messages = result.messages
    if not isinstance(messages, list):
        return []
    type_by_id: dict[str, str] = {}
    for msg in messages:
        if not isinstance(msg, AIMessage):
            continue
        for tc in msg.tool_calls or []:
            if tc.get("name") == "task":
                subagent_type = (tc.get("args") or {}).get("subagent_type")
                call_id = tc.get("id")
                if subagent_type and call_id:
                    type_by_id[call_id] = subagent_type
    reports_by_name: dict[str, SubagentReport] = {}
    for msg in messages:
        if not isinstance(msg, ToolMessage):
            continue
        tool_call_id = msg.tool_call_id
        if not tool_call_id:
            continue
        name = type_by_id.get(tool_call_id)
        if name is None:
            continue
        content = msg.content if isinstance(msg.content, str) else str(msg.content)
        reports_by_name[name] = SubagentReport(
            name=name, title=subagent_title(name), content=content
        )
    return list(reports_by_name.values())


def _run_graph(
    graph: Any, inputs: Any, config: Any, feature: str
) -> tuple[ReleaseReport, list[SubagentReport]]:
    """Выполняет граф с обработкой human-gate (GraphInterrupt)."""
    report: ReleaseReport | None = None
    result: object | None = None
    with span("qa_review.run_graph", {"qa_review.feature": feature}) as sp:
        try:
            result = graph.invoke(inputs, config)
            report = _extract_report(result)
        except GraphInterrupt:
            attempts = 0
            for _ in range(3):
                attempts += 1
                _ask_human(feature)
                try:
                    result = graph.invoke(None, config)
                    report = _extract_report(result)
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
        subagent_reports = (
            _extract_subagent_reports(result) if result is not None else []
        )
        sp.set_attribute("qa_review.num_subagent_reports", len(subagent_reports))
    return (
        report
        or ReleaseReport(
            feature=feature, decision=ReleaseDecision.ERROR, rationale="Агент не вернул отчёт."
        ),
        subagent_reports,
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
