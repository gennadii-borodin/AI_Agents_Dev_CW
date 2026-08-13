"""Оркестрация QA-review: create_deep_agent (супервизор + 3 субагента) + граф.

Ветвления:
- branch 1 — невалидные/пустые входные данные → ранний выход с отчётом Error.
- branch 2 — QA-lead (LLM, senior) выносит решение Go / Go with risks / No-Go;
  для Go with risks / No-Go граф ставится на паузу через human-gate
  (interrupt_on на request_human_approval) и возобновляется через checkpointer.
"""

import json
import logging
import re
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from deepagents import (
    FilesystemPermission,
    GeneralPurposeSubagentProfile,
    HarnessProfile,
    create_deep_agent,
    register_harness_profile,
)
from deepagents.backends import FilesystemBackend
from deepagents.middleware import SummarizationMiddleware
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool, tool
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.errors import GraphInterrupt, GraphRecursionError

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
from qa_agent.llm.retry import LLMRetryExhausted
from qa_agent.llm.router import TaskTier, get_router
from qa_agent.models.report import (
    CoverageSummary,
    ReleaseDecision,
    ReleaseReport,
    StandardsSummary,
    TestDesignSummary,
)
from qa_agent.tools.agent_tools import AGENT_TOOLS
from qa_agent.tools.check_requirements_coverage import check_requirements_coverage
from qa_agent.tools.evaluate_quality_gate import evaluate_quality_gate
from qa_agent.tracing.spans import span, traced

logger = logging.getLogger(__name__)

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


# Рационализация fallback-отчёта об ошибке «пустой ответ агента». Используется,
# чтобы отличить реально извлечённый отчёт от сгенерированного драйвером заглушки.
EMPTY_REPORT_RATIONALE = "Пустой ответ агента."

# Имена субагентов — для захвата их детальных выводов из потока сообщений графа.
SUBAGENT_NAMES = [s["name"] for s in build_subagents()]


def _compute_coverage_summary() -> CoverageSummary | None:
    """Детерминированное заполнение coverage из инструмента покрытия (без LLM)."""
    try:
        result = check_requirements_coverage()
    except Exception:  # noqa: BLE001 — БД недоступна/пуста: оставляем None
        return None
    return CoverageSummary(
        total_requirements=result.total_requirements,
        covered_requirements=result.covered_requirements,
        weighted_coverage_pct=result.weighted_coverage_pct,
        critical_coverage_pct=result.critical_coverage_pct,
        uncovered_or_risky=[f"{g.requirement_id}: {g.kind}" for g in result.gaps],
    )


def _compute_test_design_summary() -> TestDesignSummary | None:
    """Детерминированное заполнение test_design из quality-gate (без LLM)."""
    try:
        result = evaluate_quality_gate()
    except Exception:  # noqa: BLE001
        return None
    score = round(result.passed / result.evaluated * 100, 1) if result.evaluated else 0.0
    return TestDesignSummary(
        score=score,
        missing_negative=0,
        missing_boundary=0,
        weak_cases=[c.test_case_id for c in result.checks],
    )


def _is_default_llm_report(report: ReleaseReport | None) -> bool:
    """True, если LLM вернул пустой/дефолтный отчёт (без реального содержания).

    Такое происходит, когда супервизор вызывает ``submit_release_report`` с
    пустыми аргументами: pydantic заполняет поля значениями по умолчанию
    (``decision=ERROR``, ``rationale=""``). Такой отчёт не несёт данных и
    должен трактоваться как «нет данных от агента», а не как осмысленное
    решение — иначе итоговый отчёт выглядит «пустым».
    """
    if report is None:
        return True
    if report.decision is not ReleaseDecision.ERROR:
        return False
    if report.rationale and report.rationale.strip():
        return False
    if report.risks or report.blockers:
        return False
    if report.standards and (
        report.standards.violations or report.standards.compliance_pct
    ):
        return False
    return True


def _assemble_release_report(
    feature: str,
    llm_report: ReleaseReport | None,
    llm_provided: bool,
) -> ReleaseReport:
    """Собирает итоговый отчёт: числовые поля — детерминированно, качественные — от LLM.

    Супервизор ненадёжно транскрибирует выводы субагентов во вложенную схему
    ReleaseReport, поэтому coverage/test_design вычисляются напрямую из
    детерминированных инструментов. Качественная часть (decision/risks/rationale)
    берётся из отчёта LLM, если он реально вернул его; иначе выводится
    провизиональное решение по детерминированным метрикам.
    """
    coverage = _compute_coverage_summary()
    test_design = _compute_test_design_summary()
    base = llm_report if llm_provided else None

    cov_final = coverage or (base.coverage if base else CoverageSummary())
    td_final = test_design or (base.test_design if base else TestDesignSummary())

    if base is not None and base.decision is not ReleaseDecision.ERROR:
        decision = base.decision
        rationale = base.rationale
        risks = base.risks
        blockers = base.blockers
        needs = base.needs_human_approval
        standards = base.standards
    else:
        # LLM не вернул реального отчёта (пустой ответ / сбой агента) —
        # сохраняем ERROR, не подменяя провизиональным решением, чтобы
        # не скрывать реальный сбой супервизора.
        decision = ReleaseDecision.ERROR
        rationale = (base.rationale if base else EMPTY_REPORT_RATIONALE)
        risks = []
        blockers = []
        needs = True
        standards = StandardsSummary()

    feature_out = feature or (base.feature if base else "")
    return ReleaseReport(
        feature=feature_out,
        decision=decision,
        coverage=cov_final,
        test_design=td_final,
        standards=standards,
        risks=risks,
        blockers=blockers,
        rationale=rationale,
        needs_human_approval=needs,
    )


def _collect_subagent_outputs(messages: list[Any], names: list[str]) -> dict[str, str]:
    """Извлекает финальные текстовые выводы субагентов из потока сообщений графа.

    Субагенты (coverage_analyst/test_design_analyst/standards_analyst) помечают
    свои сообщения полем ``name``; берём последнее непустое сообщение каждого.
    """
    outputs: dict[str, str] = {}
    for message in reversed(messages):
        name = getattr(message, "name", None)
        if name in names and name not in outputs:
            content = getattr(message, "content", None)
            text = _ai_text(message) if isinstance(content, (str, list)) else ""
            if text.strip():
                outputs[name] = text
    return outputs


def _db_dsn() -> str | None:
    """Возвращает DSN для checkpointer или None, если БД недоступна."""
    try:
        return get_settings().database_url.replace("+psycopg", "")
    except Exception:  # noqa: BLE001
        return None


@contextmanager
def open_checkpointer() -> Iterator[Any]:
    """Открывает PostgresSaver (с serde для ReleaseReport) как context manager.

    При недоступности БД (нет DSN или ошибка подключения/setup) yield'ит None,
    логируя предупреждение. Соединение закрывается при выходе из блока.
    Используется командами инспекции чекпоинтов CLI.
    """
    dsn = _db_dsn()
    if dsn is None:
        yield None
        return
    try:
        from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
        from psycopg import Connection
        from psycopg.rows import dict_row

        serde = JsonPlusSerializer(
            allowed_msgpack_modules={
                ("qa_agent.models.report", "ReleaseReport"),
                ("qa_agent.models.report", "ReleaseDecision"),
            }
        )
        conn = Connection.connect(
            dsn, autocommit=True, prepare_threshold=0, row_factory=dict_row
        )
    except Exception:  # noqa: BLE001 — БД недоступна
        logger.warning(
            "Checkpointer (Postgres) недоступен, инспекция чекпоинтов невозможна."
        )
        yield None
        return
    try:
        saver = PostgresSaver(conn, serde=serde)
        saver.setup()
        yield saver
    finally:
        conn.close()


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
    # Корень бэкенда — PROJECT_ROOT (а не plan/), чтобы навыки
    # (src/qa_agent/skills) и память (src/qa_agent/AGENTS.md) резолвились и для
    # супервизора, и для субагентов (SkillsMiddleware/MemoryMiddleware грузят их
    # через тот же backend: суженный корень plan/ ломал загрузку →
    # «Cannot load skills ... path_not_found»). Доступ агента к исходному коду
    # перекрыт правилами ниже: главная причина роста токенов ~1M в трейсе —
    # чтение models/*.py, db/*.py через ls/read_file/grep субагентами.
    backend = FilesystemBackend(root_dir=PROJECT_ROOT)
    # P1: запретить агенту и субагентам читать/писать исходный код проекта (/src),
    # зависимости (.venv) и тесты (tests) — это предотвращает «исследование»
    # исходников (причина роста токенов). Правила не затрагивают загрузку навыков
    # и памяти (они читаются middleware напрямую через backend, минуя проверки
    # FilesystemMiddleware).
    fs_permissions = [
        # P1: запретить агенту и субагентам читать/писать исходный КОД проекта
        # (*.py в /src), зависимости (.venv) и тесты (tests) — это предотвращает
        # «исследование» исходников (причина роста токенов ~1M). Навыки
        # (src/qa_agent/skills/**) и память (src/qa_agent/AGENTS.md) — это файлы
        # .md, они НЕ попадают под шаблон *.py и остаются доступными для
        # SkillsMiddleware/MemoryMiddleware (иначе ломается загрузка навыков,
        # см. регрессию fab236f).
        FilesystemPermission(
            operations=["read", "write"],
            paths=["/src/**/*.py", "/.venv/**", "/tests/**"],
            mode="deny",
        ),
    ]
    # P3: саммаризация истории при росте контекста, чтобы prompt-токены
    # не росли монотонно на каждом шаге (главная причина TokenBudgetExceeded).
    settings = get_settings()
    summarizer = SummarizationMiddleware(
        model=router.chat_model(TaskTier.JUNIOR),
        backend=backend,
        trigger=("tokens", settings.summarization_trigger_tokens),
        keep=("messages", settings.summarization_keep_messages),
    )
    return create_deep_agent(
        model=supervisor_model,
        tools=[*AGENT_TOOLS, request_human_approval, submit_release_report],
        system_prompt=SUPERVISOR_SYSTEM_PROMPT,
        subagents=build_subagents(),
        skills=["src/qa_agent/skills"],
        memory=["src/qa_agent/AGENTS.md"],
        backend=backend,
        permissions=fs_permissions,
        interrupt_on={"request_human_approval": True},
        middleware=[summarizer],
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
    thread_id: str | None = None,
    resume: bool = False,
    human_decision: str | None = None,
    subagent_outputs: dict[str, str] | None = None,
) -> ReleaseReport:
    """Запускает полный QA-review фичи и возвращает release quality report.

    Branch 1 — пустые/невалидные данные → отчёт Error без вызова LLM.
    Branch 2 — решение QA-lead; при Go with risks / No-Go граф приостанавливается
    для подтверждения человека и возобновляется (если доступен checkpointer).

    Args:
        feature: имя фичи.
        cost_tracker: опциональный трекер стоимости LLM-вызовов; если задан,
            к графу подключается CostTrackingCallback.
        thread_id: идентификатор прогона (checkpoint thread). По умолчанию
            генерируется уникальным (``<feature>:<rand>``), чтобы повторный запуск
            не продолжал старый thread. Можно передать явно для возобновления.
        resume: если True — продолжить прерванный прогон из чекпоинта (inputs=None),
            не отправляя исходное сообщение заново.
        human_decision: принудительный ответ human-gate (``"да"``/``"нет"``);
            если задан, stdin не используется.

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
    effective_thread_id = thread_id or f"{feature}:{uuid.uuid4().hex[:8]}"
    config: Any = {"configurable": {"thread_id": effective_thread_id}}
    config["recursion_limit"] = get_settings().recursion_limit
    if cost_tracker is not None:
        config["callbacks"] = [CostTrackingCallback(cost_tracker)]

    def _execute(checkpointer_available: bool, saver: Any = None) -> ReleaseReport:
        """Строит граф (с опц. checkpointer) и запускает прогон.

        Заполняет ``subagent_outputs`` детальными выводами субагентов, если
        передан внешний dict (out-параметр для CLI).
        """
        built = (
            create_review_graph(feature, checkpointer=saver)
            if saver is not None
            else create_review_graph(feature)
        )
        report, subs = _run_graph(
            built,
            inputs,
            config,
            feature,
            cost_tracker=cost_tracker,
            checkpointer_available=checkpointer_available,
            resume=resume,
            human_decision=human_decision,
        )
        if subagent_outputs is not None:
            subagent_outputs.update(subs)
        return report

    if dsn is None:
        return _execute(checkpointer_available=False)

    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
    from psycopg import Connection
    from psycopg.rows import dict_row

    serde = JsonPlusSerializer(
        allowed_msgpack_modules={
            ("qa_agent.models.report", "ReleaseReport"),
            ("qa_agent.models.report", "ReleaseDecision"),
        }
    )
    try:
        with Connection.connect(
            dsn, autocommit=True, prepare_threshold=0, row_factory=dict_row
        ) as conn:
            saver = PostgresSaver(conn, serde=serde)
            saver.setup()
            return _execute(checkpointer_available=True, saver=saver)
    except Exception:  # noqa: BLE001 — БД недоступна: фолбэк на in-memory
        logger.warning(
            "Checkpointer (Postgres) недоступен, прогон без сохранения состояния; "
            "human-gate не сможет возобновиться между процессами."
        )
        return _execute(checkpointer_available=False)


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


def _recursion_limit_error(feature: str, limit: int) -> ReleaseReport:
    """Формирует отчёт об ошибке при исчерпании лимита шагов графа."""
    return ReleaseReport(
        feature=feature,
        decision=ReleaseDecision.ERROR,
        rationale=(
            f"Превышен лимит шагов графа (recursion_limit={limit}). "
            "Возможно зацикливание супервизора или субагентов."
        ),
    )


def _llm_unavailable_error(feature: str, exc: LLMRetryExhausted) -> ReleaseReport:
    """Отчёт об ошибке, когда LLM недоступен после всех попыток и fallback."""
    return ReleaseReport(
        feature=feature,
        decision=ReleaseDecision.ERROR,
        rationale=(
            "LLM недоступен: исчерпаны попытки основной модели и fallback "
            f"(временные сбои API, напр. 429 RateLimit). Попыток: {exc.attempts}. "
            "Проверьте лимиты/квоту RouterAI и доступность модели. "
            "Числовые метрики (coverage/test_design) заполнены детерминированным слоем."
        ),
    )


def _stream_report_messages(chunk: Any) -> list[Any] | None:
    """Извлекает список сообщений из чанка graph.stream (с учётом subgraphs).

    LangGraph в режиме updates (stream_mode по умолчанию) отдаёт чанки,
    ключами которых являются имена узлов графа (``model``, ``tools``,
    ``SkillsMiddleware.before_agent`` и т.п.), а поле ``values`` отсутствует.
    Поэтому собираем сообщения как из ``values.messages`` (если есть), так и
    из node-обновлений вида ``{"messages": [...]}``. Без этого сбор сообщений
    давал пустой список и отчёт превращался в «Пустой ответ агента».
    """
    data = chunk[1] if isinstance(chunk, tuple) and len(chunk) == 2 else chunk
    if not isinstance(data, dict):
        return None
    messages: list[Any] = []
    values = data.get("values")
    if isinstance(values, dict) and isinstance(values.get("messages"), list):
        messages.extend(values["messages"])
    for key, node_update in data.items():
        if key == "values":
            continue
        if isinstance(node_update, dict) and isinstance(
            node_update.get("messages"), list
        ):
            messages.extend(node_update["messages"])
    return messages or None


def _is_root_chunk(chunk: Any) -> bool:
    """Чанк корневого графа (namespace пустой/None) либо чанк без namespace."""
    if isinstance(chunk, tuple) and len(chunk) == 2:
        return chunk[0] in (None, ())
    return True


def _has_message(msgs: list[Any], message: Any) -> bool:
    """True, если сообщение уже есть в списке (по id, иначе по identity)."""
    mid = getattr(message, "id", None)
    if mid is not None:
        return any(getattr(m, "id", None) == mid for m in msgs)
    return message in msgs


def _collect_stream_messages(chunk: Any, root: list[Any], any_msgs: list[Any]) -> None:
    """Сохраняет сообщения из чанка, отдавая приоритет корневому графу.

    В режиме updates каждый чанк несёт только НОВЫЕ сообщения (дельту), поэтому
    накапливаем их через добавление (с дедупом по id), а не замену. Замена
    (``any_msgs[:] = messages``) ломала захват: при возобновлении после human-gate
    (GraphInterrupt → повторный stream) список перезатирался и вызов
    ``submit_release_report`` из до-interrupt-фазы терялся → отчёт становился
    «Пустой ответ агента»/Error.
    """
    messages = _stream_report_messages(chunk)
    if not messages:
        return
    for m in messages:
        if not _has_message(any_msgs, m):
            any_msgs.append(m)
    if _is_root_chunk(chunk):
        for m in messages:
            if not _has_message(root, m):
                root.append(m)


def _final_state_messages(graph: Any, config: Any) -> list[Any]:
    """Возвращает полный список сообщений из финального состояния графа.

    Это более надёжный источник, чем сбор дельт из ``graph.stream``:
    ``DeepAgentState.messages`` использует ``DeltaChannel`` (хранит дельты,
    снапшотится раз в N сообщений), а ``stream_mode="updates"`` + ``subgraphs``
    отдают только новые сообщения. Из-за этого вызов ``submit_release_report``
    (часто после human-gate/resume) может не попасть в собранный список, и
    отчёт превращается в «Пустой ответ агента». Финальное состояние графа
    содержит все сообщения, поэтому берём их оттуда в приоритете.
    """
    try:
        state = graph.get_state(config)
    except Exception:  # noqa: BLE001 — get_state не должен ронять извлечение отчёта
        return []
    values = getattr(state, "values", None)
    msgs = values.get("messages") if isinstance(values, dict) else None
    return msgs if isinstance(msgs, list) else []


def _set_run_attributes(sp: Any, report: ReleaseReport | None, feature: str) -> None:
    """Проставляет span-атрибуты по итоговому отчёту."""
    sp.set_attribute("qa_review.decision", report.decision.value if report else "none")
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


def _run_graph(
    graph: Any,
    inputs: Any,
    config: Any,
    feature: str,
    cost_tracker: Any = None,
    checkpointer_available: bool = True,
    resume: bool = False,
    human_decision: str | None = None,
) -> ReleaseReport:
    """Выполняет граф в потоковом режиме с ранней остановкой по бюджету токенов.

    Callback (CostTrackingCallback.on_llm_end) больше не бросает исключение —
    LangChain глушит исключения из колбэков и лишь засоряет консоль
    («Error in ... callback»), не останавливая прогон. Вместо этого драйвер
    сам итерирует graph.stream и прерывает итерацию, как только
    CostTracker.is_exceeded(). Это останавливает прогон сразу на следующем шаге
    после превышения бюджета — без лишних LLM-вызовов.
    """
    report: ReleaseReport | None = None
    messages: list[Any] = []
    any_msgs: list[Any] = []

    def _exceeded() -> bool:
        return cost_tracker is not None and cost_tracker.is_exceeded()

    def _stream(state_inputs: Any) -> list[Any]:
        root: list[Any] = []
        for chunk in graph.stream(state_inputs, config, subgraphs=True):
            _collect_stream_messages(chunk, root, any_msgs)
            if _exceeded():
                # Бюджет мог быть превышен внутри LLM-вызова (колбэк бросает
                # TokenBudgetExceeded), но здесь — гарантированная остановка прогона
                # на границе шага даже если колбэк по какой-то причине не сработал.
                # Бросаем обычное исключение (не GeneratorExit), чтобы graph.stream
                # корректно развернулся и оно дошло до _run_graph.
                raise TokenBudgetExceeded("Превышен бюджет токенов прогона.")
        return root or any_msgs

    subagent_outputs: dict[str, str] = {}
    with span("qa_review.run_graph", {"qa_review.feature": feature}) as sp:
        if _exceeded():
            report = _token_budget_error(feature, cost_tracker)
            _set_run_attributes(sp, report, feature)
            return report, subagent_outputs
        try:
            try:
                messages = _stream(None if resume else inputs)
            except GraphInterrupt:
                if not checkpointer_available:
                    report = ReleaseReport(
                        feature=feature,
                        decision=ReleaseDecision.NO_GO,
                        needs_human_approval=True,
                        rationale=(
                            "Подтверждение человека недоступно: checkpointer (БД) "
                            "офлайн, возобновление прогона невозможно."
                        ),
                    )
                    _set_run_attributes(sp, report, feature)
                    return report, subagent_outputs
                attempts = 0
                for _ in range(3):
                    attempts += 1
                    _ask_human(feature, human_decision)
                    try:
                        messages = _stream(None)
                    except GraphInterrupt:
                        continue
                    break
                else:
                    report = ReleaseReport(
                        feature=feature,
                        decision=ReleaseDecision.NO_GO,
                        needs_human_approval=True,
                        rationale=(
                            "Подтверждение человека не получено (превышен лимит попыток)."
                        ),
                    )
                    sp.set_attribute("qa_review.human_attempts", attempts)
                    _set_run_attributes(sp, report, feature)
                    return report, subagent_outputs
            # Успешное завершение (после старта или после human-gate).
            if _exceeded():
                report = _token_budget_error(feature, cost_tracker)
            else:
                # Приоритет — полный список сообщений из финального состояния
                # графа (get_state), а не дельты из stream: с DeltaChannel вызов
                # submit_release_report после human-gate/resume может не попасть
                # в собранный поток, давая «Пустой ответ агента». Если финальное
                # состояние недоступно — фолбэк на собранные из stream сообщения.
                final_messages = _final_state_messages(graph, config)
                report_source = final_messages or messages
                report = _extract_report({"messages": report_source})
                if _exceeded():
                    report = _token_budget_error(feature, cost_tracker)
                else:
                    # Детерминированная сборка числовых полей из инструментов
                    # (coverage/test_design): супервизор ненадёжно транскрибирует
                    # выводы субагентов во вложенную схему ReleaseReport.
                    llm_provided = (
                        report is not None
                        and not _is_default_llm_report(report)
                    )
                    report = _assemble_release_report(feature, report, llm_provided)
                    # Выводы субагентов берём из `any_msgs` (собранных из
                    # graph.stream с subgraphs=True), а НЕ из финального состояния
                    # корневого графа: субагенты исполняются как subgraphs через
                    # инструмент `task`, и их сообщения с полем `name` не попадают
                    # в `messages` корневого состояния.
                    subagent_outputs.update(
                        _collect_subagent_outputs(any_msgs or report_source, SUBAGENT_NAMES)
                    )
        except TokenBudgetExceeded:
            report = _token_budget_error(feature, cost_tracker)
        except GraphRecursionError:
            sp.set_attribute("qa_review.recursion_limit_hit", True)
            report = _recursion_limit_error(feature, get_settings().recursion_limit)
        except LLMRetryExhausted as exc:
            # Исчерпаны попытки основной модели и fallback — завершаем корректно,
            # без raw traceback: детерминированные поля заполнятся драйвером.
            sp.set_attribute("qa_review.llm_unavailable", True)
            report = _llm_unavailable_error(feature, exc)
        except Exception:  # noqa: BLE001 — бюджет может превыситься внутри графа
            if _exceeded():
                report = _token_budget_error(feature, cost_tracker)
            else:
                raise
        _set_run_attributes(sp, report, feature)
    return report or ReleaseReport(
        feature=feature, decision=ReleaseDecision.ERROR, rationale="Агент не вернул отчёт."
    ), subagent_outputs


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
def _ask_human(feature: str, decision: str | None = None) -> str:
    """Запрашивает решение человека (через stdin в интерактивном режиме).

    Если ``decision`` задан (``"да"``/``"нет"``), stdin не используется — значение
    возвращается напрямую (используется флагами --approve/--reject/--no-input).
    """
    if decision is not None:
        return decision
    try:
        return input(f"[human-gate] Подтвердите релизное решение по «{feature}» (да/нет): ")
    except EOFError:
        return "нет"
