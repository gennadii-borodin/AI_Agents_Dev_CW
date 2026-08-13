"""CLI QA Review Agent (Typer)."""

import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import typer

from qa_agent import __version__

app = typer.Typer(
    name="qa_agent",
    help="QA Review Agent — комплексный QA-review фичи перед релизом.",
    no_args_is_help=True,
)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"qa_agent {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(None, "--version", "-v", callback=_version_callback),
) -> None:
    """Корневая команда."""


@app.command()
def init_db(
    url: str | None = typer.Option(None, "--url", help="PostgreSQL DSN"),
) -> None:
    """Создать схему БД (таблицы и векторные индексы)."""
    from qa_agent.db.schema import init_schema

    init_schema(url=url)


@app.command()
def seed(
    requirements: str | None = typer.Option(None, help="Путь к requirements.csv"),
    test_cases: str | None = typer.Option(None, help="Путь к test_cases.csv"),
    standards: str | None = typer.Option(None, help="Путь к qa_standarts.md"),
    url: str | None = typer.Option(None, "--url", help="PostgreSQL DSN"),
) -> None:
    """Загрузить входные данные и сидировать БД."""
    from qa_agent.data.seed import seed_all
    from qa_agent.tracing import setup_tracing

    setup_tracing()

    seed_all(
        requirements_path=requirements,
        test_cases_path=test_cases,
        standards_path=standards,
        url=url,
    )


@app.command()
def review(
    feature: str = typer.Argument(..., help="Имя фичи для релизного отчёта"),
    output: str | None = typer.Option(None, help="Каталог для отчётов. По умолчанию создаётся подкаталог run_<feature>_<id> внутри reports_dir"),
    no_cost: bool = typer.Option(False, "--no-cost", help="Не считать стоимость LLM-вызовов"),
    init_db: bool = typer.Option(
        False, "--init-db", help="Создать схему БД перед прогоном, если её нет"
    ),
    yes: bool = typer.Option(
        False, "--yes", "-y", help="Не спрашивать, автоматически инициализировать БД"
    ),
    no_input: bool = typer.Option(
        False,
        "--no-input",
        help="Неинтерактивный режим: без БД/подтверждения человека завершить с ошибкой",
    ),
    approve: bool = typer.Option(
        False, "--approve", help="Автоматически подтвердить human-gate (ответ «да»)"
    ),
    reject: bool = typer.Option(
        False, "--reject", help="Автоматически отклонить human-gate (ответ «нет»)"
    ),
) -> None:
    """Запустить полный QA-review и сформировать release quality report."""
    from qa_agent.config import get_settings
    from qa_agent.evaluation.metrics import CostTracker
    from qa_agent.graph.review_graph import run_review
    from qa_agent.reporting import _slug, write_report, write_subagent_reports
    from qa_agent.tracing import setup_tracing
    from qa_agent.tracing.session import session_scope

    human_decision = _resolve_human_decision(approve=approve, reject=reject, no_input=no_input)
    setup_tracing()
    _preflight_db(init_db=init_db, yes=yes, no_input=no_input)

    thread_id = f"{feature}:{uuid.uuid4().hex[:8]}"
    run_dir = Path(output) if output else get_settings().reports_dir / f"run_{_slug(thread_id)}"
    tracker = None if no_cost else CostTracker()
    subagent_outputs: dict[str, str] = {}
    with session_scope(thread_id) as session_id:
        report = run_review(
            feature=feature,
            cost_tracker=tracker,
            thread_id=thread_id,
            human_decision=human_decision,
            subagent_outputs=subagent_outputs,
        )
    json_path, md_path = write_report(
        report, output_dir=run_dir, session_id=session_id
    )
    subagent_paths = write_subagent_reports(
        feature, session_id, subagent_outputs, output_dir=run_dir
    )

    typer.echo(f"thread_id прогона: {thread_id}")
    typer.echo(f"Решение: {report.decision.value}")
    typer.echo(f"Отчёт (JSON): {json_path}")
    typer.echo(f"Отчёт (MD):   {md_path}")
    for sub_path in subagent_paths:
        typer.echo(f"Отчёт субагента: {sub_path}")
    if tracker is not None:
        cost = tracker.snapshot()
        typer.echo(
            f"Метрики: вызовов={cost.calls}, токенов={cost.total_tokens}, "
            f"стоимость~${cost.cost_usd:.4f}"
        )


@app.command()
def resume(
    thread_id: str = typer.Argument(
        ..., help="thread_id прерванного прогона (из вывода `qa_agent review`)"
    ),
    output: str | None = typer.Option(None, help="Каталог для отчётов. По умолчанию создаётся подкаталог run_<feature>_<id> внутри reports_dir"),
    no_cost: bool = typer.Option(False, "--no-cost", help="Не считать стоимость LLM-вызовов"),
    init_db: bool = typer.Option(
        False, "--init-db", help="Создать схему БД перед прогоном, если её нет"
    ),
    yes: bool = typer.Option(
        False, "--yes", "-y", help="Не спрашивать, автоматически инициализировать БД"
    ),
    no_input: bool = typer.Option(
        False,
        "--no-input",
        help="Неинтерактивный режим: без БД/подтверждения человека завершить с ошибкой",
    ),
    approve: bool = typer.Option(
        False, "--approve", help="Автоматически подтвердить human-gate (ответ «да»)"
    ),
    reject: bool = typer.Option(
        False, "--reject", help="Автоматически отклонить human-gate (ответ «нет»)"
    ),
) -> None:
    """Продолжить прерванный прогон из чекпоинта (human-gate) по thread_id."""
    from qa_agent.config import get_settings
    from qa_agent.evaluation.metrics import CostTracker
    from qa_agent.graph.review_graph import run_review
    from qa_agent.reporting import _slug, write_report, write_subagent_reports
    from qa_agent.tracing import setup_tracing
    from qa_agent.tracing.session import session_scope

    human_decision = _resolve_human_decision(approve=approve, reject=reject, no_input=no_input)
    feature = thread_id.split(":", 1)[0]
    setup_tracing()
    _preflight_db(init_db=init_db, yes=yes, no_input=no_input)

    run_dir = Path(output) if output else get_settings().reports_dir / f"run_{_slug(thread_id)}"
    tracker = None if no_cost else CostTracker()
    subagent_outputs: dict[str, str] = {}
    with session_scope(thread_id) as session_id:
        report = run_review(
            feature=feature,
            cost_tracker=tracker,
            thread_id=thread_id,
            resume=True,
            human_decision=human_decision,
            subagent_outputs=subagent_outputs,
        )
    json_path, md_path = write_report(
        report, output_dir=run_dir, session_id=session_id
    )
    subagent_paths = write_subagent_reports(
        feature, session_id, subagent_outputs, output_dir=run_dir
    )

    typer.echo(f"Продолжение прогона thread_id={thread_id}")
    typer.echo(f"Решение: {report.decision.value}")
    typer.echo(f"Отчёт (JSON): {json_path}")
    typer.echo(f"Отчёт (MD):   {md_path}")
    for sub_path in subagent_paths:
        typer.echo(f"Отчёт субагента: {sub_path}")
    if tracker is not None:
        cost = tracker.snapshot()
        typer.echo(
            f"Метрики: вызовов={cost.calls}, токенов={cost.total_tokens}, "
            f"стоимость~${cost.cost_usd:.4f}"
        )


def _resolve_human_decision(
    *, approve: bool, reject: bool, no_input: bool
) -> str | None:
    """Сводит флаги human-gate к принудительному ответу или интерактивному режиму.

    --approve → «да», --reject → «нет». Если ни то ни другое, но --no-input —
    возвращает «нет» (неинтерактивный режим без подтверждения). Иначе None
    (интерактивный ввод через stdin).
    """
    if approve:
        return "да"
    if reject:
        return "нет"
    if no_input:
        return "нет"
    return None


def _preflight_db(*, init_db: bool, yes: bool, no_input: bool) -> None:
    """Префлайт: проверяет готовность БД и при необходимости инициализирует её.

    Не запускает агента, если БД недоступна/не инициализирована и пользователь
    не согласился на авто-инит (безопасно для неинтерактивных сред).
    """
    from qa_agent.data.seed import seed_all
    from qa_agent.db.repository import DataState, check_data_availability
    from qa_agent.db.schema import get_engine, init_schema

    try:
        engine = get_engine()
        state = check_data_availability(engine)
    except Exception:  # noqa: BLE001 — любая ошибка подключения трактуется как недоступность
        state = DataState.UNAVAILABLE

    if state is DataState.READY:
        return

    labels = {
        DataState.SCHEMA_MISSING: "База не инициализирована (нет таблиц).",
        DataState.EMPTY: "База пуста (нет требований).",
        DataState.UNAVAILABLE: "БД недоступна.",
    }
    typer.echo(f"[preflight] {labels.get(state, 'Состояние БД неизвестно.')}")

    should_init = init_db or yes
    if not should_init and not no_input and sys.stdin.isatty():
        should_init = typer.confirm(
            "Создать схему БД (init-db) и выполнить seed сейчас?"
        )
    if not should_init:
        typer.echo(
            "Прогон отменён. Подготовьте БД командами:\n"
            "  qa_agent init-db\n  qa_agent seed",
            err=True,
        )
        raise typer.Exit(code=2)

    typer.echo("[preflight] Создание схемы БД (init-db)...")
    init_schema()
    typer.echo("[preflight] Наполнение БД (seed)...")
    try:
        seed_all()
    except Exception as exc:  # noqa: BLE001 — seed не критичен для продолжения
        typer.echo(f"[preflight] Seed не выполнен: {exc}.", err=True)


threads_app = typer.Typer(help="Инспекция чекпоинтов (сохранённых прогонов).")
app.add_typer(threads_app, name="threads")


@dataclass
class _ThreadInfo:
    """Сводка по одному сохранённому прогону (thread)."""

    steps: int = 0
    updated: str | None = None


@threads_app.command("list")
def threads_list() -> None:
    """Показать все сохранённые прогоны (thread_id, число шагов, время обновления)."""
    from qa_agent.graph.review_graph import open_checkpointer

    with open_checkpointer() as saver:
        if saver is None:
            typer.echo("Checkpointer недоступен (БД офлайн или не настроена).", err=True)
            raise typer.Exit(code=1)
        threads: dict[str, _ThreadInfo] = {}
        for t in saver.list(None):
            tid = t.config["configurable"]["thread_id"]
            ts = t.checkpoint.get("ts")
            info = threads.setdefault(tid, _ThreadInfo())
            info.steps += 1
            if ts and (info.updated is None or ts > info.updated):
                info.updated = ts
        if not threads:
            typer.echo("Нет сохранённых прогонов (чекпоинтов).")
            return
        for tid, info in threads.items():
            typer.echo(f"{tid}\tшагов={info.steps}\tобновлён={info.updated}")


@threads_app.command("show")
def threads_show(
    thread_id: str = typer.Argument(..., help="thread_id прогона для просмотра"),
) -> None:
    """Показать детали прогона по thread_id (последний чекпоинт)."""
    from qa_agent.graph.review_graph import open_checkpointer

    with open_checkpointer() as saver:
        if saver is None:
            typer.echo("Checkpointer недоступен (БД офлайн или не настроена).", err=True)
            raise typer.Exit(code=1)
        tuples = list(saver.list({"configurable": {"thread_id": thread_id}}))
        if not tuples:
            typer.echo(f"Чекпоинты для thread_id={thread_id} не найдены.", err=True)
            raise typer.Exit(code=1)
        latest = tuples[-1]
        configurable = latest.config.get("configurable", {})
        typer.echo(f"thread_id:   {thread_id}")
        typer.echo(f"checkpoint:  {configurable.get('checkpoint_id')}")
        typer.echo(f"обновлён:   {latest.checkpoint.get('ts')}")
        typer.echo(f"шагов:      {len(tuples)}")
        _echo_last_message(latest)


def _echo_last_message(tuple_: Any) -> None:
    """Best-effort: печатает последнее сообщение прогона из чекпоинта."""
    try:
        values = tuple_.checkpoint.get("channel_values", {})
        messages = values.get("messages")
        if not isinstance(messages, list) or not messages:
            return
        last = messages[-1]
        text = getattr(last, "content", last)
        if isinstance(text, list):
            text = " ".join(
                b.get("text", "") for b in text if isinstance(b, dict)
            )
        typer.echo(f"последнее сообщение: {str(text)[:200]}")
    except Exception:  # noqa: BLE001 — инспекция не должна падать из-за формата
        return


if __name__ == "__main__":
    app()
