"""CLI QA Review Agent (Typer)."""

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
    output: str | None = typer.Option(None, help="Каталог для отчётов"),
    no_cost: bool = typer.Option(False, "--no-cost", help="Не считать стоимость LLM-вызовов"),
) -> None:
    """Запустить полный QA-review и сформировать release quality report."""
    from qa_agent.evaluation.metrics import CostTracker
    from qa_agent.graph.review_graph import run_review
    from qa_agent.reporting import write_review_bundle
    from qa_agent.tracing import setup_tracing

    setup_tracing()
    tracker = None if no_cost else CostTracker()
    from qa_agent.tracing.session import session_scope

    with session_scope(feature) as session_id:
        result = run_review(feature=feature, cost_tracker=tracker)
    report = result.report
    json_path, md_path, subagent_paths = write_review_bundle(
        report, result.subagent_reports, output_dir=output, session_id=session_id
    )

    typer.echo(f"Решение: {report.decision.value}")
    typer.echo(f"Папка отчёта: {json_path.parent}")
    typer.echo(f"Отчёт (JSON): {json_path}")
    typer.echo(f"Отчёт (MD):   {md_path}")
    for sub_path in subagent_paths:
        typer.echo(f"Субагент:     {sub_path}")
    if tracker is not None:
        cost = tracker.snapshot()
        typer.echo(
            f"Метрики: вызовов={cost.calls}, токенов={cost.total_tokens}, "
            f"стоимость~${cost.cost_usd:.4f}"
        )


if __name__ == "__main__":
    app()
