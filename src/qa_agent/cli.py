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
) -> None:
    """Запустить полный QA-review и сформировать release quality report."""
    from qa_agent.graph.review_graph import run_review

    run_review(feature=feature, output_dir=output)


if __name__ == "__main__":
    app()
