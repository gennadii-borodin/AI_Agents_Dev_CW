# QA Review Agent

AI-агентная система комплексного QA-review фичи перед релизом (курсовой проект OTUS).

Отвечает на три вопроса:
1. **Все ли требования проверены?** — Coverage Analyst.
2. **Хорошо ли спроектированы сами проверки?** — Test Design Analyst.
3. **Соответствуют ли артефакты правилам QA-команды?** — Standards Analyst.

Выход: **Release quality report** (`Go` / `Go with risks` / `No-Go`) в форматах JSON + Markdown.

## Стек

- Python 3.14+, DeepAgents (LangChain `create_agent()` + LangGraph)
- RouterAI (OpenAI-совместимый API), langchain-openai
- PostgreSQL + pgvector, langgraph-checkpoint-postgres
- Arize Phoenix (OpenInference), Typer, Docker Compose

## Быстрый старт

```bash
cp .env.example .env          # вписать ROUTERAI_API_KEY
docker compose up -d postgres phoenix
python -m venv .venv && .venv/Scripts/activate
pip install -e ".[dev]"
qa_agent init-db              # создать схему
qa_agent seed                 # загрузить входные данные
qa_agent review online-store  # полный QA-review → reports/
```

Подробности — в `plan/IMPLEMENTATION_PLAN.md` и `plan/ARCHITECTURE.md`.