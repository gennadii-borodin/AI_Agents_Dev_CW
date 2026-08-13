# QA Review Agent

AI-агентная система комплексного **QA-review фичи перед релизом** (курсовой проект
OTUS, CW2). На входе — требования, тест-кейсы и стандарты QA; на выходе —
**Release quality report** с рекомендацией `Go` / `Go with risks` / `No-Go` в
форматах JSON и Markdown.

## Возможности

- **Супервизор + 3 субагента** (DeepAgents / LangGraph):
  - `coverage_analyst` — покрытие требований (REQ→TC), weighted/critical coverage.
  - `test_design_analyst` — качество тест-дизайна и `TestDesignScore`.
  - `standards_analyst` — соответствие стандартам QA через RAG (pgvector).
- **LLM-first**: детерминированный слой (SQL-матрица покрытия, RAG-retrieval,
  агрегация весов, форматы) отделён от суждений (реальное покрытие, классификация
  boundary/negative, семантика дублей, severity, решение QA-lead), которые принимает
  LLM.
- **Human-in-the-loop**: для `Go with risks` / `No-Go` граф ставится на паузу
  (`interrupt_on` + `PostgresSaver`) для подтверждения человеком.
- **Graceful-обработка состояния БД**: если схема не создана, БД пуста или
  недоступна, прогон не падает с сырым трейсом psycopg — возвращается понятный
  отчёт/сообщение с инструкцией (`qa_agent init-db` / `qa_agent seed`); в
  интерактивном режиме `review` может создать схему и наполнить БД сам.
- **Метрики** (cost tracking), **retry/circuit breaker** на инструментах и
  **валидация вывода** (согласованность решения + запрещённые фразы).

## Стек

- Python 3.14+, DeepAgents 0.7.5 (LangChain `create_deep_agent` + LangGraph)
- RouterAI (OpenAI-совместимый API), `langchain-openai`
- PostgreSQL + pgvector, `langgraph-checkpoint-postgres`
- Arize Phoenix (OpenInference) для трейсинга, Typer, Docker Compose

## Установка и запуск

```bash
cp .env.example .env          # укажите ROUTERAI_API_KEY
docker compose up -d postgres phoenix
py -3.14 -m venv .venv
.\.venv\Scripts\activate
pip install -e ".[dev]"
qa_agent init-db              # создать схему БД
qa_agent seed                 # загрузить входные данные (plan/*.csv, plan/qa_standarts.md)
qa_agent review online-store  # QA-review фичи -> reports/
```

Переменные окружения (`.env`):

| Переменная | Назначение |
|---|---|
| `ROUTERAI_API_KEY` | ключ RouterAI |
| `ROUTERAI_BASE_URL` | `https://routerai.ru/api/v1` |
| `DATABASE_URL` | `postgresql+psycopg://...` |
| `MODEL_SENIOR` | модель супервизора/аналитики (по умолчанию `openai/gpt-4o`) |
| `MODEL_JUNIOR` | модель извлечения/классификации (по умолчанию `openai/gpt-4o-mini`) |
| `MODEL_EMBEDDING` | модель эмбеддингов (по умолчанию `openai/text-embedding-3-small`) |
| `TOKEN_BUDGET` | лимит токенов прогона (по умолчанию `500000`); при превышении прогон завершается отчётом `Error` |
| `RECURSION_LIMIT` | лимит шагов графа (super-steps, по умолчанию `50`); при исчерпании — отчёт `Error` (защита от зацикливания) |

## Команды CLI

- `qa_agent init-db [--url DSN]` — создать таблицы и векторные индексы.
- `qa_agent seed [--requirements ...] [--test-cases ...] [--standards ...]` — сидинг БД.
- `qa_agent review <feature> [--output DIR] [--no-cost]` — запуск QA-review и
  генерация `reports/<feature>.report.json` и `.report.md`. С флагом `--no-cost`
  стоимость LLM-вызовов не считается. Флаги `--init-db` / `--yes` (`-y`) /
  `--no-input` управляют авто-инициализацией БД при её отсутствии.
  - `--approve` — автоматически подтвердить human-gate (ответ «да»).
  - `--reject` — автоматически отклонить human-gate (ответ «нет»).
  - `--no-input` (без подтверждения) — human-gate отвечает «нет», ввод с stdin не требуется.
  - Команда печатает `thread_id прогона: <feature>:<rand>` — его нужно сохранить,
    чтобы позже возобновить прогон через `qa_agent resume`.
- `qa_agent resume <thread_id>` — продолжить прерванный прогон из чекпоинта
  (например, если процесс упал на human-gate). Принимает те же флаги `--output`,
  `--no-cost`, `--init-db`/`--yes`/`--no-input`, `--approve`/`--reject`.
- `qa_agent threads list` — показать все сохранённые прогоны (thread_id, число
  шагов, время последнего обновления).
- `qa_agent threads show <thread_id>` — детали прогона: checkpoint_id, время,
  число шагов и последнее сообщение.

### Чекпоинтер и возобновление прогона

Состояние прогона сохраняется в PostgreSQL через `PostgresSaver` (таблицы
`checkpoint*`). Каждый прогон получает уникальный `thread_id` вида
`<feature>:<rand>`, поэтому повторный `qa_agent review <feature>` **начинает
новый прогон**, а не продолжает старый.

- Если PostgreSQL настроен и доступен, human-gate сохраняет промежуточное состояние
  и прогон возобновляется после подтверждения (в том числе между запусками через
  `qa_agent resume`).
- Если БД недоступна, прогон выполняется в памяти (in-memory) без сохранения:
  human-gate всё ещё может подтверждаться внутри одного процесса, но возобновление
  между процессами невозможно (возвращается отчёт `NO_GO` «human approval
  unavailable (БД офлайн)»). Команда `qa_agent threads` в этом случае завершается
  с кодом 1.


## Пример отчёта (Markdown)

```markdown
# QA Release Review: online-store

**Решение:** `GO WITH RISKS`

> Требуется подтверждение человека (human approval).

## Покрытие требований
- Weighted coverage: 90.0%
- Critical coverage: 100.0%

## Качество тест-дизайна
- TestDesignScore: 84.0/100

## Соответствие стандартам QA
- Compliance: 94.0%
```

## Архитектура

```
src/qa_agent/
  models/      pydantic-модели (Requirement, TestCase, QARule, ReleaseReport)
  data/        загрузчики CSV/Markdown и сидинг
  db/          pgvector-схема, репозиторий, PostgresSaver
  llm/         RouterAI-клиент и ModelRouter (junior/senior/embedding)
  tracing/     Phoenix / OpenInference трейсинг
  tools/       5 инструментов (coverage, RAG-rules, RAG-requirements, duplicates, quality-gate) + LLM-обёртки
  agents/      спеки субагентов и системный промпт супервизора
  skills/      DeepAgents skills (coverage-analysis, test-design, standards-compliance, release-decision)
  graph/       create_review_graph + run_review (supervisor + 3 субагента + human-gate)
  evaluation/  метрики (cost tracking), retry/circuit breaker, валидация вывода
  reporting.py генерация JSON/Markdown отчётов
  cli.py       Typer-CLI (review, init-db, seed)
```

Ветвления `run_review`:
- **branch 1** — пустые/невалидные входные данные → ранний выход с отчётом `Error`
  без вызова LLM.
- **branch 2** — супервизор (роль QA-lead, модель senior) выносит решение; для `Go with risks` / `No-Go`
  граф приостанавливается через human-gate и возобновляется после подтверждения.

## Веса

- Приоритеты: `Critical=5, High=3, Medium=1, Low=1`.
- `TestDesignScore = 0.25·C + 0.20·B + 0.20·N + 0.15·O + 0.10·R + 0.10·T`.

## Модели (RouterAI)

Модели задаются через `.env` (`MODEL_SENIOR` / `MODEL_JUNIOR` / `MODEL_EMBEDDING`).
Значения по умолчанию (см. `src/qa_agent/config.py`):

| Тир | Модель по умолчанию |
|---|---|
| senior | `openai/gpt-4o` |
| junior | `openai/gpt-4o-mini` |
| embedding | `openai/text-embedding-3-small` |

В поставляемом `.env` модели переопределены на `deepseek/deepseek-v4-pro` (senior)
и `deepseek/deepseek-v4-flash` (junior) — пример обоснованного выбора: senior для
аналитики/скоринга/супервизора, junior для извлечения и классификации; эмбеддинги
всегда `openai/text-embedding-3-small` (1536-dim, pgvector).

## Тестирование

```bash
.\.venv\Scripts\ruff check src tests
.\.venv\Scripts\mypy src/qa_agent tests
.\.venv\Scripts\pytest tests
```

## Milestones

- **M1** — каркас проекта, pyproject, CLI, Docker Compose, `.env`.
- **M2** — модели данных, схема БД (pgvector), загрузчики и сидинг.
- **M3** — RouterAI-клиент, ModelRouter, Phoenix-трейсинг.
- **M4** — инструменты (SQL + function calling), RAG (pgvector).
- **M5** — `create_deep_agent`: супервизор + 3 субагента, навыки, граф review.
- **M6** — метрики (cost tracking), retry/circuit breaker, валидация вывода.
- **M7** — генерация отчётов JSON/Markdown, README, end-to-end тестирование CLI.
