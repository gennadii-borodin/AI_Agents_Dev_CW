# План реализации — QA Review Agent

Курсовой проект «Разработка ИИ-агентов» (OTUS), CW2.

---

## 1. Назначение продукта

**QA Review Agent** — AI-агентная система для автоматизированного комплексного QA-review
фичи перед релизом. Отвечает на три вопроса (кейс 21 из PLAN.md):

1. **Все ли требования проверены?** — Coverage Analyst.
2. **Хорошо ли спроектированы сами проверки?** — Test Design Analyst.
3. **Соответствуют ли артефакты и процесс правилам команды QA?** — Standards Analyst.

Выход: **Release quality report** (рекомендация `Go` / `Go with risks` / `No-Go`)
в форматах JSON + Markdown.

---

## 2. Входные данные (синтетические, локальные)

| Файл | Содержимое |
|---|---|
| `plan/requirements.csv` | 20 требований: id, title, text, категория, приоритет, `qa_requirements_review` |
| `plan/online_store_test_cases.csv` | 120 тест-кейсов: id, REQ, title, description, preconditions, test_data, steps, expected_result, priority, test_type, design_quality, qa_review |
| `plan/qa_standarts.md` | Стандарты оформления тест-кейсов QA-команды |

---

## 3. Технологический стек (свежие версии)

- **Python 3.13+**
- **LangGraph** — верхнеуровневая оркестрация (StateGraph)
- **DeepAgents** — специализированные агенты и нативный механизм skills (Вариант B)
- **LangChain** + **langchain-openai** — интеграция с LLM и инструментами
- **Pydantic v2** — типизированные state / структурированный вывод
- **PostgreSQL + pgvector** — реляционные данные + векторная память (RAG)
- **Arize Phoenix** (OpenInference) — трассировка и наблюдаемость
- **psycopg3**, **SQLAlchemy** — доступ к БД
- **Typer** — CLI
- **Docker Compose** — развёртывание

### Провайдер LLM — RouterAI

- OpenAI-совместимый API, один ключ, один эндпоинт.
- `base_url = https://routerai.ru/api/v1`
- Модели задаются конфигом/`env` и могут меняться.

| Роль | Модель | Назначение |
|---|---|---|
| senior | `openai/gpt-4o` | сложные задачи: аналитика, скоринг, супервизор, финальный отчёт |
| junior | `openai/gpt-4o-mini` | лёгкие задачи: извлечение, классификация, простые проверки |
| embedding | `openai/text-embedding-3-small` | эмбеддинги для RAG (pgvector) |

---

## 4. Сопоставление требований курса и реализации

### Требование 1/5 — Архитектура и сценарий
- Прикладной кейс: комплексный QA-review фичи (кейс 21).
- Сценарий: вход → загрузка данных → валидация → супервизор распределяет задачи →
  3 специализированных агента (ReAct: Reason→Act→Observe) → агрегация → QA-lead →
  проверка вывода → отчёт.
- Reason→Act→Observe реализован на двух уровнях:
  - внутри каждого субагента — ReAct-цикл (llm → tool call → tool result → llm);
  - на уровне супервизора — планирование/делегирование/оценка результатов.
- Выбор моделей: `ModelRouter` делит задачи на тиры (junior/senior), см. п. 10.
- Архитектура зафиксирована в `ARCHITECTURE.md`.

### Требование 2/5 — Инструменты и интеграции
Инструменты вызываются через function calling (`bind_tools`). Часть — статические
(SQL/RAG), часть поставляется динамически через нативные DeepAgents skills (см. п. 11):
`#!python`-блоки из `SKILL.md` компилируются в инструменты и регистрируются при
загрузке навыка.

Статические инструменты:

1. **`check_requirements_coverage`** — SQL по Postgres: матрица REQ→TC, weighted coverage
   по категориям и приоритетам, пробелы (треб. без тестов, только negative, без прямых).
2. **`retrieve_qa_rules`** — RAG-поиск по правилам QA (`qa_standarts.md`) в pgvector:
   субагент сам формулирует запрос, указывает `top_k` и фильтры (scope/категорию).
3. **`find_duplicate_cases`** — SQL: поиск дублей TC по нормализованному названию/содержимому.
4. **`evaluate_quality_gate`** — проверка каждого TC по чек-листу готовности
   (обязательные поля, шаги с expected result, запрещённые формулировки и т.д.).

Для каждого инструмента: полная сигнатура в Pydantic, описание (SOP), обработка ошибок
вызова (try/except → структурированный результат с кодом ошибки), retry при временных сбоях.
Статические и skill-инструменты не дублируются: знания отдаёт RAG, процедуры — skills.

### Требование 3/5 — Память и контекст
- Векторная память: pgvector (таблицы `qa_rule_chunks`, `requirement_docs`).
- RAG: поиск релевантных правил/требований по запросу агента.
- Агент управляет retrieval: сам формулирует запрос и параметры top_k/фильтры.
- Гибридный поиск (опционально): cosine + `tsvector` с весами, ре-ранк.
- Skills (DeepAgents): управляемая подгрузка процедурного знания в промпт по требованию —
  отдельно от фактических данных, которые отдаёт RAG (см. п. 11).

### Требование 4/5 — Оркестрация и выполнение
- LangGraph StateGraph: узлы `ingest → validate → supervisor.plan → skill-loader →
  fan-out(3 агента) → fan-in/aggregate → qa_lead → output_validation → report`.
- Ветвления:
  - branch 1 — невалидные входные данные → ранний выход с ошибкой;
  - branch 2 — QA-lead по risk-метрикам выбирает `Go` / `Go with risks` / `No-Go`
    (в двух последних случаях — узел подтверждения человеком).
- Взаимодействие агентов: супервизор делегирует и собирает результаты (supervisor pattern).

### Требование 5/5 — Оценка и безопасность
- **Метрики:** успешность (валидный отчёт сформирован), длительность по фазам,
  стоимость (токены → рубли по тарифам RouterAI), coverage %, TestDesignScore,
  compliance %.
- **Логирование/трассировка:** Arize Phoenix (OpenInference), structured логи в JSON.
- **Ограничения:** retry с экспоненциальной задержкой (max 3), circuit breaker на
  инструментах, бюджет на токены/стоимость, recursion limit.
- **Защита вывода:** pydantic-валидация всех выходов агентов, повторная попытка при
  невалидном JSON (ограниченно), проверка на запрещённые формулировки,
  разделение «формальное присутствие теста» vs «реальное покрытие».

---

## 5. Методика аналитики (детерминированная часть)

### 5.1 Покрытие требований
- Веса приоритетов (конфигурируемо): Critical = 5, High = 3, Medium = 1, Low = 1.
- Матрица трассировки строится через JOIN `requirements ↔ test_cases.REQ`.
- Покрытым считается требование с хотя бы одним тестом, связанным напрямую и имеющим
  приемлемый `qa_review`/`design_quality`.
- `WeightedCoverage = Σ weight(покрытые) / Σ weight(все) × 100%`.
- Отдельно считается coverage критичных требований.
- Пробелы: требования без тестов; требования только с negative-тестами;
  требования без прямого (только косвенного) покрытия; тесты без связи с требованием.

### 5.2 Качество тест-дизайна
`TestDesignScore = 0.25·C + 0.20·B + 0.20·N + 0.15·O + 0.10·R + 0.10·T`

- C — покрытие требований (доля покрытых).
- B — покрытие границ (наличие boundary-тестов: «пароль из 7/8/64/65 символов» и т.п.).
- N — доля негативных/пограничных сценариев.
- O — качество oracle: expected_result без запрещённых/неконкретных формулировок.
- R — воспроизводимость: наличие preconditions, test_data.
- T — трассируемость (все TC имеют ссылку на требование).

Веса и правила — в конфиге, а не зашиты в агента (формулы из PLAN.md).

### 5.3 Соответствие стандартам
- Парсинг `qa_standarts.md` → реестр правил (`QARule`: rule_id, scope, severity,
  check-спецификация).
- Проверка каждого TC: формат id (`TC-...`), длина title ≤ 120, уникальность,
  обязательные поля, наличие steps с expected_result, запрещённые формулировки,
  связь с требованием, отсутствие чувствительных данных.
- Каждое нарушение сопоставляется с конкретным правилом; разделяются
  «blocking» / «auto-fix» / «требует ручного решения».

---

## 6. Структура проекта

```
CW2/
├── docker-compose.yml            # postgres(pgvector) + phoenix + app
├── .env.example                  # ROUTERAI_API_KEY, модели, лимиты
├── pyproject.toml
├── README.md
├── data/                         # входные файлы (или ссылки на plan/)
├── reports/                      # выходные отчёты (md/json)
├── src/qa_agent/
│   ├── models/                   # pydantic: Requirement, TestCase, QARule, отчёты
│   ├── data/                     # загрузчики CSV/Markdown, нормализация
│   ├── db/                       # pgvector, SQL-схема, гибридный поиск
│   ├── llm/                      # RouterAI-клиент + ModelRouter (тиры моделей)
│   ├── memory/                   # векторное хранилище, RAG-сервис
│   ├── tools/                    # 4 инструмента (function calling)
│   ├── agents/                   # coverage / test_design / standards / supervisor
│   ├── skills/                   # DeepAgents skills: SKILL.md (frontmatter + инструкции + #!python tools)
│   ├── graph/                    # LangGraph StateGraph
│   ├── evaluation/               # метрики, валидация вывода, cost tracking, retry
│   ├── tracing/                  # Phoenix / OpenInference настройка
│   └── cli.py                    # Typer-команды (review, init-db, seed)
├── scripts/                      # seed-скрипт БД, демо-запуск
└── tests/                        # unit + интеграционные тесты
```

---

## 7. Развёртывание (Docker Compose)

```yaml
services:
  postgres:   # image: pgvector/pgvector:pg17, volume, init-скрипты
  phoenix:    # image: arizephoenix/phoenix — UI трассировки (6006)
  app:        # собирается из Dockerfile (src/qa_agent), CLI entry
```

- `init-db` скрипт: схема (requirements, test_cases, qa_rule_chunks + vector indexes),
  сидинг данных из `data/`.
- Перед запуском: `cp .env.example .env`, вписать `ROUTERAI_API_KEY`.

---

## 8. Измеряемые результаты (пример итогового отчёта)

```text
Feature: Payment refund (online-store)

Requirement coverage:
- total: 96%, critical: 100%
- requirements without direct tests: 3
- requirements covered only indirectly: 5

Test design:
- score: 84/100
- missing: 2 boundary cases, 1 invalid state transition

QA standards:
- compliance: 94%, blocking violations: 0

Residual risk: medium
Recommendation: Go with risks after completing regression run
Human approval required: yes
```

---

## 9. Майлстоуны

| Этап | Содержание | Приёмка |
|---|---|---|
| M1 | Каркас проекта, pyproject, CLI, Docker Compose, `.env` | `docker compose up` поднимает postgres+phoenix, `qa_agent --help` работает |
| M2 | Загрузчики данных, pydantic-модели, сидирование БД | данные в Postgres, тесты загрузчиков |
| M3 | RouterAI-клиент + ModelRouter + Phoenix-трассировка | вызовы моделей логируются в Phoenix |
| M4 | Инструменты (SQL + function calling), RAG (pgvector) | инструменты валятся из агента, покрытие тестами |
| M5 | Три субагента (DeepAgents) + супервизор, LangGraph граф с ветвлениями, skill-loader (нативные skills) | прогон end-to-end на реальных данных, корректные отчёты; при несовпадении API skills — fallback на `load_skill` smolagents или свой парсер SKILL.md |
| M6 | Метрики, retry/circuit breaker, валидация вывода, запрещённые фразы | фейл-кейсы обрабатываются безопасно |
| M7 | Отчёты JSON/Markdown, README, финальное тестирование | полный сценарий: `review` → отчёты в `reports/` |

---

## 10. Логика выбора моделей (ModelRouter)

- Тиры задач в конфиге: `junior` (извлечение, классификация, простые проверки,
  лёгкие инструменты) и `senior` (аналитика, скоринг, супервизор, финальный отчёт).
- `router.route(task_type) → model_id`; модель переопределяема через env.
- Fallback: при сбое/невалидном выводе junior → повторить на senior (ограниченно).
- Стоимость каждого вызова фиксируется по тарифу модели и токенам.

---

## 11. Skills (нативные DeepAgents)

Навыки — папки `skills/<имя>/SKILL.md` с YAML-frontmatter (`name`, `description`,
`version`) и телом: markdown-инструкции + опциональные `#!python`-блоки, которые
DeepAgents компилирует в инструменты. Агент видит краткое описание навыка в промпте
и подгружает полный пакет по требованию.

### Состав пакетов

| Skill | Содержимое (инструкции + python-инструменты) | Потребитель |
|---|---|---|
| `test_design_techniques` | рубрика EP / BVA / decision table / state transition / pairwise / error guessing; `detect_boundary_cases`, `detect_vague_oracles` | Test Design Analyst |
| `coverage_methodology` | формула weighted coverage, веса приоритетов; `classify_gaps(requirements, tests)` | Coverage Analyst |
| `qa_quality_gate` | чек-лист готовности TC из `qa_standarts.md` → violations с `rule_id`; `validate_test_case(tc)`; подсказки авто-фикса | Standards Analyst |
| `release_decision_rubric` | шаблон финального отчёта, пороги residual risk, правила Go / Go-with-risks / No-Go | QA-lead |

### Интеграция в граф
- `[supervisor.plan]` — определяет, какие навыки нужны каждому агенту;
- `[skill-loader]` — `load_skill(name)` → инструкции + инструменты в агента;
- выбор и загрузка навыков логируются в Phoenix (наблюдаемость).

### Роль в требованиях курса
- Требование 2/5: `#!python`-блоки — динамический источник инструментов (function calling);
- Требование 3/5: управляемая подгрузка контекста по требованию (дополняет RAG);
- Требование 5: `version` в frontmatter фиксирует версию методики/стандарта (кейс 20).

### Проверка на этапе M5
Точный API загрузки skills уточняется по установленной версии `deepagents`
(fallback: `load_skill` пакета smolagents либо собственный лёгкий парсер SKILL.md).