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
- **DeepAgents** — харнесс поверх **LangChain `create_agent()`** + **LangGraph**:
  агент-цикл (модель + инструменты + middleware) и состояние/чекпойнтинг/прерывания;
  `create_deep_agent()` возвращает готовый `CompiledStateGraph` (LangGraph)
- **langchain-openai** — экземпляры `ChatOpenAI` / `OpenAIEmbeddings` (endpoint RouterAI)
- **Pydantic v2** — типизированные state / структурированный вывод
- **PostgreSQL + pgvector** — реляционные данные + векторная память (RAG)
- **langgraph-checkpoint-postgres** — чекпойнтер (персистентность, resume после HITL)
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

В DeepAgents модели передаются экземплярами `langchain_openai.ChatOpenAI`
(`base_url="https://routerai.ru/api/v1"`); строка `openai:...` ведёт в OpenAI Responses API
и для RouterAI не используется. Для субагентов модель можно переопределить полем
`model=` в спеке субагента.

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
Инструменты вызываются через function calling. Набор: 4 собственных инструмента
(`tools=`) + встроенные инструменты DeepAgents (файловая система
`ls/read_file/write_file/edit_file/glob/grep`, делегация `task`, опц. `execute`).
Skills (см. п. 11) — не инструменты: через `SkillsMiddleware` они лишь добавляют
индекс процедурного знания в системный промпт (progressive disclosure).

Собственные инструменты:

1. **`check_requirements_coverage`** — SQL по Postgres: матрица REQ→TC, weighted coverage
   по категориям и приоритетам (детерминированный слой); кандидаты пробелов
   (треб. без тестов, только negative, без прямых) — **верифицирует LLM**.
2. **`retrieve_qa_rules`** — RAG-поиск по правилам QA (`qa_standarts.md`) в pgvector:
   субагент сам формулирует запрос, указывает `top_k` и фильтры (scope/категорию).
3. **`find_duplicate_cases`** — SQL: кандидаты дублей TC по нормализованному
   названию/содержимому + **LLM-подтверждение семантических дублей** (разные
   формулировки одной проверки).
4. **`evaluate_quality_gate`** — проверка каждого TC: формальный чек-лист
   детерминирован (обязательные поля, шаги с expected result, формат id);
   семантические проверки (запрещённые/расплывчатые формулировки, чувствительные
   данные, «реальное» покрытие требования) — **через LLM**.

Для каждого инструмента: полная сигнатура в Pydantic, описание (SOP), обработка ошибок
вызова (try/except → структурированный результат с кодом ошибки), retry при временных сбоях.
Инструменты не дублируются с навыками: фактические данные отдаёт RAG, процедуры — skills.

### Требование 3/5 — Память и контекст
- Векторная память: pgvector (таблицы `qa_rule_chunks`, `requirement_docs`).
- RAG: поиск релевантных правил/требований по запросу агента.
- Агент управляет retrieval: сам формулирует запрос и параметры top_k/фильтры.
- Гибридный поиск (опционально): cosine + `tsvector` с весами, ре-ранк.
- Процедурная память: `memory=["/memory/AGENTS.md"]` (MemoryMiddleware) — файл
  загружается в системный промпт при старте агента.
- Skills (DeepAgents): индекс навыков в системном промпте, полный `SKILL.md` читается
  агентом по требованию (progressive disclosure) — отдельно от данных RAG (см. п. 11).

### Требование 4/5 — Оркестрация и выполнение
- Тонкий wrapper-граф (LangGraph) вокруг `create_deep_agent()`:
  `ingest → validate → deep agent → qa_lead → human-gate → output_validation → report`.
  Сам агент — `CompiledStateGraph`: супервизор + 3 субагента (`subagents=[...]`),
  делегирование через встроенный инструмент `task(subagent_type=..., description=...)`
  с изолированным контекстом каждого субагента.
- Ветвления:
  - branch 1 — невалидные входные данные → ранний выход с ошибкой;
  - branch 2 — QA-lead (**LLM, senior**) по risk-метрикам выносит решение
    `Go` / `Go with risks` / `No-Go`: метрики — это evidence для модели, а не
    пороговый триггер; решение принимает LLM с учётом контекста и неоднозначностей
    (в двух последних случаях — human approval gate через `interrupt_on`
    → `HumanInTheLoopMiddleware`; checkpointer `PostgresSaver` для возобновления
    после подтверждения).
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

## 5. Методика аналитики (LLM-first)

**Принцип:** приоритет отдаётся LLM-моделям. Модель применяется везде, где нет
детерминированного решения; детерминированный код — только там, где результат
однозначно вычисляется (формат, длина, наличие полей, арифметика, SQL-матрица,
RAG-retrieval). Метрики — это детерминированная агрегация LLM-оценок, а не
самостоятельный «голый» скоринг по правилам.

### Где LLM, а где детерминизм

| Задача | Решение |
|---|---|
| Матрица трассировки REQ→TC (JOIN), weighted coverage | детерминированно (SQL) |
| «Реально ли тест проверяет требование» (в т.ч. negative-only и косвенное) | **LLM** |
| Классификация boundary/negative по данным теста (не только `test_type`) | **LLM** |
| Качество oracle: неконкретные/субъективные формулировки | **LLM** |
| Воспроизводимость: качество preconditions/test_data («Пользователь подготовлен» — плохо) | **LLM** |
| Формат id, длина title, уникальность, обязательные поля, наличие steps | детерминированно |
| Запрещённые формулировки, расплывчатые шаги, чувствительные данные | **LLM** |
| Синтез реестра правил из свободного текста `qa_standarts.md` | **LLM** |
| Severity-классификация нарушений (blocking / auto-fix / manual) | **LLM** |
| Агрегация взвешенных метрик, итоговый score | детерминированно (из LLM-оценок) |

### 5.1 Покрытие требований
- Веса приоритетов (конфигурируемо): Critical = 5, High = 3, Medium = 1, Low = 1.
- Матрица трассировки строится через JOIN `requirements ↔ test_cases.REQ`
  (детерминированно).
- **Реальное покрытие верифицирует LLM**: покрытым считается требование, у которого
  есть тест, связанный напрямую **и реально проверяющий требование**; формальная
  связь ≠ реальное покрытие (приемлемость `qa_review`/`design_quality` тоже оценивает
  LLM, а не пороговое правило).
- `WeightedCoverage = Σ weight(покрытые) / Σ weight(все) × 100%`.
- Отдельно считается coverage критичных требований.
- Пробелы (SQL находит кандидатов, **классифицирует LLM**): требования без тестов;
  требования только с negative-тестами (решает ли negative-only реально закрыть
  требование); требования с только косвенным покрытием; тесты без связи с требованием.

### 5.2 Качество тест-дизайна
`TestDesignScore = 0.25·C + 0.20·B + 0.20·N + 0.15·O + 0.10·R + 0.10·T`

- C — покрытие требований (доля покрытых, из LLM-верифицированного списка).
- B — покрытие границ (boundary-тесты: «пароль из 7/8/64/65 символов» и т.п.) —
  **LLM-классификация** по данным/шагам теста, а не только по `test_type`.
- N — доля негативных/пограничных сценариев — **LLM-классификация**.
- O — качество oracle: expected_result без запрещённых/неконкретных/субъективных
  формулировок — **LLM-оценка**.
- R — воспроизводимость: **LLM-оценка** качества preconditions/test_data
  (формальное наличие полей детерминировано, содержательность — LLM).
- T — трассируемость (все TC имеют ссылку на требование) — формальная.

Веса и правила — в конфиге, а не зашиты в агента (формулы из PLAN.md).
Вес формулы агрегируется детерминированно из LLM-оценок компонент.

### 5.3 Соответствие стандартам
- **Реестр правил синтезирует LLM**: свободный текст `qa_standarts.md` → `QARule`
  (rule_id, scope, severity, check-спецификация) с верификацией при сидировании.
- Проверка каждого TC:
  - детерминированно — формат id (`TC-...`), длина title ≤ 120, уникальность,
    обязательные поля, наличие steps с expected_result, связь с требованием;
  - **LLM** — запрещённые формулировки и расплывчатые шаги, чувствительные данные,
    «реальное» соответствие духу правила.
- Каждое нарушение сопоставляется с конкретным правилом; классификацию
  «blocking» / «auto-fix» / «требует ручного решения» выносит **LLM**.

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
│   ├── db/                       # pgvector, SQL-схема, гибридный поиск, PostgresSaver
│   ├── llm/                      # RouterAI-клиент + ModelRouter (тиры моделей)
│   ├── memory/                   # векторное хранилище, RAG-сервис
│   ├── tools/                    # 4 инструмента (function calling)
│   ├── agents/                   # спеки субагентов coverage / test_design / standards + supervisor
│   ├── skills/                   # DeepAgents skills: пакеты <name>/SKILL.md (frontmatter + инструкции)
│   ├── graph/                    # wrapper-граф (LangGraph): review_graph.py, human-gate
│   ├── AGENTS.md                 # процедурная память агента (memory=["/memory/AGENTS.md"])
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
| M5 | `create_deep_agent`: супервизор + 3 субагента (`subagents=[...]`), wrapper-граф с ветвлениями, навыки (SkillsMiddleware) | прогон end-to-end на реальных данных, корректные отчёты; API сверяется с установленной версией deepagents (`create_deep_agent`, SkillsMiddleware, SubAgentMiddleware) |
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

Навыки — папки `skills/<имя>/SKILL.md` с YAML-frontmatter и markdown-инструкциями.
Загружаются через `SkillsMiddleware` (параметр `skills=["/skills/"]` у
`create_deep_agent`): при старте сессии в системный промпт добавляется только
**индекс** навыков (name, description, лицензия, совместимость, путь), а полный
`SKILL.md` агент читает сам по требованию через `read_file(file_path=..., limit=1000)`
— progressive disclosure. `#!python`-блоки не используются и в инструменты не
компилируются; это процедурное знание, а не tools.

Формат пакета (спецификация agentskills.io):

```text
skills/<имя>/
├── SKILL.md      # обязательно: YAML-frontmatter + инструкции (шаги, правила, примеры)
└── helper.py     # опционально: вспомогательные скрипты/файлы
```

Frontmatter:
- `name` — 1–64 символа, lowercase alphanumeric и одиночные дефисы; **обязан
  совпадать с именем папки**;
- `description` — 1–1024 символа (что делает навык и когда применять);
- опционально: `license`, `compatibility`, `metadata: {version: "1.0"}`,
  `allowed-tools` (экспериментально).
- Пути источников — POSIX (относительно корня бэкенда); при нескольких источниках
  поздние побеждают для навыков с одинаковым именем.

### Состав пакетов

| Skill | Содержимое (инструкции по методике) | Потребитель |
|---|---|---|
| `test_design_techniques` | рубрика EP / BVA / decision table / state transition / pairwise / error guessing; признаки boundary-случаев и неконкретных oracle | Test Design Analyst |
| `coverage_methodology` | формула weighted coverage, веса приоритетов, признаки пробелов | Coverage Analyst |
| `qa_quality_gate` | чек-лист готовности TC из `qa_standarts.md` → violations с `rule_id`; подсказки авто-фикса | Standards Analyst |
| `release_decision_rubric` | шаблон финального отчёта, пороги residual risk, правила Go / Go-with-risks / No-Go | QA-lead |

### Интеграция
- `skills=["/skills/"]` на главном агенте и/или поле `skills=` в спеке конкретного
  субагента — навык доступен только тем, кому нужен;
- индекс навыков формируется один раз за сессию (`before_agent`); выбор и чтение
  навыков логируются в Phoenix (наблюдаемость).

### Роль в требованиях курса
- Требование 2/5: skills не заменяют инструменты; набор = 4 собственных + встроенные
  инструменты DeepAgents;
- Требование 3/5: управляемая подгрузка процедурного знания по требованию (дополняет RAG);
- Требование 5: `metadata.version` в frontmatter фиксирует версию методики/стандарта (кейс 20).

### Проверка на этапе M5
Точный API нагрузчика сверяется с установленной версией `deepagents`
(`create_deep_agent(..., skills=[...])`, `SkillsMiddleware`, `SubAgentMiddleware`).