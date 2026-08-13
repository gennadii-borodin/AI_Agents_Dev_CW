# Архитектура — QA Review Agent

## 1. Обзор

Агентная система для комплексного QA-review фичи (кейс 21): покрытие требований,
качество тест-дизайна и соответствие стандартам QA. Собирается через
`create_deep_agent()` (DeepAgents = харнесс поверх LangChain `create_agent()` +
LangGraph): главный агент-супервизор + три специализированных субагента
(декларативные спеки `subagents=[...]`, делегирование через инструмент `task`).
Вокруг возвращаемого `CompiledStateGraph` строится тонкий wrapper-граф (валидация
входа, QA-lead, human-gate, контроль вывода). Навыки — пакеты `SKILL.md`
(SkillsMiddleware, progressive disclosure), это процедурное знание, а не инструменты.
Каждый субагент работает по циклу **Reason → Act → Observe** (ReAct).

**Принцип LLM-first:** приоритет отдаётся LLM-моделям — они применяются везде, где
нет детерминированного решения. Детерминированный код — только там, где результат
однозначно вычисляется: формат/длина/наличие полей, арифметика, SQL-матрица,
RAG-retrieval. Метрики и скоринг — детерминированная агрегация LLM-оценок.

---

## 2. Схема системы

```
                          CLI:  qa_agent review <feature>  (resume <thread_id>; threads list/show)
                                         │
                     вход: requirements.csv · online_store_test_cases.csv · qa_standarts.md
                                         ▼
                        ┌───────────────────────────────────────────┐
                        │         LOADER & INGESTION                │
                        │  Pydantic-модели → Postgres + pgvector    │
                        └───────────────────┬───────────────────────┘
                                            ▼
        ┌━━━━━━━━━━━━━━━━ LangGraph StateGraph (Reason → Act → Observe) ━━━━━━━━━━━━━━━┓
        ┃                                                                            ┃
        ┃  [ingest] → [validate] ──── невалидные данные → (branch 1) → fail early    ┃
        ┃       ↓                                                                     ┃
        ┃  ┌─ wrapper-граф (LangGraph) ──────────────────────────────────┐            ┃
        ┃  │  create_deep_agent(): супервизор (senior)                  │            ┃
        ┃  │   ├─ 1) Coverage Analyst   (senior)   ── матрица REQ→TC,    │            ┃
        ┃  │   │     weighted cov.                                        │            ┃
        ┃  │   ├─ 2) TestDesign Analyst (senior)   ── техники дизайна,   │  (ReAct:    ┃
        ┃  │   │     TestDesignScore                                     │  Reason/    ┃
        ┃  │   └─ 3) Standards Analyst  (junior+RAG) ── правила           │  Act/       ┃
        ┃  │         qa_standarts → violations                           │  Observe)   ┃
        ┃  │   делегирование: task(subagent_type=..., description=...)   │            ┃
        ┃  └──────────────────────────────┬──────────────────────────────┘            ┃
        ┃       ↓                                                                     ┃
        ┃  [QA-lead: метрики, risk, рекомендация (branch 2)]                          ┃
        ┃       Go ──→ [output validation + bounded retry] → [final report]           ┃
        ┃       No-Go / Go-with-risks ──→ human approval gate                          ┃
        ┃       (interrupt_on → HumanInTheLoopMiddleware; resume через PostgresSaver) ┃
        ┗━━━┳━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━┛
            │              │               │                 │
   ┌────────▼───────┐ ┌────▼──────────┐ ┌───▼─────────┐ ┌────▼─────────────┐
   │ TOOLS (function calling)                             │ MONITORING       │
   │ 5 собственных: SQL / RAG (см. §5)                    │ Arize Phoenix    │
   │ встроенные DeepAgents: ls/read_file/… , task         │ (OpenInference)  │
   │   (execute — только при sandbox-бэкенде)             │  трассы по узлам │
   │                                                    │  метрики/стоимость│
   └─────────────────────────────────┬──────────────────┴──────────────────┘
                                     │
        ┌────────────────────────────▼───────────────────────────────┐
        │  SkillsMiddleware (DeepAgents)   skills/<имя>/SKILL.md      │
        │  index в системный промпт (name · description · path);      │
        │  полный текст — read_file по требованию (progressive       │
        │  disclosure); metadata.version фиксирует версию             │
        └────────────────────────────────────────────────────────────┘
                                     │
        ┌────────────────────────────▼───────────────────────────────┐
        │   LLM Model Router  →  RouterAI (https://routerai.ru/api/v1)  │
        │   senior : MODEL_SENIOR  (.env; дефолт openai/gpt-4o, в .env deepseek-v4-pro)   │
        │   junior : MODEL_JUNIOR  (.env; дефолт gpt-4o-mini, в .env deepseek-v4-flash)   │
        │   embed  : MODEL_EMBEDDING (openai/text-embedding-3-small, RAG)                  │
        └───────────────────────────────────────────────────────────────────┘
```

---

## 3. Компоненты

| Компонент | Ответственность |
|---|---|
| **Loader & Ingestion** | Чтение CSV/Markdown, маппинг в pydantic-модели, загрузка в Postgres + эмбеддинги в pgvector |
| **Wrapper-граф (LangGraph)** | Тонкий граф вокруг агента: валидация входа, QA-lead, human-gate, контроль вывода |
| **Supervisor** | Reason: планирование подзадач; Act: делегирование субагентам через `task`; Observe: оценка результатов, решение о следующем шаге |
| **SubAgentMiddleware** | Инструмент `task` + декларативные субагенты `subagents=[...]`: изоляция контекста, наследование tools, per-subagent model/skills/response_format |
| **SkillsMiddleware** | Загрузка навыков один раз за сессию: индекс `SKILL.md` в системный промпт (name/description/path), progressive disclosure — чтение полного текста агентом по требованию; фиксация `metadata.version` |
| **MemoryMiddleware** | `memory=["src/qa_agent/AGENTS.md"]`: процедурная память загружается в системный промпт при старте |
| **HumanInTheLoopMiddleware** | `interrupt_on={"tool": ...}`: пауза графа на подтверждение человека перед вызовом (QA-lead gate); требует checkpointer (PostgresSaver). При недоступности БД прогон идёт in-memory, а при срабатывании gate без checkpointer возвращается отчёт `NO_GO` «human approval unavailable» |
| **Coverage Analyst** | Матрица трассировки REQ→TC (SQL), weighted coverage; **LLM-верификация реального покрытия** и классификация пробелов (negative-only, косвенное) |
| **Test Design Analyst** | Оценка техник тест-дизайна, расчёт TestDesignScore: **LLM-классификация** boundary/negative, качества oracle и воспроизводимости; веса агрегируются детерминированно |
| **Standards Analyst** | Проверка артефактов: формальные правила детерминированы, семантические (запрещённые формулировки, чувствительные данные, дух правила) — **LLM**; реестр `QARule` синтезируется из `qa_standarts.md` через LLM |
| **Supervisor (QA-lead)** | Супервизор (модель senior) агрегирует метрики (evidence) и принимает **LLM-решение** по residual risk: Go/Go-with-risks/No-Go. Отдельного узла QA-lead в графе нет — это роль супервизора. |
| **Output validation** | Pydantic-валидация отчётов, повторная попытка при невалидном выводе, проверка запрещённых формулировок |

---

## 4. Цикл Reason → Act → Observe

Навыки (SkillsMiddleware) загружаются один раз при старте сессии: в системный промпт
попадает только индекс навыков; полный `SKILL.md` агент читает сам, когда задача
затрагивает его область (progressive disclosure через `read_file(file_path=..., limit=1000)`).

На уровне каждого субагента:
1. **Reason** — модель формулирует, что нужно проверить и какой инструмент/запрос использовать;
2. **Act** — вызов инструмента через function calling (SQL-запрос / RAG-поиск / проверка правил);
3. **Observe** — модель получает результат инструмента, анализирует его и либо вызывает следующий
   инструмент, либо формирует финальный структурированный ответ.

На уровне супервизора:
- **Reason**: декомпозиция задачи на 3 специализированных анализа + оценка полноты;
- **Act**: делегирование субагентам через `task(subagent_type=..., description=...)`;
- **Observe**: LLM-сбор и интерпретация результатов, расчёт метрик (детерминированная
  агрегация LLM-оценок), ветвление по риску и решение (финализировать / эскалировать
  человеку / повторить — ограниченно).

---

## 5. Инструменты (function calling)

Каждый инструмент = детерминированный слой (SQL/структура) + LLM-слой (суждение).
Приоритет — LLM: детерминизм только для однозначно вычислимых шагов.

| Инструмент | Детерминированный слой | LLM-слой | Ошибки |
|---|---|---|---|
| `check_requirements_coverage` | SQL: JOIN requirements↔test_cases, weighted coverage, кандидаты пробелов | верификация «реального» покрытия, классификация negative-only/косвенных пробелов | нет данных → ошибка с кодом и сообщением, retry |
| `retrieve_qa_rules` | pgvector (cosine, top_k задаёт агент; tsvector-гибрид не реализован) | формулировка запроса и повторный поиск — агент-LLM | пустой результат → вернуть пустой список + рекомендацию |
| `retrieve_requirements` | pgvector (cosine, top_k задаёт агент) | формулировка запроса и повторный поиск — агент-LLM | пустой результат → вернуть пустой список + рекомендацию |
| `find_duplicate_cases` | SQL: кандидаты дублей по нормализованному названию/содержимому | подтверждение семантических дублей (разные формулировки одной проверки) | — |
| `evaluate_quality_gate` | формальный чек-лист (id, длина, поля, steps с expected_result) | запрещённые/расплывчатые формулировки, чувствительные данные, «реальное» соответствие правилу | невалидный TC → строка с причиной проверки |

SOP каждого инструмента описан в коде (docstring-описание для модели):
что делает, какие аргументы, что возвращает, как интерпретировать результат.

Набор инструментов агента = 5 собственных (`tools=`) + встроенные DeepAgents
(файловая система `ls/read_file/write_file/edit_file/glob/grep`, делегирование `task`;
`execute` — только при sandbox-бэкенде). Навыки инструментами не являются: они лишь
добавляют процедурное знание в промпт. Инструменты не дублируются с навыками:
факты — в RAG, процедуры — в skills.

---

## 6. Память и RAG (Требование 3)

- **pgvector**:
  - `requirements` — метаданные + векторный и текстовый индекс;
  - `test_cases` — артефакты (реляционно);
  - `qa_rule_chunks` — чанки `qa_standarts.md` с эмбеддингами — векторная память правил.
- **RAG-сервис**: embedding (`openai/text-embedding-3-small`) → query → top_k похожих чанков.
- **Агент-ориентированный retrieval**: субагент формулирует запрос, выбирает `top_k` и фильтр
  (например, `scope=api_tests`), решает, нужен ли повторный поиск.
- **Гибридный поиск (`tsvector`) — НЕ РЕАЛИЗОВАН.** В коде (`db/repository.py`) применяется
  только cosine similarity (pgvector `cosine_distance`). Расширение cosine + `tsvector`
  full-text с ре-ранком возможно как улучшение точности для коротких/специфичных запросов,
  но пока не добавлено.
- **Отличие от skills**: RAG отдаёт фактические данные (тексты стандартов/требований);
  skills поставляют процедурное знание («как проверять») и не дублируют retrieval.

---

## 7. Выбор моделей (Требование 1)

- **ModelRouter** — конфигурируемое сопоставление «тип задачи (tier) → модель»
  (`src/qa_agent/llm/router.py`). Модели задаются через `.env`:
  `MODEL_SENIOR` / `MODEL_JUNIOR` / `MODEL_EMBEDDING`; значения по умолчанию —
  `openai/gpt-4o`, `openai/gpt-4o-mini`, `openai/text-embedding-3-small`
  (`src/qa_agent/config.py`). В поставляемом `.env` переопределены на
  `deepseek/deepseek-v4-pro` (senior) и `deepseek/deepseek-v4-flash` (junior).
- В DeepAgents модели передаются экземплярами `langchain_openai.ChatOpenAI`
  (`base_url="https://routerai.ru/api/v1"`); строки вида `openai:...` не используются
  (ведут в OpenAI Responses API).
- Junior (в рантайме `deepseek/deepseek-v4-flash`): извлечение фактов, классификация,
  простые проверки; используется субагентом Standards Analyst.
- Senior (в рантайме `deepseek/deepseek-v4-pro`): аналитика, скоринг, супервизор,
  итоговый отчёт, сложные суждения по покрытию; используется субагентами Coverage
  и TestDesign, а также самим супервизором.
- Per-subagent: модель субагента переопределяется полем `model=` спека
  (Standards Analyst → junior, Coverage/TestDesign → senior; см. `agents/__init__.py`).
- Embeddings: `OpenAIEmbeddings(model="openai/text-embedding-3-small", base_url=...)`,
  размерность 1536, используется для pgvector-RAG.
- **Fallback junior → senior — НЕ РЕАЛИЗОВАН.** При сбое junior-вызова повтор
  выполняется с теми же параметрами (`max_retries` из `ChatOpenAI`), переключения
  на senior-модель нет. Это известное ограничение, не блокирующее штатную работу.

---

## 8. Ветвления и контроль выполнения (Требование 4)

- **Branch 1** (validate): невалидные/пустые входные данные → ранний выход.
  Состояние БД классифицируется (`check_data_availability` → `READY`/`EMPTY`/
  `SCHEMA_MISSING`/`UNAVAILABLE`) и при отсутствии схемы/данных возвращается
  понятный отчёт Error с инструкцией `qa_agent init-db`/`seed` (без сырого SQL).
  Аналогичная классификация (`classify_db_error`) применяется в инструментах.
- **Branch 2** (QA-lead): **LLM-решение** (senior) — метрики как evidence, а не пороговый
  триггер:
  - `Go` → отчёт без подтверждения человека;
  - `Go with risks` / `No-Go` → human approval gate: граф ставится на паузу через
    `interrupt_on` (HumanInTheLoopMiddleware), решение QA-лида возвращается,
    выполнение возобновляется через checkpointer (PostgresSaver).
- Каждый прогон получает уникальный `thread_id` (`<feature>:<rand>`); повторный
  `review` начинает новый прогон. Прерванный прогон возобновляется CLI-командой
  `qa_agent resume <thread_id>` (стриминг `None` из чекпоинта). Подтверждение gate
  можно автоматизировать флагами `--approve`/`--reject`/`--no-input`.
- При недоступном checkpointer (БД офлайн) возобновление между процессами невозможно
  — gate завершается отчётом `NO_GO` «human approval unavailable (БД офлайн)».
- Retry графа ограничен; на узлы и инструменты наложены лимиты.
- Навыки SkillsMiddleware загружаются один раз при старте сессии; при недоступном
  навыке — fallback на статические инструменты и эскалация (не блокирует граф).

---

## 9. Метрики и безопасность (Требование 5)

- **Метрики**: успешность (валидность отчёта), длительность каждой фазы, стоимость
  (токены→рубли), coverage %, TestDesignScore, compliance % — детерминированная
  агрегация LLM-оценок (верифицированное покрытие, классификации, violations).
- **Трассировка**: OpenInference/Phoenix покрывает каждый шаг графа и вызов инструмента.
- **Ограничения**: retry (max 3, экспоненциальный backoff), circuit breaker на инструментах,
  бюджет токенов (`TokenBudgetExceeded` в `CostTracker`; `token_budget` из `.env` прокидывается
  в `run_review` и при превышении прогон завершается отчётом `Error`), лимит шагов графа
  (`recursion_limit`, `RECURSION_LIMIT` из `.env`, по умолчанию 50; при исчерпании — отчёт
  `Error`). Checkpointer (`PostgresSaver`) подключается при доступности БД; при сбое
  подключения прогон откатывается на in-memory граф (graceful fallback) без падения.
- **Защита вывода**: pydantic-схемы, bounded повтор при невалидном JSON,
  проверка запрещённых формулировок, исключение чувствительных данных.

---

## 10. Развёртывание

```yaml
services:
  postgres:   # pgvector/pgvector:pg17 — реляционные таблицы + vector indexes
  phoenix:    # arizephoenix/phoenix — UI наблюдаемости (6006), сборщик трасс
  app:        # qa_agent CLI; init-db → seed → review; skills/ монтируется в образ
```

Конфигурация через `.env`: `ROUTERAI_API_KEY`, модели (senior/junior/embed),
`DATABASE_URL` (checkpointer/PostgresSaver), путь процедурной памяти (`AGENTS.md`),
веса приоритетов, лимиты, пути к данным и отчётам, версии навыков (skills).