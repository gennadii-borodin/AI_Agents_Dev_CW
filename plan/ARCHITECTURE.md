# Архитектура — QA Review Agent

## 1. Обзор

Агентная система для комплексного QA-review фичи (кейс 21): покрытие требований,
качество тест-дизайна и соответствие стандартам QA. Оркестрация — LangGraph,
паттерн «супервизор + три специализированных субагента». Субагенты построены на
DeepAgents с нативным механизмом skills: пакеты `SKILL.md` подгружаются узлом
`[skill-loader]`, их `#!python`-блоки компилируются в инструменты function calling.
Каждый субагент работает по циклу **Reason → Act → Observe** (ReAct).

---

## 2. Схема системы

```
                          CLI:  python -m qa_agent review --feature online-store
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
        ┃  [supervisor.plan]   модель: senior  ── маршрутизация задач                 ┃
        ┃       ↓                                                                     ┃
        ┃  [skill-loader]  DeepAgents skills: load_skill → инструкции + tools          ┃
        ┃       ↓                                                                     ┃
        ┃  [fan-out] три субагента (DeepAgents) параллельно (ReAct: Reason/Act/Observe)┃
        ┃       ├─ 1) Coverage Analyst   (senior)   ── матрица REQ→TC, weighted cov.  ┃
        ┃       ├─ 2) TestDesign Analyst (senior)   ── техники дизайна, TestDesignScore┃
        ┃       └─ 3) Standards Analyst  (junior+RAG) ── правила qa_standarts → violations┃
        ┃       ↓                                                                     ┃
        ┃  [fan-in: aggregation] → [QA-lead: метрики, risk, рекомендация (branch 2)]  ┃
        ┃       → No-Go / Go-with-risks ──→ human approval gate                       ┃
        ┃       → [output validation + bounded retry] → [final report]                ┃
        ┗━━━┳━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━┛
            │              │               │                 │
   ┌────────▼───────┐ ┌────▼──────────┐ ┌───▼─────────┐ ┌────▼─────────────┐
   │ TOOLS (function calling)                           │ MONITORING       │
   │ static: SQL / RAG (см. §5)                         │ Arize Phoenix    │
   │ dynamic: tools из DeepAgents skills                │ (OpenInference)  │
   │   (`#!python`-блоки SKILL.md)                       │  трассы по узлам │
   │                                                    │  метрики/стоимость│
   └─────────────────────────────────┬──────────────────┴──────────────────┘
                                     │
        ┌────────────────────────────▼───────────────────────────────┐
        │  SKILL REGISTRY (DeepAgents)   skills/<имя>/SKILL.md        │
        │  name · description · version · инструкции + python-tools  │
        └────────────────────────────────────────────────────────────┘
                                     │
        ┌────────────────────────────▼───────────────────────────────┐
        │   LLM Model Router  →  RouterAI (https://routerai.ru/api/v1)  │
        │   senior : openai/gpt-4o            (анализ, скоринг, supervise) │
        │   junior : openai/gpt-4o-mini       (извлечение, классификация)  │
        │   embed  : openai/text-embedding-3-small (RAG)                     │
        └───────────────────────────────────────────────────────────────────┘
```

---

## 3. Компоненты

| Компонент | Ответственность |
|---|---|
| **Loader & Ingestion** | Чтение CSV/Markdown, маппинг в pydantic-модели, загрузка в Postgres + эмбеддинги в pgvector |
| **StateGraph** | Управляемый граф: фазы выполнения, ветвления, переходы между узлами |
| **Supervisor** | Reason: планирование подзадач; Act: делегирование субагентам; Observe: оценка результатов, решение о следующем шаге |
| **DeepAgents skill loader** | Подгрузка `skills/<name>/SKILL.md`: инструкции в промпт, `#!python`-блоки → инструменты; фиксация `version` навыка |
| **Coverage Analyst** | Матрица трассировки REQ→TC, weighted coverage, выявление пробелов |
| **Test Design Analyst** | Оценка техник тест-дизайна, расчёт TestDesignScore, слабые/дублирующие тесты |
| **Standards Analyst** | Проверка артефактов по реестру правил (RAG по `qa_standarts.md`), violations с привязкой к rule_id |
| **QA-lead node** | Агрегация метрик, residual risk, рекомендация Go/Go-with-risks/No-Go |
| **Output validation** | Pydantic-валидация отчётов, повторная попытка при невалидном выводе, проверка запрещённых формулировок |

---

## 4. Цикл Reason → Act → Observe

Перед циклом узел `[skill-loader]` подгружает нужные навыки (`load_skill`):
инструкции попадают в системный промпт агента, `#!python`-блоки компилируются
в инструменты, доступные через function calling.

На уровне каждого субагента:
1. **Reason** — модель формулирует, что нужно проверить и какой инструмент/запрос использовать;
2. **Act** — вызов инструмента через function calling (SQL-запрос / RAG-поиск / проверка правил);
3. **Observe** — модель получает результат инструмента, анализирует его и либо вызывает следующий
   инструмент, либо формирует финальный структурированный ответ.

На уровне супервизора:
- **Reason**: декомпозиция задачи на 3 специализированных анализа + оценка полноты;
- **Act**: fan-out — параллельный запуск субагентов;
- **Observe**: сбор результатов, расчёт метрик, ветвление по риску и решение
  (финализировать / эскалировать человеку / повторить — ограниченно).

---

## 5. Инструменты (function calling)

| Инструмент | Логика | Ошибки |
|---|---|---|
| `check_requirements_coverage` | SQL: JOIN requirements↔test_cases, weighted coverage, пробелы | нет данных → ошибка с кодом и сообщением, retry |
| `retrieve_qa_rules` | pgvector (cosine + опц. tsvector hybrid, top_k задаёт агент) | пустой результат → вернуть пустой список + рекомендацию |
| `find_duplicate_cases` | SQL: нормализованные названия/содержимое — кандидаты дублей | — |
| `evaluate_quality_gate` | Детерминированные правила + LLM-проверка слабых мест | невалидный TC → строка с причиной проверки |

SOP каждого инструмента описан в коде (docstring-описание для модели):
что делает, какие аргументы, что возвращает, как интерпретировать результат.

Часть инструментов поставляется динамически через DeepAgents skills: `#!python`-блоки
из `SKILL.md` компилируются в инструменты и регистрируются при загрузке навыка.
Статические (SQL/RAG) и skill-инструменты не дублируются: факты — в RAG, процедуры — в skills.

---

## 6. Память и RAG (Требование 3)

- **pgvector**:
  - `requirements` — метаданные + векторный и текстовый индекс;
  - `test_cases` — артефакты (реляционно);
  - `qa_rule_chunks` — чанки `qa_standarts.md` с эмбеддингами — векторная память правил.
- **RAG-сервис**: embedding (`openai/text-embedding-3-small`) → query → top_k похожих чанков.
- **Агент-ориентированный retrieval**: субагент формулирует запрос, выбирает `top_k` и фильтр
  (например, `scope=api_tests`), решает, нужен ли повторный поиск.
- **Гибридный поиск (опционально)**: cosine similarity + `tsvector` full-text с взвешиванием
  и ре-ранком — повышает точность для коротких/специфичных запросов.
- **Отличие от skills**: RAG отдаёт фактические данные (тексты стандартов/требований);
  skills поставляют процедурное знание («как проверять») и не дублируют retrieval.

---

## 7. Выбор моделей (Требование 1)

- **ModelRouter** — конфигурируемое сопоставление «тип задачи → модель».
- Junior (`openai/gpt-4o-mini`): извлечение фактов, классификация, простые проверки.
- Senior (`openai/gpt-4o`): аналитика, скоринг, супервизор, итоговый отчёт,
  сложные суждения по покрытию.
- Fallback: сбой junior → повтор на senior (ограниченное число попыток).
- Embeddings: `openai/text-embedding-3-small`.

---

## 8. Ветвления и контроль выполнения (Требование 4)

- **Branch 1** (validate): невалидные/пустые входные данные → ранний выход.
- **Branch 2** (QA-lead): по метрикам выбирается рекомендация:
  - `Go` → отчёт без подтверждения человека;
  - `Go with risks` / `No-Go` → human approval gate (передача QA-лиду).
- Retry графа ограничен; на узлы и инструменты наложены лимиты.
- Узел `skill-loader` расположен между `supervisor.plan` и fan-out; при недоступном
  навыке — fallback на статические инструменты и эскалация (не блокирует граф).

---

## 9. Метрики и безопасность (Требование 5)

- **Метрики**: успешность (валидность отчёта), длительность каждой фазы, стоимость
  (токены→рубли), coverage %, TestDesignScore, compliance %.
- **Трассировка**: OpenInference/Phoenix покрывает каждый шаг графа и вызов инструмента.
- **Ограничения**: retry (max 3, экспоненциальный backoff), circuit breaker на инструментах,
  бюджет токенов/стоимости, recursion limit.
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
веса приоритетов, лимиты, пути к данным и отчётам, версии навыков (skills).