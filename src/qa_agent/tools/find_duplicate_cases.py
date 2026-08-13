"""Инструмент: поиск кандидатов на дублирование тест-кейсов."""

import re

from sqlalchemy import Engine

from qa_agent.db.repository import classify_db_error, fetch_test_cases
from qa_agent.db.schema import get_engine
from qa_agent.models.results import DuplicateCandidate
from qa_agent.models.test_cases import TestCase
from qa_agent.tools.errors import ToolError

_TOKEN_RE = re.compile(r"[a-zа-я0-9]+", re.IGNORECASE)
_JACCARD_THRESHOLD = 0.5
_TITLE_SIMILARITY = 0.85
# Ограничение числа возвращаемых кандидатов (P2): для 120 ТК попарно — тысячи
# пар; агенту достаточно топ-N по similarity, иначе результат «too large»
# сохраняется в файл и дочитывается, вздувая контекст.
_MAX_DUPLICATE_CANDIDATES = 25


def normalize_title(title: str) -> str:
    """Нормализует название: нижний регистр, без пунктуации, схлопнутые пробелы."""
    cleaned = re.sub(r"[^\w\s]", " ", title.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def _tokens(text: str) -> set[str]:
    """Множество токенов для оценки пересечения содержимого."""
    return set(_TOKEN_RE.findall(text.lower()))


def _jaccard(left: set[str], right: set[str]) -> float:
    """Коэффициент Жаккара между множествами токенов."""
    if not left and not right:
        return 0.0
    return len(left & right) / len(left | right)


def find_duplicate_candidates(
    test_cases: list[TestCase],
    threshold: float = _JACCARD_THRESHOLD,
) -> list[DuplicateCandidate]:
    """Находит кандидатов на дубли среди тест-кейсов (детерминированный слой).

    Точное совпадение нормализованных названий — similarity 1.0; иначе
    сравниваются токены шагов/описаний по Жаккару. Подтверждение семантических
    дублей (разные формулировки одной проверки) — за LLM-слоем.

    Args:
        test_cases: тест-кейсы фичи.
        threshold: порог Жаккара для кандидата.

    Returns:
        Список DuplicateCandidate, отсортированный по убыванию similarity.
    """
    norm = {tc.test_case_id: normalize_title(tc.title) for tc in test_cases}
    tokens = {
        tc.test_case_id: _tokens(f"{tc.steps} {tc.description} {tc.expected_result}")
        for tc in test_cases
    }
    ids = [tc.test_case_id for tc in test_cases]
    candidates: list[DuplicateCandidate] = []

    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = ids[i], ids[j]
            if norm[a] and norm[a] == norm[b]:
                candidates.append(
                    DuplicateCandidate(
                        case_a=a, case_b=b, similarity=1.0, reason="Совпадение названий"
                    )
                )
                continue
            score = _jaccard(tokens[a], tokens[b])
            if score >= threshold:
                candidates.append(
                    DuplicateCandidate(
                        case_a=a,
                        case_b=b,
                        similarity=round(score, 3),
                        reason="Высокое пересечение шагов/описания",
                    )
                )

    candidates.sort(key=lambda c: c.similarity, reverse=True)
    if len(candidates) > _MAX_DUPLICATE_CANDIDATES:
        candidates = candidates[:_MAX_DUPLICATE_CANDIDATES]
    return candidates


def find_duplicate_cases(
    engine: Engine | None = None,
    threshold: float = _JACCARD_THRESHOLD,
) -> list[DuplicateCandidate]:
    """Ищет дубли тест-кейсов по данным из БД.

    SOP для агента: вернуть кандидатов; семантическое подтверждение дублей —
    за LLM-слоем.

    Args:
        engine: SQLAlchemy-движок; по умолчанию из настроек.
        threshold: порог Жаккара.

    Raises:
        ToolError: при сбое БД (код ``duplicates.db_error``).
    """
    try:
        target = engine or get_engine()
        test_cases = fetch_test_cases(target)
    except Exception as exc:  # noqa: BLE001
        _category, message = classify_db_error(exc)
        raise ToolError("duplicates.db_error", message) from exc
    return find_duplicate_candidates(test_cases, threshold=threshold)
