"""Инструмент: формальная проверка quality-gate тест-кейсов."""

import re

from qa_agent.db.repository import classify_db_error, fetch_test_cases
from qa_agent.db.schema import get_engine
from qa_agent.models.results import QualityGateCheck, QualityGateResult
from qa_agent.models.test_cases import TestCase
from qa_agent.tools.errors import ToolError

TITLE_LIMIT = 120
_ID_PATTERN = r"^TC-[A-Z0-9-]+$"
_FORBIDDEN_SUBSTRINGS = (
    "должно работать",
    "как ожидается",
    "всё ок",
    "система работает корректно",
)


def evaluate_test_case(tc: TestCase) -> QualityGateCheck:
    """Формальный чек-лист тест-кейса (детерминированный слой).

    Проверяет формат id, длину названия, наличие обязательных полей и шагов
    с ожидаемым результатом. Семантические проверки (запрещённые/расплывчатые
    формулировки, чувствительные данные) — за LLM-слоем.

    Args:
        tc: тест-кейс.

    Returns:
        QualityGateCheck с флагами и списком найденных проблем.
    """
    issues: list[str] = []
    id_valid = bool(_ID_PATTERN) and bool(re.fullmatch(_ID_PATTERN, tc.test_case_id))
    if not id_valid:
        issues.append("Некорректный формат id тест-кейса.")

    title_within_limit = len(tc.title) <= TITLE_LIMIT
    if not title_within_limit:
        issues.append(f"Название длиннее лимита {TITLE_LIMIT} символов.")

    required_fields_present = bool(
        tc.title.strip() and tc.steps.strip() and tc.expected_result.strip()
    )
    if not required_fields_present:
        issues.append("Отсутствуют обязательные поля (title/steps/expected_result).")

    steps_have_expected = bool(tc.expected_result.strip()) and bool(tc.steps.strip())
    if not steps_have_expected:
        issues.append("Шаги не содержат ожидаемого результата.")

    blob = f"{tc.title} {tc.description} {tc.steps} {tc.expected_result}".lower()
    forbidden = [phrase for phrase in _FORBIDDEN_SUBSTRINGS if phrase in blob]
    if forbidden:
        issues.append(f"Обнаружены запрещённые формулировки: {', '.join(forbidden)}.")

    return QualityGateCheck(
        test_case_id=tc.test_case_id,
        id_valid=id_valid,
        title_within_limit=title_within_limit,
        required_fields_present=required_fields_present,
        steps_have_expected_result=steps_have_expected,
        issues=issues,
    )


def evaluate_quality_gate(test_cases: list[TestCase] | None = None) -> QualityGateResult:
    """Проверяет quality-gate по набору тест-кейсов.

    SOP для агента: вернуть число прошедших/не прошедших и детали по каждому TC;
    семантику (запрещённые фразы, чувствительные данные) доверить LLM-слою.

    Args:
        test_cases: тест-кейсы; если None — загружаются из БД.

    Raises:
        ToolError: при сбое БД (код ``gate.db_error``).
    """
    if test_cases is None:
        try:
            test_cases = fetch_test_cases(get_engine())
        except Exception as exc:  # noqa: BLE001
            _category, message = classify_db_error(exc)
            raise ToolError("gate.db_error", message) from exc

    checks = [evaluate_test_case(tc) for tc in test_cases]
    # P2: агенту возвращаем только проваленные проверки — полный список (до 120
    # ТК) вздувал контекст и триггерил «Tool result too large» → дозагрузку файла.
    failed_checks = [c for c in checks if c.issues]
    passed = len(checks) - len(failed_checks)
    return QualityGateResult(
        evaluated=len(checks),
        passed=passed,
        failed=len(failed_checks),
        checks=failed_checks,
    )
