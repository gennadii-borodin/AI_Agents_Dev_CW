"""Тесты метрик, устойчивости инструментов и валидации вывода (M6)."""

from typing import Any

import pytest

from qa_agent.evaluation.metrics import (
    CostTracker,
    CostTrackingCallback,
    RunCost,
    TokenBudgetExceeded,
)
from qa_agent.evaluation.retry import (
    CircuitBreaker,
    CircuitBreakerOpenError,
    ResilienceConfig,
    make_resilient,
    with_retry,
)
from qa_agent.evaluation.validation import (
    FORBIDDEN_PHRASES,
    ValidationIssue,
    find_forbidden_phrases,
    is_report_valid,
    validate_release_report,
)
from qa_agent.models.report import ReleaseDecision, ReleaseReport
from qa_agent.tools.errors import ToolError

# --- metrics ---------------------------------------------------------------


def test_cost_tracker_accumulates() -> None:
    """CostTracker суммирует токены и оценивает стоимость."""
    tracker = CostTracker()
    tracker.add("openai/gpt-4o", 1_000_000, 1_000_000)
    snapshot = tracker.snapshot()
    assert snapshot.prompt_tokens == 1_000_000
    assert snapshot.completion_tokens == 1_000_000
    assert snapshot.calls == 1
    # gpt-4o: $5 input + $15 output за 1M.
    assert snapshot.cost_usd == pytest.approx(20.0, rel=1e-6)


def test_cost_tracker_reset() -> None:
    """reset очищает накопленные метрики."""
    tracker = CostTracker()
    tracker.add("openai/gpt-4o-mini", 100, 100)
    tracker.reset()
    assert tracker.snapshot() == RunCost()


def test_cost_callback_reads_usage() -> None:
    """CostTrackingCallback извлекает токены из ответа LLM."""

    class _FakeResponse:
        response_metadata: dict[str, Any] = {"model": "openai/gpt-4o"}
        llm_output: dict[str, Any] = {
            "token_usage": {"prompt_tokens": 10, "completion_tokens": 20}
        }

    tracker = CostTracker()
    cb = CostTrackingCallback(tracker)
    cb.on_llm_end(_FakeResponse())
    snap = tracker.snapshot()
    assert snap.prompt_tokens == 10
    assert snap.completion_tokens == 20
    assert snap.calls == 1


def test_cost_callback_usage_metadata() -> None:
    """Поддерживается usage_metadata (новый формат langchain)."""

    class _FakeResponse:
        response_metadata: dict[str, Any] = {"model": "openai/gpt-4o-mini"}
        llm_output: dict[str, Any] | None = None
        usage_metadata: dict[str, Any] = {
            "input_tokens": 5,
            "output_tokens": 7,
        }

    tracker = CostTracker()
    CostTrackingCallback(tracker).on_llm_end(_FakeResponse())
    snap = tracker.snapshot()
    assert snap.prompt_tokens == 5
    assert snap.completion_tokens == 7


def test_cost_tracker_budget_exceeded_flag() -> None:
    """Превышение бюджета помечается флагом is_exceeded без raise из add()."""
    tracker = CostTracker(token_budget=100)
    tracker.add("openai/gpt-4o", 60, 30)  # 90 <= 100, ок
    assert tracker.is_exceeded() is False
    tracker.add("openai/gpt-4o", 50, 50)  # 190 > 100
    assert tracker.is_exceeded() is True


def test_cost_tracking_callback_raises_on_budget_exceeded() -> None:
    """Callback бросает TokenBudgetExceeded при превышении бюджета (per-LLM-call)."""

    class _FakeResponse:
        response_metadata: dict[str, Any] = {"model": "openai/gpt-4o"}
        llm_output: dict[str, Any] = {
            "token_usage": {"prompt_tokens": 10, "completion_tokens": 20}
        }

    tracker = CostTracker(token_budget=1)
    cb = CostTrackingCallback(tracker)
    with pytest.raises(TokenBudgetExceeded):
        cb.on_llm_end(_FakeResponse())
    assert tracker.is_exceeded() is True


def test_cost_tracking_callback_no_raise_within_budget() -> None:
    """В рамках бюджета callback не бросает исключение."""

    class _FakeResponse:
        response_metadata: dict[str, Any] = {"model": "openai/gpt-4o"}
        llm_output: dict[str, Any] = {
            "token_usage": {"prompt_tokens": 5, "completion_tokens": 5}
        }

    tracker = CostTracker(token_budget=100)
    cb = CostTrackingCallback(tracker)
    cb.on_llm_end(_FakeResponse())  # не должно бросать
    assert tracker.is_exceeded() is False


def test_cost_tracking_callback_sets_raise_error() -> None:
    """Callback настроен на проброс исключений (raise_error=True)."""
    tracker = CostTracker()
    assert CostTrackingCallback(tracker).raise_error is True


def test_cost_tracker_no_budget_is_unbounded() -> None:
    """Без бюджета накопление не ограничено."""
    tracker = CostTracker()
    tracker.add("openai/gpt-4o", 10_000_000, 10_000_000)
    assert tracker.is_exceeded() is False


def test_cost_tracker_set_budget() -> None:
    """set_budget включает контроль лимита."""
    tracker = CostTracker()
    tracker.add("openai/gpt-4o", 10, 10)
    tracker.set_budget(5)
    assert tracker.token_budget == 5
    assert tracker.is_exceeded() is True


# --- retry / circuit breaker ---------------------------------------------


def test_with_retry_succeeds_first_try() -> None:
    """При успехе с первой попытки retry не повторяет."""
    calls = {"n": 0}

    def op() -> int:
        calls["n"] += 1
        return 42

    assert with_retry(op, max_attempts=3, sleep=lambda _: None)() == 42
    assert calls["n"] == 1


def test_with_retry_retries_transient_then_succeeds() -> None:
    """Retry повторяет при транзиентном сбое и завершается успехом."""
    state = {"n": 0}

    def op() -> str:
        state["n"] += 1
        if state["n"] < 3:
            raise ConnectionError("timeout")
        return "ok"

    result = with_retry(op, max_attempts=5, sleep=lambda _: None)()
    assert result == "ok"
    assert state["n"] == 3


def test_with_retry_gives_up_after_max() -> None:
    """Retry исчерпывает попытки и пробрасывает последнюю ошибку."""
    state = {"n": 0}

    def op() -> str:
        state["n"] += 1
        raise TimeoutError("down")

    with pytest.raises(TimeoutError):
        with_retry(op, max_attempts=3, sleep=lambda _: None)()
    assert state["n"] == 3


def test_with_retry_skips_non_transient() -> None:
    """Retry не повторяет доменные ToolError."""
    state = {"n": 0}

    def op() -> str:
        state["n"] += 1
        raise ToolError("BAD", "неверно")

    with pytest.raises(ToolError):
        with_retry(op, max_attempts=3, sleep=lambda _: None)()
    assert state["n"] == 1


def test_circuit_breaker_opens_and_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    """После N сбоев breaker открывается и блокирует вызовы."""
    clock = {"t": 0.0}
    monkeypatch.setattr("qa_agent.evaluation.retry.time.monotonic", lambda: clock["t"])

    breaker = CircuitBreaker(failure_threshold=2, reset_timeout=10.0)

    @breaker
    def op() -> int:
        raise RuntimeError("boom")

    for _ in range(2):
        with pytest.raises(RuntimeError):
            op()
    assert breaker.allow() is False
    with pytest.raises(CircuitBreakerOpenError):
        op()


def test_circuit_breaker_resets_after_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """По истечении reset_timeout breaker снова пропускает вызовы."""
    clock = {"t": 0.0}
    monkeypatch.setattr("qa_agent.evaluation.retry.time.monotonic", lambda: clock["t"])

    breaker = CircuitBreaker(failure_threshold=1, reset_timeout=5.0)

    @breaker
    def op() -> int:
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        op()
    assert breaker.allow() is False
    clock["t"] = 6.0
    assert breaker.allow() is True


def test_make_resilient_combines(monkeypatch: pytest.MonkeyPatch) -> None:
    """make_resilient оборачивает функцию retry + breaker."""
    state = {"n": 0}

    def op() -> str:
        state["n"] += 1
        if state["n"] < 2:
            raise OSError("io")
        return "done"

    wrapped = make_resilient(
        op, ResilienceConfig(max_attempts=3, failure_threshold=5), sleep=lambda _: None
    )
    assert wrapped() == "done"
    assert state["n"] == 2


# --- validation -----------------------------------------------------------


def test_find_forbidden_phrases_case_insensitive() -> None:
    """Поиск запрещённых фраз регистронезависим и по подстроке."""
    found = find_forbidden_phrases("I think we should Maybe retry")
    assert "i think" in found
    assert "maybe" in found


def test_validate_no_go_requires_human_approval() -> None:
    """No-Go без подтверждения человека — ошибка валидации."""
    report = ReleaseReport(
        feature="f",
        decision=ReleaseDecision.NO_GO,
        needs_human_approval=False,
        rationale="Критические нарушения.",
    )
    issues = validate_release_report(report)
    assert any(
        i.severity == "error" and i.field == "needs_human_approval" for i in issues
    )
    assert is_report_valid(report) is False


def test_validate_forbidden_phrase_warning() -> None:
    """Запрещённая фраза в rationale — warning, не блокирующий error."""
    report = ReleaseReport(
        feature="f",
        decision=ReleaseDecision.GO,
        rationale="I think coverage is fine.",
    )
    issues = validate_release_report(report)
    assert any(
        i.severity == "warning" and "запрещённые" in i.message.lower() for i in issues
    )
    assert is_report_valid(report) is True


def test_validate_clean_report_ok() -> None:
    """Корректный отчёт Go не содержит ошибок."""
    report = ReleaseReport(
        feature="f",
        decision=ReleaseDecision.GO,
        rationale="Покрытие и стандарты в норме.",
    )
    assert validate_release_report(report) == []
    assert is_report_valid(report) is True


def test_validate_error_report_needs_rationale() -> None:
    """Отчёт об ошибке без rationale — error."""
    report = ReleaseReport(feature="f", decision=ReleaseDecision.ERROR, rationale="")
    issues = validate_release_report(report)
    assert any(
        i.severity == "error" and i.field == "rationale" for i in issues
    )


def test_forbidden_phrases_non_empty() -> None:
    """Список запрещённых фраз задан."""
    assert len(FORBIDDEN_PHRASES) > 0
    assert ValidationIssue is not None
