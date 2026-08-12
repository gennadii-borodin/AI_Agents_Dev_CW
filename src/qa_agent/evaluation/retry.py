"""Retry и circuit breaker для инструментов (M6).

Детерминированный слой инструментов обращается к БД (pgvector) и эмбеддингам;
транзиентные сбои сети/БД покрываются повторными попытками, а при устойчивом
отказе срабатывает circuit breaker, чтобы не «бомбардировать» упавший сервис.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from qa_agent.tools.errors import ToolError
from qa_agent.tracing.spans import span

# Транзиентные исключения, при которых имеет смысл повторить попытку.
_RETRYABLE = (ConnectionError, TimeoutError, OSError)


def _is_retryable(exc: BaseException) -> bool:
    """Повторяем только сетевые/IO-сбои и ошибки БД, не доменные ToolError."""
    if isinstance(exc, ToolError):
        return False
    return isinstance(exc, _RETRYABLE)


def with_retry[T](
    func: Callable[..., T],
    *,
    max_attempts: int = 3,
    backoff_base: float = 0.5,
    sleep: Callable[[float], None] = time.sleep,
) -> Callable[..., T]:
    """Обёртка: повторяет вызов при транзиентных сбоях (експ. backoff)."""

    def wrapper(*args: Any, **kwargs: Any) -> T:
        last_exc: BaseException | None = None
        for attempt in range(max(1, max_attempts)):
            with span(
                "resilience.retry",
                {
                    "resilience.function": func.__name__,
                    "resilience.attempt": attempt + 1,
                    "resilience.max_attempts": max(1, max_attempts),
                },
            ) as sp:
                try:
                    return func(*args, **kwargs)
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
                    if not _is_retryable(exc) or attempt == max_attempts - 1:
                        sp.set_attribute("resilience.retryable", False)
                        break
                    sp.set_attribute("resilience.retryable", True)
                    sleep(backoff_base * (2**attempt))
        assert last_exc is not None
        raise last_exc

    wrapper.__name__ = getattr(func, "__name__", "wrapped")
    return wrapper


class CircuitBreakerOpenError(RuntimeError):
    """Исключение, когда circuit breaker разомкнут (сервис недоступен)."""


class CircuitBreaker:
    """Простой circuit breaker: открывается после N последовательных сбоев."""

    def __init__(self, failure_threshold: int = 5, reset_timeout: float = 30.0) -> None:
        self.failure_threshold = failure_threshold
        self.reset_timeout = reset_timeout
        self._failures = 0
        self._opened_at: float | None = None

    def allow(self) -> bool:
        """Пропускать ли вызов (закрыт ли breaker)."""
        if self._opened_at is None:
            return True
        if time.monotonic() - self._opened_at >= self.reset_timeout:
            self._failures = 0
            self._opened_at = None
            return True
        return False

    def _record_failure(self) -> None:
        self._failures += 1
        if self._failures >= self.failure_threshold:
            self._opened_at = time.monotonic()

    def _record_success(self) -> None:
        self._failures = 0
        self._opened_at = None

    def __call__[T](self, func: Callable[..., T]) -> Callable[..., T]:
        """Декорирует функцию: блокирует вызовы при открытом breaker."""

        def wrapper(*args: Any, **kwargs: Any) -> T:
            if not self.allow():
                with span(
                    "resilience.circuit_breaker",
                    {
                        "resilience.function": func.__name__,
                        "resilience.circuit_open": True,
                    },
                ):
                    raise CircuitBreakerOpenError(
                        "Circuit breaker открыт: сервис недоступен, повторите позже."
                    )
            with span(
                "resilience.circuit_breaker",
                {"resilience.function": func.__name__, "resilience.circuit_open": False},
            ) as sp:
                try:
                    result = func(*args, **kwargs)
                except Exception:  # noqa: BLE001
                    self._record_failure()
                    sp.set_attribute("resilience.result", "failure")
                    raise
                self._record_success()
                sp.set_attribute("resilience.result", "success")
                return result

        wrapper.__name__ = getattr(func, "__name__", "wrapped")
        return wrapper


@dataclass
class ResilienceConfig:
    """Параметры устойчивости инструментов."""

    max_attempts: int = 3
    backoff_base: float = 0.5
    failure_threshold: int = 5
    reset_timeout: float = 30.0


def make_resilient[T](
    func: Callable[..., T],
    config: ResilienceConfig | None = None,
    *,
    sleep: Callable[[float], None] = time.sleep,
) -> Callable[..., T]:
    """Собирает retry + circuit breaker вокруг функции инструмента."""
    cfg = config or ResilienceConfig()
    breaker = CircuitBreaker(
        failure_threshold=cfg.failure_threshold, reset_timeout=cfg.reset_timeout
    )
    return breaker(
        with_retry(
            func,
            max_attempts=cfg.max_attempts,
            backoff_base=cfg.backoff_base,
            sleep=sleep,
        )
    )


__all__ = [
    "CircuitBreaker",
    "CircuitBreakerOpenError",
    "ResilienceConfig",
    "make_resilient",
    "with_retry",
]
