"""Явная трассировка (спаны) поверх OpenTelemetry для Phoenix.

Авто-инструментация (LangChain/OpenAI) покрывает LLM- и эмбеддинг-вызовы,
но детерминированные операции — обращения к БД (pgvector), сидирование,
оркестрация графа, запись отчёта и устойчивость инструментов (retry/circuit
breaker) — остаются «невидимыми» для наблюдаемости. Этот модуль даёт лёгкие
именованные спаны для таких активностей. При отсутствии зарегистрированного
провайдера (setup_tracing не вызван) спаны становятся no-op и не дают
накладных расходов.
"""

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from typing import Any, TypeVar

from opentelemetry import trace

_TRACER_NAME = "qa_agent"

T = TypeVar("T")


def get_tracer() -> trace.Tracer:
    """Возвращает глобальный трейсер приложения (провайдер задаётся в setup_tracing)."""
    return trace.get_tracer(_TRACER_NAME)


def _to_attrs(attributes: Mapping[str, Any] | None) -> dict[str, Any]:
    """Оставляет только сериализуемые в OTel примитивы; списки — из примитивов."""
    if not attributes:
        return {}
    cleaned: dict[str, Any] = {}
    for key, value in attributes.items():
        is_scalar = isinstance(value, (str, bool, int, float)) or value is None
        is_primitive_list = isinstance(value, list) and all(
            isinstance(v, (str, bool, int, float)) for v in value
        )
        if is_scalar or is_primitive_list:
            cleaned[key] = value
    return cleaned


@contextmanager
def span(name: str, attributes: Mapping[str, Any] | None = None) -> Iterator[trace.Span]:
    """Открывает именованный спан; исключения фиксируются SDK автоматически.

    Args:
        name: имя спана (рекомендуется префикс по подсистеме, напр. ``db.``).
        attributes: опциональные атрибуты спана (примитивы OpenTelemetry).
    """
    with get_tracer().start_as_current_span(name, attributes=_to_attrs(attributes)) as sp:
        yield sp


def traced(
    span_name: str | None = None,
    **default_attributes: Any,
) -> Callable[[Callable[..., T]], Callable[..., T]]:
    """Декоратор: оборачивает функцию именованным спаном.

    Атрибуты ``code.function`` и ``code.namespace`` проставляются автоматически;
    дополнительные атрибуты можно передать при декорировании.
    """
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        name = span_name or func.__name__

        def wrapper(*args: Any, **kwargs: Any) -> T:
            attrs = _to_attrs(default_attributes)
            attrs["code.function"] = func.__name__
            attrs["code.namespace"] = func.__module__
            with get_tracer().start_as_current_span(name, attributes=attrs):
                return func(*args, **kwargs)

        wrapper.__name__ = func.__name__
        wrapper.__doc__ = func.__doc__
        wrapper.__wrapped__ = func  # type: ignore[attr-defined]
        return wrapper

    return decorator


__all__ = ["get_tracer", "span", "traced"]
