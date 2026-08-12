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
from typing import Any, Literal, TypeVar

from openinference.semconv.trace import SpanAttributes
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

_TRACER_NAME = "qa_agent"

T = TypeVar("T")

OpenInferenceSpanKind = Literal["AGENT", "CHAIN", "TOOL", "RETRIEVER", "EMBEDDING", "LLM"]

_OI_SPAN_KIND_ATTR = SpanAttributes.OPENINFERENCE_SPAN_KIND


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
def span(
    name: str,
    attributes: Mapping[str, Any] | None = None,
    kind: OpenInferenceSpanKind = "CHAIN",
) -> Iterator[trace.Span]:
    """Открывает именованный спан с корректным OpenInference-типом и статусом.

    Args:
        name: имя спана (рекомендуется префикс по подсистеме, напр. ``db.``).
        attributes: опциональные атрибуты спана (примитивы OpenTelemetry).
        kind: OpenInference span kind (CHAIN/AGENT/TOOL/RETRIEVER/EMBEDDING/LLM).
            Без него Phoenix классифицирует спан как UNKNOWN.
    """
    attrs = _to_attrs(attributes)
    attrs[_OI_SPAN_KIND_ATTR] = kind
    with get_tracer().start_as_current_span(name, attributes=attrs) as sp:
        try:
            yield sp
            sp.set_status(Status(StatusCode.OK))
        except Exception as exc:
            sp.record_exception(exc)
            sp.set_status(Status(StatusCode.ERROR, str(exc)))
            raise


def traced(
    span_name: str | None = None,
    kind: OpenInferenceSpanKind = "CHAIN",
    **default_attributes: Any,
) -> Callable[[Callable[..., T]], Callable[..., T]]:
    """Декоратор: оборачивает функцию именованным спаном.

    Атрибуты ``code.function`` и ``code.namespace`` проставляются автоматически;
    дополнительные атрибуты можно передать при декорировании. Спан получает
    корректный OpenInference-тип и статус OK/ERROR.
    """
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        name = span_name or func.__name__

        def wrapper(*args: Any, **kwargs: Any) -> T:
            attrs = _to_attrs(default_attributes)
            attrs["code.function"] = func.__name__
            attrs["code.namespace"] = func.__module__
            attrs[_OI_SPAN_KIND_ATTR] = kind
            with get_tracer().start_as_current_span(name, attributes=attrs) as sp:
                try:
                    result = func(*args, **kwargs)
                    sp.set_status(Status(StatusCode.OK))
                    return result
                except Exception as exc:
                    sp.record_exception(exc)
                    sp.set_status(Status(StatusCode.ERROR, str(exc)))
                    raise

        wrapper.__name__ = func.__name__
        wrapper.__doc__ = func.__doc__
        wrapper.__wrapped__ = func  # type: ignore[attr-defined]
        return wrapper

    return decorator


__all__ = ["get_tracer", "span", "traced", "OpenInferenceSpanKind"]
