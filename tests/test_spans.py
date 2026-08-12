"""Тесты явной трассировки (spans) поверх OpenTelemetry."""

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import qa_agent.tracing.spans as spans


@pytest.fixture()
def tracer_exporter(monkeypatch: pytest.MonkeyPatch) -> tuple[trace.Tracer, InMemorySpanExporter]:
    """Подменяет get_tracer in-memory провайдером и возвращает (tracer, exporter)."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("test")
    monkeypatch.setattr(spans, "get_tracer", lambda: tracer)
    return tracer, exporter


def test_traced_decorator_emits_span(
    tracer_exporter: tuple[trace.Tracer, InMemorySpanExporter],
) -> None:
    """Декоратор создаёт именованный спан с атрибутами кода."""

    @spans.traced("unit.sample", label="x")
    def sample() -> int:
        return 7

    assert sample() == 7
    finished = tracer_exporter[1].get_finished_spans()
    assert len(finished) == 1
    span = finished[0]
    assert span.name == "unit.sample"
    assert span.attributes is not None
    assert span.attributes.get("label") == "x"
    assert span.attributes.get("code.function") == "sample"


def test_span_context_records_exception(
    tracer_exporter: tuple[trace.Tracer, InMemorySpanExporter],
) -> None:
    """Контекстный менеджер span фиксирует исключение как ошибку."""
    with pytest.raises(ValueError), spans.span("unit.fail"):
        raise ValueError("boom")

    finished = tracer_exporter[1].get_finished_spans()
    assert len(finished) == 1
    assert finished[0].name == "unit.fail"
    assert finished[0].status.status_code.name == "ERROR"


def test_to_attrs_filters_non_primitive() -> None:
    """Вспомогательная фильтрация отбрасывает несериализуемые значения."""
    cleaned = spans._to_attrs(
        {
            "ok": 1,
            "text": "a",
            "bad": {"x": 1},
            "obj": object(),
            "lst": [1, "b"],
            "bad_lst": [object()],
        }
    )
    assert cleaned == {"ok": 1, "text": "a", "lst": [1, "b"]}
