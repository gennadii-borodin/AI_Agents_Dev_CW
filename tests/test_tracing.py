"""Тесты настройки трассировки Phoenix."""

import pytest

import qa_agent.tracing as tracing


def test_setup_tracing_idempotent(monkeypatch: pytest.MonkeyPatch) -> None:
    """Повторный вызов setup_tracing не регистрирует инструменторы заново."""
    calls: dict[str, int] = {
        "provider": 0,
        "exporter": 0,
        "batch": 0,
        "langchain": 0,
        "set_global": 0,
    }

    class _Provider:
        def __init__(self, *args: object, **kwargs: object) -> None:
            calls["provider"] += 1

        def add_span_processor(self, _: object, **kwargs: object) -> None:
            pass

    class _Exporter:
        def __init__(self, *args: object, **kwargs: object) -> None:
            calls["exporter"] += 1

    class _Batch:
        def __init__(self, *args: object, **kwargs: object) -> None:
            calls["batch"] += 1

    class _LangChainInstrumentor:
        def instrument(self) -> None:
            calls["langchain"] += 1

    def fake_set_tracer_provider(_: object) -> None:
        calls["set_global"] += 1

    monkeypatch.setattr("phoenix.otel.TracerProvider", _Provider)
    monkeypatch.setattr("phoenix.otel.HTTPSpanExporter", _Exporter)
    monkeypatch.setattr(tracing, "BatchSpanProcessor", _Batch)
    monkeypatch.setattr(
        "openinference.instrumentation.langchain.LangChainInstrumentor", _LangChainInstrumentor
    )
    monkeypatch.setattr("opentelemetry.trace.set_tracer_provider", fake_set_tracer_provider)
    monkeypatch.setattr(tracing, "_registered", False)

    tracing.setup_tracing()
    tracing.setup_tracing()
    assert calls["provider"] == 1
    assert calls["exporter"] >= 1
    assert calls["batch"] == 1
    assert calls["langchain"] == 1
    assert calls["set_global"] == 1
