"""Тесты настройки трассировки Phoenix."""

import pytest

import qa_agent.tracing as tracing


def test_setup_tracing_idempotent(monkeypatch: pytest.MonkeyPatch) -> None:
    """Повторный вызов setup_tracing не регистрирует инструменторы заново."""
    calls: dict[str, int] = {"register": 0, "langchain": 0, "openai": 0, "processor": 0}

    class _Provider:
        def add_span_processor(self, _: object, **kwargs: object) -> None:
            calls["processor"] += 1

    def fake_register(**_: object) -> object:
        calls["register"] += 1
        return _Provider()

    class _LangChainInstrumentor:
        def instrument(self) -> None:
            calls["langchain"] += 1

    class _OpenAIInstrumentor:
        def instrument(self) -> None:
            calls["openai"] += 1

    monkeypatch.setattr("phoenix.otel.register", fake_register)
    monkeypatch.setattr(
        "openinference.instrumentation.langchain.LangChainInstrumentor", _LangChainInstrumentor
    )
    monkeypatch.setattr(
        "openinference.instrumentation.openai.OpenAIInstrumentor", _OpenAIInstrumentor
    )
    monkeypatch.setattr(tracing, "_registered", False)

    tracing.setup_tracing()
    tracing.setup_tracing()
    assert calls["register"] == 1
    assert calls["processor"] == 1
    assert calls["langchain"] == 1
    assert calls["openai"] == 1
