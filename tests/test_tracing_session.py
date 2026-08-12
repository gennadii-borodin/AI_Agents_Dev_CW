"""Тесты привязки прогонов агента к сессиям Phoenix."""

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import qa_agent.tracing.session as session


def _make_env() -> tuple[InMemorySpanExporter, trace.Tracer]:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    processor = SimpleSpanProcessor(exporter)
    provider.add_span_processor(processor)
    provider.add_span_processor(session.SessionSpanProcessor())
    return exporter, provider.get_tracer("test")


def test_session_scope_tags_all_spans() -> None:
    """session_scope проставляет session.id на каждый спан прогона."""
    exporter, tracer = _make_env()
    with session.session_scope("payments"), tracer.start_as_current_span("child"):
        pass

    spans = exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes is not None
    sid = spans[0].attributes.get("session.id")
    assert sid is not None and sid.startswith("payments-")
    assert spans[0].attributes.get("session.name", "").startswith("payments ")


def test_session_unique_per_run() -> None:
    """Каждый прогон получает уникальный session.id."""
    exporter, tracer = _make_env()
    ids: list[str] = []
    with session.session_scope("f1") as sid1:
        ids.append(sid1)
        with tracer.start_as_current_span("a"):
            pass
    with session.session_scope("f1") as sid2:
        ids.append(sid2)
        with tracer.start_as_current_span("b"):
            pass
    assert sid1 != sid2
    got = {s.attributes.get("session.id") for s in exporter.get_finished_spans()}
    assert got == set(ids)


def test_no_session_outside_scope() -> None:
    """Вне session_scope спаны не получают session.id."""
    exporter, tracer = _make_env()
    with tracer.start_as_current_span("orphan"):
        pass
    spans = exporter.get_finished_spans()
    assert spans[0].attributes is None or "session.id" not in spans[0].attributes
