"""Привязка прогонов агента к отдельным сессиям Phoenix.

Phoenix группирует спаны в ``ProjectSession`` по атрибуту ``session.id``
(OpenInference ``SpanAttributes.SESSION_ID`` — ``phoenix/db/insertion/span.py``
читает именно его). Если атрибут не задан, ``session.id`` считается пустым и
все трассы попадают в одну дефолтную сессию проекта — поэтому разные прогоны
агента отображаются «в одной сессии».

Модуль задаёт уникальный ``session.id`` на каждый прогон через ``contextvars``
+ ``SpanProcessor``, проставляя атрибут на ВСЕХ спанах прогона (включая
авто-инструментированные LangChain/OpenAI), а не только на корневом.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
from uuid import uuid4

from openinference.semconv.trace import SpanAttributes
from opentelemetry.sdk.trace import SpanProcessor

_session_id: ContextVar[str | None] = ContextVar("qa_session_id", default=None)
_session_name: ContextVar[str | None] = ContextVar("qa_session_name", default=None)


def current_session_id() -> str | None:
    """Возвращает активный session.id прогона или None вне сессии."""
    return _session_id.get()


class SessionSpanProcessor(SpanProcessor):
    """Добавляет ``session.id`` (и ``session.name``) на каждый спан из contextvar."""

    def on_start(self, span: object, parent_context: object = None) -> None:
        sid = _session_id.get()
        if sid is None:
            return
        span.set_attribute(SpanAttributes.SESSION_ID, sid)  # type: ignore[attr-defined]
        sname = _session_name.get()
        if sname is not None:
            span.set_attribute("session.name", sname)  # type: ignore[attr-defined]

    def on_end(self, span: object) -> None:
        return None

    def shutdown(self) -> None:
        return None

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


@contextmanager
def session_scope(feature: str) -> Iterator[str]:
    """Контекст прогона: генерирует session.id и делает его активным.

    Args:
        feature: имя фичи (входит в идентификатор и имя сессии).

    Yields:
        Сгенерированный session.id (уникален для каждого прогона).
    """
    sid = f"{feature}-{uuid4().hex[:8]}"
    sname = f"{feature} {datetime.now().isoformat(timespec='seconds')}"
    id_token = _session_id.set(sid)
    name_token = _session_name.set(sname)
    try:
        yield sid
    finally:
        _session_id.reset(id_token)
        _session_name.reset(name_token)


__all__ = ["SessionSpanProcessor", "current_session_id", "session_scope"]
