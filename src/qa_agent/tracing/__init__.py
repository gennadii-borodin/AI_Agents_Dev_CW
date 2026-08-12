"""Трассировка вызовов LLM в Phoenix через OpenTelemetry.

Вызов ``setup_tracing`` один раз при старте процесса регистрирует OTLP-экспортёр,
направленный в локальный Phoenix, и подключает инструментор LangChain (он даёт
спан ``ChatOpenAI`` с сообщениями и токенами). Инструментор OpenAI намеренно
не включается: он дублирует тот же вызов отдельным спаном ``ChatCompletion``.
"""

from langchain_openai import ChatOpenAI  # noqa: F401 — гарантирует доступность зависимости

from qa_agent.config import get_settings

_PROJECT_NAME = "qa-review-agent"
_registered = False


def setup_tracing(
    project_name: str = _PROJECT_NAME,
    endpoint: str | None = None,
) -> None:
    """Регистрирует экспортёр спанов в Phoenix (идемпотентно).

    Args:
        project_name: имя проекта в Phoenix.
        endpoint: OTLP-эндпоинт Phoenix; по умолчанию из настроек.

    Raises:
        RuntimeError: при повторной регистрации трассировщика.
    """
    global _registered
    if _registered:
        return
    settings = get_settings()
    from openinference.instrumentation.langchain import LangChainInstrumentor
    from phoenix.otel import register

    target = endpoint or settings.phoenix_collector_endpoint
    target = target.rstrip("/")
    if not target.endswith("/v1/traces"):
        target = f"{target}/v1/traces"
    from typing import cast

    from phoenix.otel import TracerProvider as PhoenixTracerProvider

    provider = cast(
        PhoenixTracerProvider,
        register(
            project_name=project_name,
            endpoint=target,
            batch=True,
            protocol="http/protobuf",
        ),
    )
    from qa_agent.tracing.session import SessionSpanProcessor

    # Важно: оставляем дефолтный BatchSpanProcessor (OTLP-экспортёр в Phoenix)
    # и добавляем наш процессор поверх него. Иначе add_span_processor по
    # умолчанию (replace_default_processor=True) выкинет экспортёр, и спаны
    # перестанут доходить до Phoenix.
    provider.add_span_processor(
        SessionSpanProcessor(), replace_default_processor=False
    )
    LangChainInstrumentor().instrument()
    _registered = True
