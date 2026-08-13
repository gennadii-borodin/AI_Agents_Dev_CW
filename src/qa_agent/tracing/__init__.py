"""Трассировка вызовов LLM в Phoenix через OpenTelemetry.

Вызов ``setup_tracing`` один раз при старте процесса регистрирует OTLP-экспортёр,
направленный в локальный Phoenix, и подключает инструментор LangChain (он даёт
спан ``ChatOpenAI`` с сообщениями и токенами). Инструментор OpenAI намеренно
не включается: он дублирует тот же вызов отдельным спаном ``ChatCompletion``.
"""

from langchain_openai import ChatOpenAI  # noqa: F401 — гарантирует доступность зависимости
from opentelemetry import trace as otel_trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace.export import BatchSpanProcessor

from qa_agent.config import get_settings

_PROJECT_NAME = "qa-review-agent"
_registered = False

# Таймауты экспорта спанов: полный review порождает крупные батчи (много спанов
# с атрибутами LLM-сообщений), и дефолтный 10-секундный read-таймаут OTLP-экспортёра
# не успевает — отсюда «Failed to export span batch ... Read timed out». Phoenix
# принимает спаны (200 OK), но финальный сброс очереди при закрытии процесса
# крупный, и на его обработку нужно заметно больше времени.
_OTLP_READ_TIMEOUT_SECONDS = 120
_BSP_EXPORT_TIMEOUT_MILLIS = 120_000
_BSP_SCHEDULE_DELAY_MILLIS = 2_000
_BSP_MAX_EXPORT_BATCH_SIZE = 256
_BSP_MAX_QUEUE_SIZE = 2_048


def setup_tracing(
    project_name: str = _PROJECT_NAME,
    endpoint: str | None = None,
) -> None:
    """Регистрирует экспортёр спанов в Phoenix (идемпотентно).

    Args:
        project_name: имя проекта в Phoenix.
        endpoint: OTLP-эндпоинт Phoenix; по умолчанию из настроек.
    """
    global _registered
    if _registered:
        return
    settings = get_settings()

    target = endpoint or settings.phoenix_collector_endpoint
    target = target.rstrip("/")
    if not target.endswith("/v1/traces"):
        target = f"{target}/v1/traces"

    from openinference.instrumentation.langchain import LangChainInstrumentor
    from phoenix.otel import HTTPSpanExporter, TracerProvider

    from qa_agent.tracing.session import SessionSpanProcessor

    # Явная сборка провайдера с повышенными таймаутами. Использование
    # phoenix.otel.register() невозможно: его HTTPSpanExporter форсирует
    # дефолтный 10-секундный read-таймаут и игнорирует OTEL_EXPORTER_OTLP_TIMEOUT,
    # поэтому таймаут задаём непосредственно при конструировании экспортёра.
    resource = Resource.create({"project.name": project_name})
    exporter = HTTPSpanExporter(endpoint=target, timeout=_OTLP_READ_TIMEOUT_SECONDS)
    # Передаём endpoint, чтобы дефолтный процессор TracerProvider тоже использовал
    # HTTP (иначе без endpoint он падает на gRPC→4317). verbose=False — убираем
    # «Transport: gRPC»-баннер; эндпоинт логируем сами для наглядности.
    provider = TracerProvider(resource=resource, endpoint=target, verbose=False)
    print(f"OpenTelemetry -> Phoenix: {target}")
    # Конструктор TracerProvider сам подвешивает дефолтный SimpleSpanProcessor
    # (OTLP→Phoenix). Заменяем его на BatchSpanProcessor с повышенными таймаутами,
    # иначе спаны начнут дублированно экспортироваться (дефолт + наш батч).
    provider.add_span_processor(
        BatchSpanProcessor(
            span_exporter=exporter,
            schedule_delay_millis=_BSP_SCHEDULE_DELAY_MILLIS,
            max_export_batch_size=_BSP_MAX_EXPORT_BATCH_SIZE,
            max_queue_size=_BSP_MAX_QUEUE_SIZE,
            export_timeout_millis=_BSP_EXPORT_TIMEOUT_MILLIS,
        ),
        replace_default_processor=True,
    )
    # Поверх OTLP-экспортёра добавляем наш процессор сессий
    # (replace_default_processor=False), иначе он выкинет экспортёр и спаны
    # перестанут доходить до Phoenix.
    provider.add_span_processor(
        SessionSpanProcessor(), replace_default_processor=False
    )
    otel_trace.set_tracer_provider(provider)
    LangChainInstrumentor().instrument()
    _registered = True
