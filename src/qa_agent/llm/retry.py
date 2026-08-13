"""Экспоненциальный backoff с повтором LLM-вызовов и переключением на fallback.

Базовая стратегия retry (см. ТЗ):

* повторяем только временные ошибки (429 RateLimit, 5xx, сбои соединения/таймаут);
* если в ответе есть заголовок ``Retry-After`` — ждём не меньше указанного времени;
* иначе — экспоненциальный backoff ``delay = min(max_delay, base * 2**attempt)``;
* добавляем случайный jitter, чтобы избежать «гребёнки» (thundering herd);
* ограничиваем число попыток и общий retry-бюджет по времени;
* после исчерпания попыток основной модели переключаемся на fallback-модель,
  а если и она исчерпана — бросаем :class:`LLMRetryExhausted`.

Формула задержки::

    delay = min(max_delay, base * 2**attempt) + jitter

где ``jitter in [0, jitter_fraction * min(max_delay, base * 2**attempt)]``.
"""

from __future__ import annotations

import asyncio
import logging
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    RateLimitError,
)
from pydantic import PrivateAttr

logger = logging.getLogger(__name__)


class LLMRetryExhausted(Exception):
    """Исчерпаны попытки основной модели и (опционально) fallback-модели."""

    def __init__(self, attempts: int, last_error: Exception) -> None:
        self.attempts = attempts
        self.last_error = last_error
        super().__init__(
            f"LLM недоступен после {attempts} попыток (основная + fallback): {last_error}"
        )


def is_transient(error: Exception) -> bool:
    """True, если ошибка временная и имеет смысл повторить вызов."""
    if isinstance(error, RateLimitError):
        return True
    if isinstance(error, (APIConnectionError, APITimeoutError)):
        return True
    if isinstance(error, APIStatusError):
        status = getattr(error, "status_code", None)
        if status is None:
            return False
        return status == 429 or 500 <= status < 600
    return bool(isinstance(error, httpx.TransportError))


def parse_retry_after(error: Exception) -> float | None:
    """Извлекает задержку из заголовка ``Retry-After`` ответа провайдера."""
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None)
    raw = headers.get("retry-after") if headers else None
    if raw is None:
        # Некоторые провайдеры кладут retry_after в тело/атрибут ошибки.
        raw = getattr(error, "retry_after", None)
    if raw is None:
        return None
    try:
        delay = float(raw)
    except (TypeError, ValueError):
        return None
    if delay <= 0:
        return None
    return delay


def _compute_delay(attempt: int, cfg: RetryConfig, error: Exception) -> float:
    """Вычисляет задержку: Retry-After > иначе exp backoff + jitter."""
    explicit = parse_retry_after(error)
    if explicit is not None:
        return explicit
    exp = min(cfg.max_delay, cfg.base_delay * (2 ** (attempt - 1)))
    jitter = (
        random.uniform(0.0, cfg.jitter_fraction * exp)
        if cfg.jitter_fraction > 0
        else 0.0
    )
    return exp + jitter


@dataclass
class RetryConfig:
    """Параметры стратегии повтора LLM-вызовов."""

    max_attempts: int = 4
    base_delay: float = 1.0
    max_delay: float = 30.0
    budget_seconds: float = 120.0
    jitter_fraction: float = 0.5

    @classmethod
    def from_settings(cls, settings: Any) -> RetryConfig:
        """Строит конфиг из настроек приложения (qa_agent.config.Settings)."""
        return cls(
            max_attempts=settings.retry_max_attempts,
            base_delay=settings.retry_base_delay,
            max_delay=settings.retry_max_delay,
            budget_seconds=settings.retry_budget_seconds,
            jitter_fraction=settings.retry_jitter_fraction,
        )


def _retry_core(
    models: list[BaseChatModel],
    attempt_call: Callable[[BaseChatModel], Any],
    cfg: RetryConfig,
) -> Any:
    """Синхронный цикл повтора по списку моделей (основная → fallback).

    Каждая модель повторяется не более ``max_attempts`` раз; после исчерпания
    попыток текущей модели происходит переключение на следующую (fallback).
    """
    last_error: Exception | None = None
    total_attempt = 0
    deadline = time.monotonic() + cfg.budget_seconds
    for model in models:
        attempt = 0
        while True:
            attempt += 1
            total_attempt += 1
            try:
                return attempt_call(model)
            except Exception as exc:  # noqa: BLE001 — решаем сами, что повторять
                last_error = exc
                if not is_transient(exc):
                    raise
                if attempt >= cfg.max_attempts or time.monotonic() >= deadline:
                    break
                delay = _compute_delay(attempt, cfg, exc)
                logger.warning(
                    "LLM-вызов временно не удался (%s); повтор %d через %.1fs",
                    type(exc).__name__,
                    attempt,
                    delay,
                )
                time.sleep(delay)
    raise LLMRetryExhausted(total_attempt, last_error or RuntimeError("no attempts"))


async def _retry_core_async(
    models: list[BaseChatModel],
    attempt_call: Callable[[BaseChatModel], Any],
    cfg: RetryConfig,
) -> Any:
    """Асинхронный аналог :func:`_retry_core`."""
    last_error: Exception | None = None
    total_attempt = 0
    deadline = time.monotonic() + cfg.budget_seconds
    for model in models:
        attempt = 0
        while True:
            attempt += 1
            total_attempt += 1
            try:
                return await attempt_call(model)
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if not is_transient(exc):
                    raise
                if attempt >= cfg.max_attempts or time.monotonic() >= deadline:
                    break
                delay = _compute_delay(attempt, cfg, exc)
                logger.warning(
                    "LLM-вызов временно не удался (%s); повтор %d через %.1fs",
                    type(exc).__name__,
                    attempt,
                    delay,
                )
                await asyncio.sleep(delay)
    raise LLMRetryExhausted(total_attempt, last_error or RuntimeError("no attempts"))


class RetryingChatModel(BaseChatModel):
    """Обёртка ChatModel с экспоненциальным backoff, jitter, бюджетом и fallback.

    Делегирует реальные вызовы внутренней модели (``_inner``), повторяя временные
    сбои. После исчерпания попыток основной модели переключается на ``_fallback``
    (если задана). Сохраняет повтор при ``bind_tools``/``bind``/``with_structured_output``,
    пересоздавая обёртку с тем же конфигом (ChatOpenAI при bind_tools пересобирает
    экземпляр и теряет сторонние атрибуты).
    """

    _inner: BaseChatModel = PrivateAttr()
    _retry_config: RetryConfig = PrivateAttr()
    _fallback: BaseChatModel | None = PrivateAttr()

    def __init__(
        self,
        inner: BaseChatModel,
        retry_config: RetryConfig | None = None,
        fallback: BaseChatModel | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(model=getattr(inner, "model", None), **kwargs)
        self._inner = inner
        self._retry_config = retry_config or RetryConfig()
        self._fallback = fallback

    @property
    def _llm_type(self) -> str:
        # Delegate to the wrapped model so deepagents/ProviderProfile can
        # recognise the real backend (e.g. "openai-chat-model") instead of a
        # custom type that no harness profile matches.
        return getattr(self._inner, "_llm_type", "retrying-chat-model")

    @property
    def model_name(self) -> str | None:
        # Expose the wrapped model name so provider/identifier resolution
        # (deepagents `_models.get_model_identifier`) reports the real model.
        return getattr(self._inner, "model_name", None) or getattr(
            self._inner, "model", None
        )

    def _get_ls_params(self, **kwargs: Any) -> dict[str, Any]:
        # Delegate to the wrapped model so the resolved provider (e.g. "openai")
        # is reported correctly. This lets registered harness/provider profiles
        # match and avoids the "No harness profile matched" fallback.
        delegate = getattr(self._inner, "_get_ls_params", None)
        if callable(delegate):
            return delegate(**kwargs)
        return super()._get_ls_params(**kwargs)

    def _models(self) -> list[BaseChatModel]:
        models = [self._inner]
        if self._fallback is not None:
            models.append(self._fallback)
        return models

    @staticmethod
    def _inner_invoke(
        model: BaseChatModel,
        messages: Any,
        stop: list[str] | None,
        run_manager: Any,
        kwargs: dict[str, Any],
    ) -> ChatResult:
        """Invoke the wrapped model through its own ``invoke``.

        Delegating to ``invoke`` (instead of calling ``_generate`` directly with
        a foreign/``None`` run manager) is required so the underlying provider
        parses ``tool_calls`` correctly. Passing ``run_manager=None`` to e.g.
        ``ChatOpenAI._generate`` silently drops tool calls, which breaks
        agentic tool use (subagent dispatch, structured tool output). Callbacks
        from the outer run manager are forwarded via ``config`` so cost tracking
        and tracing still fire.
        """
        config: dict[str, Any] = {}
        if run_manager is not None:
            handlers = getattr(run_manager, "handlers", None)
            if handlers:
                config["callbacks"] = list(handlers)
        invoke_kwargs = dict(kwargs)
        if stop is not None:
            invoke_kwargs["stop"] = stop
        msg = model.invoke(messages, config=config or None, **invoke_kwargs)
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def _generate(
        self,
        messages: Any,
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        cfg = self._retry_config
        return _retry_core(
            self._models(),
            lambda m: self._inner_invoke(m, messages, stop, run_manager, kwargs),
            cfg,
        )

    async def _agenerate(
        self,
        messages: Any,
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        cfg = self._retry_config

        async def _attempt(model: BaseChatModel) -> ChatResult:
            config: dict[str, Any] = {}
            if run_manager is not None:
                handlers = getattr(run_manager, "handlers", None)
                if handlers:
                    config["callbacks"] = list(handlers)
            invoke_kwargs = dict(kwargs)
            if stop is not None:
                invoke_kwargs["stop"] = stop
            msg = await model.ainvoke(
                messages, config=config or None, **invoke_kwargs
            )
            return ChatResult(generations=[ChatGeneration(message=msg)])

        return await _retry_core_async(self._models(), _attempt, cfg)

    def _stream(
        self,
        messages: Any,
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ):  # type: ignore[override]
        cfg = self._retry_config
        config: dict[str, Any] = {}
        if run_manager is not None:
            handlers = getattr(run_manager, "handlers", None)
            if handlers:
                config["callbacks"] = list(handlers)
        invoke_kwargs = dict(kwargs)
        if stop is not None:
            invoke_kwargs["stop"] = stop
        models = self._models()
        last_error: Exception | None = None
        total_attempt = 0
        deadline = time.monotonic() + cfg.budget_seconds
        for model in models:
            attempt = 0
            while True:
                attempt += 1
                total_attempt += 1
                try:
                    # Delegate to ``stream`` (not ``_stream``) so the provider
                    # parses tool calls / usage with a proper run manager.
                    gen = model.stream(
                        messages, config=config or None, **invoke_kwargs
                    )
                    first = next(gen)
                    yield first
                    yield from gen
                    return
                except StopIteration:
                    return
                except Exception as exc:  # noqa: BLE001
                    last_error = exc
                    if not is_transient(exc):
                        raise
                    if attempt >= cfg.max_attempts or time.monotonic() >= deadline:
                        break
                    delay = _compute_delay(attempt, cfg, exc)
                    logger.warning(
                        "LLM-стрим временно не удался (%s); повтор %d через %.1fs",
                        type(exc).__name__,
                        attempt,
                        delay,
                    )
                    time.sleep(delay)
        raise LLMRetryExhausted(total_attempt, last_error or RuntimeError("no attempts"))

    def bind_tools(self, tools: Any, **kwargs: Any) -> RetryingChatModel:
        """Пересоздаёт обёртку поверх привязанной к инструментам модели."""
        bound = self._inner.bind_tools(tools, **kwargs)
        return RetryingChatModel(
            bound, retry_config=self._retry_config, fallback=self._fallback
        )

    def bind(self, **kwargs: Any) -> Runnable:
        """Привязка параметров с сохранением повтора (через RetryingRunnable)."""
        return RetryingRunnable(
            self._inner.bind(**kwargs),
            retry_config=self._retry_config,
            fallback=self._fallback,
        )

    def with_structured_output(self, *args: Any, **kwargs: Any) -> Runnable:
        """Structured output с сохранением повтора."""
        return RetryingRunnable(
            self._inner.with_structured_output(*args, **kwargs),
            retry_config=self._retry_config,
            fallback=self._fallback,
        )


class RetryingRunnable(Runnable):
    """Обёртка произвольного Runnable с retry/backoff (для bind/structured-output)."""

    _inner: Runnable = PrivateAttr()
    _retry_config: RetryConfig = PrivateAttr()
    _fallback: Runnable | None = PrivateAttr()

    def __init__(
        self,
        inner: Runnable,
        retry_config: RetryConfig | None = None,
        fallback: Runnable | None = None,
    ) -> None:
        super().__init__()
        self._inner = inner
        self._retry_config = retry_config or RetryConfig()
        self._fallback = fallback

    @property
    def InputType(self):  # type: ignore[override]
        return self._inner.InputType

    @property
    def OutputType(self):  # type: ignore[override]
        return self._inner.OutputType

    def _models(self) -> list[Runnable]:
        models = [self._inner]
        if self._fallback is not None:
            models.append(self._fallback)
        return models

    def invoke(self, inp: Any, config: Any = None, **kwargs: Any) -> Any:
        cfg = self._retry_config
        return _retry_core(
            self._models(),
            lambda m: m.invoke(inp, config=config, **kwargs),
            cfg,
        )

    async def ainvoke(self, inp: Any, config: Any = None, **kwargs: Any) -> Any:
        cfg = self._retry_config
        return await _retry_core_async(
            self._models(),
            lambda m: m.ainvoke(inp, config=config, **kwargs),
            cfg,
        )

    def stream(self, inp: Any, config: Any = None, **kwargs: Any):
        cfg = self._retry_config
        models = self._models()
        last_error: Exception | None = None
        total_attempt = 0
        deadline = time.monotonic() + cfg.budget_seconds
        for model in models:
            attempt = 0
            while True:
                attempt += 1
                total_attempt += 1
                try:
                    gen = model.stream(inp, config=config, **kwargs)
                    first = next(gen)
                    yield first
                    yield from gen
                    return
                except StopIteration:
                    return
                except Exception as exc:  # noqa: BLE001
                    last_error = exc
                    if not is_transient(exc):
                        raise
                    if attempt >= cfg.max_attempts or time.monotonic() >= deadline:
                        break
                    delay = _compute_delay(attempt, cfg, exc)
                    time.sleep(delay)
        raise LLMRetryExhausted(total_attempt, last_error or RuntimeError("no attempts"))

    async def astream(self, inp: Any, config: Any = None, **kwargs: Any):
        cfg = self._retry_config
        models = self._models()
        last_error: Exception | None = None
        total_attempt = 0
        deadline = time.monotonic() + cfg.budget_seconds
        for model in models:
            attempt = 0
            while True:
                attempt += 1
                total_attempt += 1
                try:
                    gen = model.astream(inp, config=config, **kwargs)
                    first = await gen.__anext__()
                    yield first
                    async for chunk in gen:
                        yield chunk
                    return
                except StopAsyncIteration:
                    return
                except Exception as exc:  # noqa: BLE001
                    last_error = exc
                    if not is_transient(exc):
                        raise
                    if attempt >= cfg.max_attempts or time.monotonic() >= deadline:
                        break
                    delay = _compute_delay(attempt, cfg, exc)
                    await asyncio.sleep(delay)
        raise LLMRetryExhausted(total_attempt, last_error or RuntimeError("no attempts"))

    def batch(self, inputs: Any, config: Any = None, **kwargs: Any) -> Any:
        cfg = self._retry_config
        return _retry_core(
            self._models(),
            lambda m: m.batch(inputs, config=config, **kwargs),
            cfg,
        )

    def bind_tools(self, tools: Any, **kwargs: Any) -> RetryingRunnable:
        return RetryingRunnable(
            self._inner.bind_tools(tools, **kwargs),
            retry_config=self._retry_config,
            fallback=self._fallback,
        )

    def bind(self, **kwargs: Any) -> RetryingRunnable:
        return RetryingRunnable(
            self._inner.bind(**kwargs),
            retry_config=self._retry_config,
            fallback=self._fallback,
        )

    def with_structured_output(self, *args: Any, **kwargs: Any) -> RetryingRunnable:
        return RetryingRunnable(
            self._inner.with_structured_output(*args, **kwargs),
            retry_config=self._retry_config,
            fallback=self._fallback,
        )

    def __getattr__(self, name: str) -> Any:
        # Делегируем всё неопределённое внутреннему Runnable.
        if name.startswith("__"):
            raise AttributeError(name)
        return getattr(self._inner, name)
