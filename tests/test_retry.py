"""Тесты retry/backoff для LLM-вызовов (qa_agent.llm.retry)."""

from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from openai import APIConnectionError, APIStatusError, RateLimitError
from pydantic import PrivateAttr

from qa_agent.llm.retry import (
    LLMRetryExhausted,
    RetryConfig,
    RetryingChatModel,
    _compute_delay,
    is_transient,
    parse_retry_after,
)


def _resp(status: int, headers: dict | None = None) -> Any:
    """Минимальный аналог httpx.Response для конструирования ошибок openai."""
    return SimpleNamespace(
        status_code=status,
        headers=headers or {},
        request=SimpleNamespace(method="GET", url="http://localhost/"),
    )


class _FakeModel(BaseChatModel):
    """Поддельная ChatModel: N раз бросает _exc, затем возвращает _text."""

    _calls: dict = PrivateAttr(default_factory=dict)
    _fail_times: int = PrivateAttr(default=0)
    _exc: Any = PrivateAttr(default=None)
    _text: str = PrivateAttr(default="ok")

    @property
    def _llm_type(self) -> str:
        return "fake"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self._calls["n"] = self._calls.get("n", 0) + 1
        if self._calls["n"] <= self._fail_times and self._exc is not None:
            raise self._exc
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=self._text))]
        )

    def bind_tools(self, tools, **kwargs):  # type: ignore[override]
        return self


def _fast_cfg() -> RetryConfig:
    return RetryConfig(
        max_attempts=5, base_delay=0.0, max_delay=0.0, budget_seconds=10.0, jitter_fraction=0.0
    )


# --- is_transient -----------------------------------------------------------


def test_is_transient_rate_limit() -> None:
    assert is_transient(RateLimitError("r", response=_resp(429), body=None)) is True


def test_is_transient_connection() -> None:
    assert is_transient(APIConnectionError(message="c", request=SimpleNamespace())) is True


def test_is_transient_server_error() -> None:
    err = APIStatusError("x", response=_resp(503), body=None)
    assert is_transient(err) is True


def test_is_transient_4xx_not_retried() -> None:
    err = APIStatusError("x", response=_resp(401), body=None)
    assert is_transient(err) is False


def test_is_transient_non_api() -> None:
    assert is_transient(ValueError("boom")) is False


# --- parse_retry_after / _compute_delay ------------------------------------


def test_parse_retry_after_header() -> None:
    err = SimpleNamespace(response=SimpleNamespace(headers={"retry-after": "5"}))
    assert parse_retry_after(err) == 5.0


def test_parse_retry_after_absent() -> None:
    assert parse_retry_after(ValueError("x")) is None
    assert parse_retry_after(SimpleNamespace(response=None)) is None


def test_compute_delay_uses_retry_after() -> None:
    err = SimpleNamespace(response=SimpleNamespace(headers={"retry-after": "7"}))
    assert _compute_delay(1, _fast_cfg(), err) == 7.0


def test_compute_delay_exponential() -> None:
    # Без Retry-After: delay = min(max_delay, base * 2**(attempt-1)) + jitter(0).
    err = ValueError("non-transient, но delay считается только для transient")
    cfg = RetryConfig(base_delay=1.0, max_delay=30.0, jitter_fraction=0.0)
    assert _compute_delay(1, cfg, err) == 1.0
    assert _compute_delay(2, cfg, err) == 2.0
    assert _compute_delay(3, cfg, err) == 4.0
    assert _compute_delay(10, cfg, err) == 30.0  # capped at max_delay


# --- RetryingChatModel -----------------------------------------------------


def test_retries_then_succeeds() -> None:
    inner = _FakeModel()
    inner._fail_times = 2
    inner._exc = RateLimitError("r", response=_resp(429), body=None)
    model = RetryingChatModel(inner, retry_config=_fast_cfg())
    result = model.invoke([HumanMessage(content="hi")])
    assert isinstance(result, AIMessage)
    assert result.content == "ok"
    assert inner._calls["n"] == 3  # 2 fails + 1 success


def test_fallback_model_used() -> None:
    primary = _FakeModel()
    primary._fail_times = 100
    primary._exc = RateLimitError("r", response=_resp(429), body=None)
    fallback = _FakeModel()
    fallback._text = "from-fallback"
    model = RetryingChatModel(
        primary, retry_config=_fast_cfg(), fallback=fallback
    )
    result = model.invoke([HumanMessage(content="hi")])
    assert result.content == "from-fallback"
    assert primary._calls["n"] == 5  # max_attempts
    assert fallback._calls["n"] == 1


def test_non_transient_raises_immediately() -> None:
    inner = _FakeModel()
    inner._fail_times = 100
    inner._exc = ValueError("boom")
    model = RetryingChatModel(inner, retry_config=_fast_cfg())
    with pytest.raises(ValueError):
        model.invoke([HumanMessage(content="hi")])
    assert inner._calls["n"] == 1  # без повторов


def test_exhaustion_raises_llm_retry_exhausted() -> None:
    primary = _FakeModel()
    primary._fail_times = 100
    primary._exc = RateLimitError("r", response=_resp(429), body=None)
    fallback = _FakeModel()
    fallback._fail_times = 100
    fallback._exc = RateLimitError("r", response=_resp(429), body=None)
    model = RetryingChatModel(
        primary, retry_config=_fast_cfg(), fallback=fallback
    )
    with pytest.raises(LLMRetryExhausted):
        model.invoke([HumanMessage(content="hi")])
    # attempts = max_attempts * n_models = 5 * 2
    assert primary._calls["n"] == 5
    assert fallback._calls["n"] == 5


def test_bind_tools_preserves_retry() -> None:
    inner = _FakeModel()
    inner._fail_times = 1
    inner._exc = RateLimitError("r", response=_resp(429), body=None)
    model = RetryingChatModel(inner, retry_config=_fast_cfg())
    bound = model.bind_tools(tools=[])
    assert isinstance(bound, RetryingChatModel)
    result = bound.invoke([HumanMessage(content="hi")])
    assert result.content == "ok"
    assert inner._calls["n"] == 2  # 1 fail + 1 success after bind
