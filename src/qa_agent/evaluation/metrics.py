"""Трекинг стоимости LLM-вызовов (M6).

Накопление токенов и примерной стоимости в USD по моделям RouterAI.
Стоимость оценивается по открытым ценам соответствующих моделей OpenAI
(на 1M токенов); для неизвестных моделей используется консервативный
дефолт. Реальные цены RouterAI могут отличаться — это оценка сверху.
"""

from dataclasses import dataclass
from threading import Lock
from typing import Any

from langchain_core.callbacks.base import BaseCallbackHandler

# Цены (USD за 1M токенов): input / output.
_MODEL_PRICING: dict[str, dict[str, float]] = {
    "openai/gpt-4o": {"input": 5.0, "output": 15.0},
    "openai/gpt-4o-mini": {"input": 0.15, "output": 0.6},
    "openai/text-embedding-3-small": {"input": 0.02, "output": 0.02},
}

_DEFAULT_PRICING = {"input": 5.0, "output": 15.0}


@dataclass
class RunCost:
    """Накопленная стоимость и токены одного прогона."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    calls: int = 0

    def as_dict(self) -> dict[str, Any]:
        """Сериализуемая сводка метрик."""
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "calls": self.calls,
        }


class TokenBudgetExceeded(RuntimeError):
    """Превышен заданный бюджет токенов прогона."""


class CostTracker:
    """Потокобезопасный аккумулятор токенов и стоимости."""

    def __init__(self, token_budget: int | None = None) -> None:
        self._lock = Lock()
        self._prompt = 0
        self._completion = 0
        self._total = 0
        self._cost = 0.0
        self._calls = 0
        self._token_budget = token_budget

    @property
    def token_budget(self) -> int | None:
        """Заданный бюджет токенов (None — без ограничений)."""
        return self._token_budget

    def set_budget(self, budget: int | None) -> None:
        """Устанавливает бюджет токенов прогона."""
        self._token_budget = budget

    def is_exceeded(self) -> bool:
        """True, если накоплено токенов больше заданного бюджета."""
        with self._lock:
            return self._token_budget is not None and self._total > self._token_budget

    def add(self, model: str, prompt_tokens: int, completion_tokens: int) -> None:
        """Учитывает один LLM-вызов по числу токенов и модели."""
        price = _MODEL_PRICING.get(model, _DEFAULT_PRICING)
        cost = (prompt_tokens / 1_000_000) * price["input"]
        cost += (completion_tokens / 1_000_000) * price["output"]
        with self._lock:
            self._prompt += prompt_tokens
            self._completion += completion_tokens
            self._total += prompt_tokens + completion_tokens
            self._cost += cost
            self._calls += 1

    def snapshot(self) -> RunCost:
        """Возвращает копию накопленных метрик."""
        with self._lock:
            return RunCost(
                prompt_tokens=self._prompt,
                completion_tokens=self._completion,
                total_tokens=self._total,
                cost_usd=self._cost,
                calls=self._calls,
            )

    def reset(self) -> None:
        """Сбрасывает накопленные метрики."""
        with self._lock:
            self._prompt = 0
            self._completion = 0
            self._total = 0
            self._cost = 0.0
            self._calls = 0


def _extract_usage(response: Any) -> tuple[int, int]:
    """Извлекает (prompt_tokens, completion_tokens) из ответа LLM."""
    prompt_tokens = 0
    completion_tokens = 0
    usage: dict[str, Any] | None = None
    llm_output = getattr(response, "llm_output", None)
    if isinstance(llm_output, dict):
        usage = llm_output.get("token_usage")
    if usage is None:
        usage_meta = getattr(response, "usage_metadata", None)
        if isinstance(usage_meta, dict):
            usage = {
                "prompt_tokens": usage_meta.get("input_tokens", 0),
                "completion_tokens": usage_meta.get("output_tokens", 0),
            }
    if isinstance(usage, dict):
        prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
        completion_tokens = int(usage.get("completion_tokens", 0) or 0)
    return prompt_tokens, completion_tokens


def _extract_model(response: Any) -> str:
    """Извлекает идентификатор модели из ответа LLM."""
    meta = getattr(response, "response_metadata", None)
    if isinstance(meta, dict) and meta.get("model"):
        return str(meta["model"])
    llm_output = getattr(response, "llm_output", None)
    if isinstance(llm_output, dict) and llm_output.get("model"):
        return str(llm_output["model"])
    return ""


class CostTrackingCallback(BaseCallbackHandler):
    """LangChain-callback: учитывает токены/стоимость через CostTracker.

    При превышении бюджета (CostTracker.is_exceeded()) бросает TokenBudgetExceeded
    ИЗНУТРИ завершения LLM-вызова. В отличие от «глухого» колбэка, флаг
    raise_error=True заставляет LangChain пробросить это исключение наружу
    (manager.py: handle_event перебрасывает, если handler.raise_error=True),
    поэтому оно поднимается из graph.stream до _run_graph и останавливает прогон
    на конкретном LLM-вызове, а не после шага.
    """

    def __init__(self, tracker: CostTracker) -> None:
        self.raise_error = True
        self._tracker = tracker

    def on_llm_end(
        self,
        response: Any,
        *,
        run_id: Any = None,
        parent_run_id: Any = None,
        **kwargs: Any,
    ) -> None:
        """При завершении LLM-вызова обновляет трекер и проверяет бюджет."""
        prompt_tokens, completion_tokens = _extract_usage(response)
        if prompt_tokens == 0 and completion_tokens == 0:
            return
        model = _extract_model(response)
        self._tracker.add(model, prompt_tokens, completion_tokens)
        if self._tracker.is_exceeded():
            snap = self._tracker.snapshot()
            budget = self._tracker.token_budget
            raise TokenBudgetExceeded(
                f"Превышен бюджет токенов прогона: {snap.total_tokens} > {budget}."
            )


__all__ = [
    "CostTracker",
    "CostTrackingCallback",
    "RunCost",
    "TokenBudgetExceeded",
    "_MODEL_PRICING",
]
