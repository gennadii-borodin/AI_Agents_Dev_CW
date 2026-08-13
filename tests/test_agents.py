"""Тесты субагентов и системного промпта супервизора (M5).

LLM-вызовы не производятся: get_router замокан на ModelRouter с тестовым
ключом, поэтому ChatOpenAI конструируется без обращения к сети.
"""


import pytest
from langchain_openai import ChatOpenAI

from qa_agent.config import Settings
from qa_agent.llm.retry import RetryingChatModel
from qa_agent.llm.router import ModelRouter


def _patched_router() -> ModelRouter:
    """ModelRouter с тестовым ключом (без реальных вызовов API)."""
    return ModelRouter(
        settings=Settings(
            routerai_api_key="test-key",
            routerai_base_url="https://routerai.ru/api/v1",
            model_senior="openai/gpt-4o",
            model_junior="openai/gpt-4o-mini",
            model_embedding="openai/text-embedding-3-small",
        )
    )


@pytest.fixture
def router(monkeypatch: pytest.MonkeyPatch) -> ModelRouter:
    """Подменяет get_router в модуле agents на тестовый роутер."""
    instance = _patched_router()
    monkeypatch.setattr("qa_agent.agents.get_router", lambda: instance)
    return instance


def test_supervisor_prompt_shape() -> None:
    """Системный промпт супервизора описывает процесс и правила."""
    from qa_agent.agents import SUPERVISOR_SYSTEM_PROMPT

    assert "QA Review Supervisor" in SUPERVISOR_SYSTEM_PROMPT
    assert "Go with risks" in SUPERVISOR_SYSTEM_PROMPT
    assert "needs_human_approval" in SUPERVISOR_SYSTEM_PROMPT


def test_build_subagents_count_and_names(router: ModelRouter) -> None:
    """build_subagents возвращает ровно 3 субагента с ожидаемыми именами."""
    from qa_agent.agents import build_subagents

    subs = build_subagents()
    assert isinstance(subs, list)
    assert len(subs) == 3
    names = [s["name"] for s in subs]
    assert names == ["coverage_analyst", "test_design_analyst", "standards_analyst"]


def test_build_subagents_models_and_skills(router: ModelRouter) -> None:
    """Каждый субагент получает модель RouterAI и свой навык."""
    from qa_agent.agents import build_subagents

    subs = {s["name"]: s for s in build_subagents()}

    coverage = subs["coverage_analyst"]
    model = coverage["model"]
    assert isinstance(model, RetryingChatModel)
    assert isinstance(model._inner, ChatOpenAI)
    assert model._inner.model_name == "openai/gpt-4o"
    assert "routerai.ru" in str(getattr(model._inner, "openai_api_base", ""))
    assert coverage["skills"] == ["src/qa_agent/skills"]

    test_design = subs["test_design_analyst"]
    assert isinstance(test_design["model"], RetryingChatModel)
    assert test_design["model"]._inner.model_name == "openai/gpt-4o"
    assert test_design["skills"] == ["src/qa_agent/skills"]

    standards = subs["standards_analyst"]
    assert isinstance(standards["model"], RetryingChatModel)
    assert standards["model"]._inner.model_name == "openai/gpt-4o-mini"
    assert standards["skills"] == ["src/qa_agent/skills"]


def test_build_subagents_have_required_keys(router: ModelRouter) -> None:
    """Спеки субагентов содержат обязательные поля."""
    from qa_agent.agents import build_subagents

    required = {"name", "description", "system_prompt", "tools", "model", "skills"}
    for sub in build_subagents():
        assert required.issubset(sub.keys())
        assert isinstance(sub["tools"], list)
        assert sub["description"]
        assert sub["system_prompt"]
