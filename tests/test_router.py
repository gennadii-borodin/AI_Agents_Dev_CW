"""Тесты ModelRouter."""

import pytest
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from qa_agent.config import Settings
from qa_agent.llm.router import (
    ModelRouter,
    TaskTier,
    get_chat_model,
    get_embeddings,
    get_router,
)


def _settings() -> Settings:
    """Настройки с тестовым ключом для конструирования клиентов."""
    return Settings(
        routerai_api_key="test-key",
        routerai_base_url="https://routerai.ru/api/v1",
        model_senior="openai/gpt-4o",
        model_junior="openai/gpt-4o-mini",
        model_embedding="openai/text-embedding-3-small",
    )


def test_tier_values() -> None:
    """Тиры задач задают ожидаемые значения."""
    assert TaskTier.JUNIOR.value == "junior"
    assert TaskTier.SENIOR.value == "senior"
    assert TaskTier.EMBEDDING.value == "embedding"


def test_model_id_mapping() -> None:
    """model_id сопоставляет тир с нужной моделью."""
    router = ModelRouter(settings=_settings())
    assert router.model_id(TaskTier.SENIOR) == "openai/gpt-4o"
    assert router.model_id(TaskTier.JUNIOR) == "openai/gpt-4o-mini"
    assert router.model_id(TaskTier.EMBEDDING) == "openai/text-embedding-3-small"


def test_chat_model_uses_routerai() -> None:
    """chat_model строит ChatOpenAI с base_url RouterAI и нужной моделью."""
    router = ModelRouter(settings=_settings())
    model = router.chat_model(TaskTier.SENIOR)
    assert isinstance(model, ChatOpenAI)
    assert model.model_name == "openai/gpt-4o"


def test_embeddings_client() -> None:
    """embeddings строит OpenAIEmbeddings с base_url RouterAI."""
    router = ModelRouter(settings=_settings())
    client = router.embeddings()
    assert isinstance(client, OpenAIEmbeddings)
    assert client.openai_api_base == "https://routerai.ru/api/v1"


def test_convenience_wrappers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Функции-обёртки возвращают клиентов нужных типов."""
    monkeypatch.setattr("qa_agent.llm.router.get_settings", _settings)
    assert isinstance(get_chat_model(TaskTier.JUNIOR), ChatOpenAI)
    assert isinstance(get_embeddings(), OpenAIEmbeddings)
    assert isinstance(get_router(), ModelRouter)
