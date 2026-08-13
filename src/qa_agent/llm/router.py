"""ModelRouter: выбор модели по тиру задачи и фабрики экземпляров.

В DeepAgents модели передаются экземплярами ``ChatOpenAI``/``OpenAIEmbeddings``
с ``base_url`` RouterAI. Строки вида ``openai:...`` не используются.
"""

from enum import StrEnum

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from qa_agent.config import Settings, get_settings
from qa_agent.llm.retry import RetryConfig, RetryingChatModel


class TaskTier(StrEnum):
    """Тир задачи — определяет, какая модель будет использована."""

    JUNIOR = "junior"
    SENIOR = "senior"
    EMBEDDING = "embedding"


class ModelRouter:
    """Сопоставляет тир задачи с экземпляром модели RouterAI."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

    def model_id(self, tier: TaskTier) -> str:
        """Возвращает идентификатор модели для тира."""
        if tier is TaskTier.SENIOR:
            return self._settings.model_senior
        if tier is TaskTier.EMBEDDING:
            return self._settings.model_embedding
        return self._settings.model_junior

    def chat_model(self, tier: TaskTier = TaskTier.JUNIOR, **kwargs: object) -> BaseChatModel:
        """Создаёт ChatOpenAI для заданного тира с retry/backoff/fallback.

        Внутренняя модель создаётся с ``max_retries=0`` — повторы и переключение
        на fallback полностью берёт на себя :class:`RetryingChatModel`.
        """
        inner = ChatOpenAI(
            model=self.model_id(tier),
            base_url=self._settings.routerai_base_url,
            api_key=self._settings.routerai_api_key,
            max_retries=0,
            **kwargs,
        )
        fallback: ChatOpenAI | None = None
        if self._settings.model_fallback:
            fallback = ChatOpenAI(
                model=self._settings.model_fallback,
                base_url=self._settings.routerai_base_url,
                api_key=self._settings.routerai_api_key,
                max_retries=0,
            )
        return RetryingChatModel(  # type: ignore[return-value]
            inner,
            retry_config=RetryConfig.from_settings(self._settings),
            fallback=fallback,
        )

    def embeddings(self) -> OpenAIEmbeddings:
        """Создаёт клиент эмбеддингов для RAG (pgvector)."""
        return OpenAIEmbeddings(
            model=self._settings.model_embedding,
            openai_api_base=self._settings.routerai_base_url,
            openai_api_key=self._settings.routerai_api_key,
        )


def get_router(settings: Settings | None = None) -> ModelRouter:
    """Возвращает ModelRouter (использует кэшированные настройки)."""
    return ModelRouter(settings=settings)


def get_chat_model(tier: TaskTier = TaskTier.JUNIOR, **kwargs: object) -> BaseChatModel:
    """Удобная обёртка: ChatModel нужного тира (с retry/backoff)."""
    return get_router().chat_model(tier=tier, **kwargs)


def get_embeddings() -> OpenAIEmbeddings:
    """Удобная обёртка: клиент эмбеддингов."""
    return get_router().embeddings()
