"""Генерация эмбеддингов для векторной памяти (pgvector)."""

from typing import Protocol

from qa_agent.models.requirements import Requirement
from qa_agent.models.rules import RuleChunk
from qa_agent.tracing.spans import span

_EMBED_BATCH = 32


class EmbeddingsClient(Protocol):
    """Структурный тип клиента эмбеддингов (duck typing с OpenAIEmbeddings)."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Возвращает вектор для каждого текста."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Возвращает вектор для одного текста-запроса."""
        ...


def embed_documents(client: EmbeddingsClient, texts: list[str]) -> list[list[float]]:
    """Возвращает эмбеддинги списка текстов (батчами для стабильности).

    Args:
        client: клиент OpenAIEmbeddings (RouterAI).
        texts: список текстов для векторизации.

    Returns:
        Список векторов той же длины, что ``texts``.

    Raises:
        ValueError: если список текстов пуст.
    """
    if not texts:
        raise ValueError("Список текстов для эмбеддинга пуст.")
    with span(
        "embeddings.embed_documents",
        {"embeddings.texts": len(texts)},
        kind="EMBEDDING",
    ) as sp:
        vectors: list[list[float]] = []
        batches = 0
        for start in range(0, len(texts), _EMBED_BATCH):
            batch = texts[start : start + _EMBED_BATCH]
            vectors.extend(client.embed_documents(batch))
            batches += 1
        sp.set_attribute("embeddings.batches", batches)
        return vectors


def rule_chunk_documents(chunks: list[RuleChunk]) -> list[str]:
    """Собирает тексты чанков (заголовок + содержимое) для эмбеддинга."""
    return [f"{chunk.section}\n{chunk.content}" for chunk in chunks]


def requirement_documents(requirements: list[Requirement]) -> list[str]:
    """Собирает тексты требований (заголовок + текст) для эмбеддинга."""
    return [f"{req.title}\n{req.requirement_text}" for req in requirements]
