"""Тесты генерации эмбеддингов."""

from qa_agent.llm.embeddings import (
    embed_documents,
    requirement_documents,
    rule_chunk_documents,
)
from qa_agent.models.requirements import Requirement
from qa_agent.models.rules import RuleChunk


class _FakeEmbeddings:
    """Минимальный шпион: запоминает вызовы embed_documents."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [[0.1, 0.2, 0.3] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [0.1, 0.2, 0.3]


def test_rule_chunk_documents() -> None:
    """Тексты чанков содержат заголовок и содержимое."""
    chunks = [
        RuleChunk(section="1. Идентификация", source_ref="qa_standarts.md", content="Текст A"),
        RuleChunk(section="2. Название", source_ref="qa_standarts.md", content="Текст B"),
    ]
    docs = rule_chunk_documents(chunks)
    assert docs[0].startswith("1. Идентификация")
    assert "Текст A" in docs[0]


def test_requirement_documents() -> None:
    """Тексты требований содержат заголовок и текст."""
    reqs = [
        Requirement(
            requirement_id="REQ-001",
            title="Заголовок",
            requirement_text="Текст требования",
            category="Функциональное",
            priority="High",
        )
    ]
    docs = requirement_documents(reqs)
    assert "Заголовок" in docs[0]
    assert "Текст требования" in docs[0]


def test_embed_documents_empty() -> None:
    """Пустой список текстов вызывает ValueError."""
    import pytest

    with pytest.raises(ValueError, match="пуст"):
        embed_documents(_FakeEmbeddings(), [])


def test_embed_documents_batches() -> None:
    """Длинный список режется на батчи по 32."""
    fake = _FakeEmbeddings()
    texts = [f"t{i}" for i in range(40)]
    vectors = embed_documents(fake, texts)
    assert len(vectors) == 40
    assert len(fake.calls) == 2
    assert len(fake.calls[0]) == 32
    assert len(fake.calls[1]) == 8
