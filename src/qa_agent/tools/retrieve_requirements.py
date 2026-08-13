"""Инструмент: RAG-поиск требований (requirement_docs) в pgvector."""

from sqlalchemy import Engine

from qa_agent.db.repository import classify_db_error, fetch_requirement_docs
from qa_agent.db.schema import get_engine
from qa_agent.llm.embeddings import EmbeddingsClient
from qa_agent.llm.router import get_embeddings
from qa_agent.models.results import RequirementMatch, RequirementRetrievalResult
from qa_agent.tools.errors import ToolError


def embed_query(query: str, embeddings_client: EmbeddingsClient) -> list[float]:
    """Векторизует поисковый запрос через RouterAI-эмбеддинг.

    Args:
        query: текст запроса агента.
        embeddings_client: клиент эмбеддингов (OpenAIEmbeddings).

    Returns:
        Вектор запроса.
    """
    return embeddings_client.embed_query(query)


def retrieve_requirements(
    query: str,
    top_k: int = 5,
    engine: Engine | None = None,
    embeddings_client: EmbeddingsClient | None = None,
) -> RequirementRetrievalResult:
    """Ищет релевантные документы требований по запросу агента (RAG).

    SOP для агента: сформулировать запрос на естественном языке, выбрать ``top_k``
    (и при необходимости повторить поиск с уточнённым запросом). Пустой результат
    не является ошибкой — возвращается пустой список matches.

    Args:
        query: поисковый запрос.
        top_k: число возвращаемых документов.
        engine: SQLAlchemy-движок; по умолчанию из настроек.
        embeddings_client: клиент эмбеддингов; по умолчанию из ModelRouter.

    Raises:
        ToolError: при сбое БД или эмбеддинга (код ``requirements.db_error``/
        ``requirements.embed_error``).
    """
    target = engine or get_engine()
    client = embeddings_client or get_embeddings()
    try:
        vector = embed_query(query, client)
    except Exception as exc:  # noqa: BLE001
        raise ToolError("requirements.embed_error", str(exc)) from exc
    try:
        rows = fetch_requirement_docs(target, vector, top_k)
    except Exception as exc:  # noqa: BLE001
        _category, message = classify_db_error(exc)
        raise ToolError("requirements.db_error", message) from exc
    matches = [
        RequirementMatch(
            doc_id=doc_id,
            requirement_id=requirement_id,
            content=content,
            score=round(score, 4),
        )
        for doc_id, requirement_id, content, score in rows
    ]
    return RequirementRetrievalResult(query=query, matches=matches)
